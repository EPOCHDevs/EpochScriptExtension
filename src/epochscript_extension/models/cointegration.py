"""Unit root and cointegration tests by statsmodels, one test for each window.

Where a window cannot be tested, its outputs are missing. That is not an error.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.sm_exceptions import CollinearityWarning, InterpolationWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from ..errors import ExecutionFailed, OptionsRefused
from ..model import Inputs, Model, Options, Outputs
from ..windows import check_window, complete_windows, empty, windows

# Epoch's name -> (statsmodels' name, how many deterministic terms it adds)
DETERMINISTIC = {"nc": ("n", 0), "c": ("c", 1), "ct": ("ct", 2)}
CRITICAL = {"critical_1pct": 0.01, "critical_5pct": 0.05, "critical_10pct": 0.10}
JOHANSEN_LEVELS = (0.10, 0.05, 0.01)  # the order of coint_johansen's critical values


class Adf(Model):
    """`adfuller` with a fixed number of lags."""

    id = "adf"

    def check(self, options: Options) -> None:
        if options["deterministic"] not in DETERMINISTIC:
            raise OptionsRefused(
                f"adf: deterministic must be one of {', '.join(DETERMINISTIC)}, "
                f"got '{options['deterministic']}'"
            )
        check_window(self.id, options)
        _level(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        values = inputs.numbers("SLOT")
        shapes = dict.fromkeys(("adf_stat", "p_value", *CRITICAL, "is_stationary"), ())
        rows, columns = empty(len(values), options, shapes)
        regression, terms = DETERMINISTIC[options["deterministic"]]
        lags, level = options["adf_lag"], _level(self.id, options)
        for row, sample in windows(values, options):
            if not _can_test(sample, lags, terms):
                continue
            with np.errstate(all="ignore"):
                test = adfuller(
                    sample, maxlag=lags, regression=regression, autolag=None, result_object=True
                )
            if not math.isfinite(test.statistic):
                continue
            critical = [test.critical_values[f"{value:.0%}"] for value in CRITICAL.values()]
            _report(columns, row, test.statistic, test.pvalue, critical, level, "is_stationary")
        return Outputs(rows, columns)


class Kpss(Model):
    """`kpss`. Its null hypothesis is the opposite of adf's: the series is stationary."""

    id = "kpss"

    def check(self, options: Options) -> None:
        if options["deterministic"] not in ("c", "ct"):
            raise OptionsRefused(f"kpss: deterministic must be c or ct, got '{options['deterministic']}'")
        check_window(self.id, options)
        _level(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        values = inputs.numbers("SLOT")
        shapes = dict.fromkeys(("kpss_stat", "p_value", *CRITICAL, "is_stationary"), ())
        rows, columns = empty(len(values), options, shapes)
        level = _level(self.id, options)
        for row, sample in windows(values, options):
            if not np.isfinite(sample).all() or sample.max() == sample.min() or options["lags"] >= len(sample):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)  # the metadata says where p ends
                test = kpss(
                    sample, options["deterministic"], nlags=options["lags"] or "auto", result_object=True
                )
            if not math.isfinite(test.statistic):
                continue
            columns["kpss_stat"][row], columns["p_value"][row] = test.statistic, test.pvalue
            for name, value in CRITICAL.items():
                columns[name][row] = threshold = test.critical_values[f"{value:.0%}"]
                if value == level:
                    columns["is_stationary"][row] = float(test.statistic < threshold)
        return Outputs(rows, columns)


class EngleGranger(Model):
    """`coint` with a constant and a fixed number of lags. The hedge ratio is its first regression."""

    id = "engle_granger"

    def check(self, options: Options) -> None:
        check_window(self.id, options)
        _level(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        pairs = np.column_stack([inputs.numbers("y"), inputs.numbers("x")])
        regression = ("hedge_ratio", "intercept", "spread")
        shapes = dict.fromkeys(
            (*regression, "adf_stat", "p_value", *CRITICAL, "is_cointegrated"), ()
        )
        rows, columns = empty(len(pairs), options, shapes)
        lags, level = options["adf_lag"], _level(self.id, options)
        for row, sample in complete_windows(pairs, options):
            y, x = sample.T
            if not (_can_test(y, lags, 0) and _can_test(x, lags, 0)):
                continue
            slope, intercept = OLS(y, np.column_stack([x, np.ones_like(x)])).fit().params
            for name, value in zip(regression, (slope, intercept, y[-1] - intercept - slope * x[-1])):
                columns[name][row] = value
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", CollinearityWarning)  # its statistic is -infinity
                statistic, p_value, critical = coint(y, x, trend="c", maxlag=lags, autolag=None)
            if math.isfinite(statistic):
                _report(columns, row, statistic, p_value, critical, level, "is_cointegrated")
        return Outputs(rows, columns)


class Johansen(Model):
    """`coint_johansen`. The rank follows its trace statistics, as in `select_coint_rank`."""

    id = "johansen"

    def check(self, options: Options) -> None:
        check_window(self.id, options)
        _level(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        series = inputs.features("SLOT")
        count, lags, order = options["num_vars"], options["lag_p"], options["det_order"]
        if series.shape[1] != count:
            raise ExecutionFailed(
                f"johansen: num_vars ({count}) must equal the number of series ({series.shape[1]})"
            )
        tuples = ("trace_stats", "max_stats", "eigvals", "betas", "trace_crit", "max_crit")
        shapes = {"rank": (), **dict.fromkeys(tuples, (count,)), "spread": ()}
        rows, columns = empty(len(series), options, shapes)
        level = JOHANSEN_LEVELS.index(_level(self.id, options))
        # With fewer rows an eigenvalue is always 1, and its statistic infinite.
        fewest = lags + (lags + 1) * count + 1
        for row, sample in complete_windows(series, options):
            if len(sample) < fewest or not _independent(sample, lags, order):
                continue
            try:
                with np.errstate(all="ignore"):
                    test = coint_johansen(sample, order, lags - 1)
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(test.trace_stat).all():
                continue
            critical = test.trace_stat_crit_vals[:, level]
            vector = test.evec[:, 0] / test.evec[0, 0]
            below = np.flatnonzero(test.trace_stat < critical)
            found = {
                "rank": below[0] if len(below) else count,
                "trace_stats": test.trace_stat,
                "max_stats": test.max_eig_stat,
                "eigvals": test.eig,
                "betas": vector,
                "spread": sample[-1] @ vector,
                "trace_crit": critical,
                "max_crit": test.max_eig_stat_crit_vals[:, level],
            }
            for name, value in found.items():
                columns[name][row] = value
        return Outputs(rows, columns)


def _report(columns, row, statistic, p_value, critical, level, flag) -> None:
    columns["adf_stat"][row] = statistic
    columns["p_value"][row] = p_value
    for (name, value), threshold in zip(CRITICAL.items(), critical):
        columns[name][row] = threshold
        if value == level:
            columns[flag][row] = float(statistic < threshold)


def _can_test(sample: np.ndarray, lags: int, terms: int) -> bool:
    """Whether the test's regression exists."""
    if not np.isfinite(sample).all() or sample.max() == sample.min():
        return False
    if lags > len(sample) // 2 - terms - 1:  # the limit adfuller itself enforces
        return False
    observations, coefficients = len(sample) - lags - 1, 1 + lags + terms
    return observations > coefficients


def _independent(sample: np.ndarray, lags: int, order: int) -> bool:
    """Whether no series follows exactly from the others and their lagged changes.

    The test inverts the covariance of what is left of each series after its regressions. Rounding
    makes that invertible where nothing is left, and the statistics are then noise.
    """
    size = np.abs(sample).max(axis=0)
    changes = np.diff(sample / np.where(size > 0, size, 1), axis=0)
    lagged = np.hstack([changes[lags - 1 - lag : len(changes) - lag] for lag in range(lags)])
    if order >= 0:  # those regressions have a constant
        lagged = lagged - lagged.mean(axis=0)
    rounding = np.finfo(float).eps * lagged.size
    return np.linalg.matrix_rank(lagged, tol=rounding) == lagged.shape[1]


def _level(transform: str, options: Options) -> float:
    for level in CRITICAL.values():
        if math.isclose(options["significance"], level, abs_tol=1e-6):
            return level
    raise OptionsRefused(
        f"{transform}: significance must be 0.01, 0.05 or 0.10, got {options['significance']}"
    )
