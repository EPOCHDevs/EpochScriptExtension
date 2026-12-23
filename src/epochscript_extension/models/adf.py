"""`adf`: the Augmented Dickey-Fuller test, by statsmodels `adfuller`."""

from __future__ import annotations

import math

import numpy as np
from statsmodels.tsa.stattools import adfuller

from ..errors import OptionsRefused
from ..model import Inputs, Model, Options, Outputs, Rows
from ..windows import windows

# Epoch's name -> (statsmodels' name, how many deterministic terms it adds)
DETERMINISTIC = {"nc": ("n", 0), "c": ("c", 1), "ct": ("ct", 2)}
CRITICAL = {"critical_1pct": "1%", "critical_5pct": "5%", "critical_10pct": "10%"}
SIGNIFICANCE = {0.01: "critical_1pct", 0.05: "critical_5pct", 0.10: "critical_10pct"}


class Adf(Model):
    id = "adf"

    def check(self, options: Options) -> None:
        if options["deterministic"] not in DETERMINISTIC:
            raise OptionsRefused(
                f"adf: deterministic must be one of {', '.join(DETERMINISTIC)}, "
                f"got '{options['deterministic']}'"
            )
        if options["window_type"] not in ("Rolling", "Expanding", "Full"):
            raise OptionsRefused(
                f"adf: window_type must be Rolling, Expanding or Full, got '{options['window_type']}'"
            )
        if _threshold(options["significance"]) is None:
            raise OptionsRefused(
                f"adf: significance must be 0.01, 0.05 or 0.10, got {options['significance']}"
            )
        floor = options["min_periods"]
        if floor and options["window_type"] != "Rolling":
            raise OptionsRefused("adf: min_periods is supported only with window_type=Rolling")
        if floor > options["window"]:
            raise OptionsRefused(
                f"adf: min_periods ({floor}) must not be larger than window ({options['window']})"
            )

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        values = inputs.numbers("SLOT")
        rows = Rows.SCALAR if options["window_type"] == "Full" else Rows.INPUT
        names = ("adf_stat", "p_value", *CRITICAL, "is_stationary")
        length = 1 if rows is Rows.SCALAR else len(values)
        columns = {name: np.full(length, np.nan) for name in names}

        regression, terms = DETERMINISTIC[options["deterministic"]]
        threshold = columns[_threshold(options["significance"])]
        lags = options["adf_lag"]
        for row, sample in windows(values, options):
            if not _can_test(sample, lags, terms):
                continue
            with np.errstate(all="ignore"):
                test = adfuller(
                    sample, maxlag=lags, regression=regression, autolag=None, result_object=True
                )
            if not math.isfinite(test.statistic):
                continue
            columns["adf_stat"][row] = test.statistic
            columns["p_value"][row] = test.pvalue
            for name, level in CRITICAL.items():
                columns[name][row] = test.critical_values[level]
            columns["is_stationary"][row] = float(test.statistic < threshold[row])
        return Outputs(rows, columns)


def _can_test(sample: np.ndarray, lags: int, terms: int) -> bool:
    """Whether the regression exists. Where it does not, the outputs are missing, not an error."""
    if not np.isfinite(sample).all() or sample.max() == sample.min():
        return False
    if lags > len(sample) // 2 - terms - 1:  # the limit adfuller itself enforces
        return False
    observations, coefficients = len(sample) - lags - 1, 1 + lags + terms
    return observations > coefficients


def _threshold(significance: float) -> str | None:
    for level, column in SIGNIFICANCE.items():
        if math.isclose(significance, level, abs_tol=1e-6):
            return column
    return None
