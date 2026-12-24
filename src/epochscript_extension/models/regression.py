"""Linear regression by statsmodels: one least-squares fit for each window, each time, or each saved model.

Where no single line fits best, the outputs are missing. That is not an error. It happens when a
regressor never changes, or follows exactly from the others.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from statsmodels.multivariate.api import MultivariateLS
from statsmodels.regression.linear_model import OLS

from ..errors import ExecutionFailed, OptionsRefused
from ..model import Fit, Inputs, Model, Options, Outputs, Rows
from ..windows import check_window, complete_windows, empty

WINDOWS_PER_FIT = 100  # enough to spread the cost of a call; the library's own work grows with it


@dataclasses.dataclass(frozen=True)
class Line:
    """The best linear fit of one series on one or more others."""

    intercept: float
    slopes: np.ndarray
    r_squared: float

    def at(self, x: np.ndarray) -> np.ndarray:
        """The line's value where the regressors, on the last axis, are `x`."""
        return self.intercept + x @ self.slopes


def regress(y: np.ndarray, x: np.ndarray, constant: bool = True) -> Line | None:
    """`OLS` of `y` on the columns of `x`, or None where no single line fits best."""
    size = np.abs(x).max(axis=0)
    if not size.all():
        return None
    # Columns of very different sizes would look dependent to the library.
    design = _design(x / size, constant)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return None
    fit = OLS(y, design, hasconst=constant).fit()
    intercept = fit.params[0] if constant else 0.0
    # A series that never moves has nothing to explain.
    r_squared = fit.rsquared if y.max() > y.min() else np.nan
    return Line(intercept, fit.params[int(constant) :] / size, r_squared)


def _design(x: np.ndarray, constant: bool) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x]) if constant else x


# One series on others, over the rows of a window


class LinearFit(Model):
    id = "linear_fit"

    def check(self, options: Options) -> None:
        check_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        y, x = inputs.numbers("y"), inputs.numbers("x")[:, None]
        names = ("slope", "intercept", "fitted", "residual", "r_squared")
        rows, columns = empty(len(y), options, dict.fromkeys(names, ()))
        for row, line in _each_window(y, x, options):
            newest = -1 if rows is Rows.SCALAR else row
            columns["slope"][row] = line.slopes[0]
            columns["intercept"][row] = line.intercept
            columns["fitted"][row] = line.at(x[newest])
            columns["residual"][row] = y[newest] - line.at(x[newest])
            columns["r_squared"][row] = line.r_squared
        return Outputs(rows, columns)


class MultiLinearFit(Model):
    id = "multi_linear_fit"

    def check(self, options: Options) -> None:
        check_window(self.id, options)
        if options["window"] <= options["num_vars"]:
            raise OptionsRefused(
                f"{self.id}: window ({options['window']}) must be larger than num_vars "
                f"({options['num_vars']})"
            )

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        y, x = inputs.numbers("y"), _regressors(self.id, inputs, options)
        shapes = {"coefficients": (options["num_vars"],), "intercept": (), "residual": (), "r_squared": ()}
        rows, columns = empty(len(y), options, shapes)
        for row, line in _each_window(y, x, options):
            newest = -1 if rows is Rows.SCALAR else row
            columns["coefficients"][row] = line.slopes
            columns["intercept"][row] = line.intercept
            columns["residual"][row] = y[newest] - line.at(x[newest])
            columns["r_squared"][row] = line.r_squared
        return Outputs(rows, columns)


class Beta(Model):
    id = "beta"

    def check(self, options: Options) -> None:
        check_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        asset, market = inputs.numbers("asset_returns"), inputs.numbers("market_returns")
        rows, columns = empty(len(asset), options, {"result": ()})
        for row, line in _each_window(asset, market[:, None], options):
            columns["result"][row] = line.slopes[0]
        return Outputs(rows, columns)


def _each_window(y: np.ndarray, x: np.ndarray, options: Options) -> Iterator[tuple[int, Line]]:
    for row, sample in complete_windows(np.column_stack([y, x]), options):
        line = regress(sample[:, 0], sample[:, 1:])
        if line is not None:
            yield row, line


# One series on its bar number, over the last `period` rows


class LinReg(Model):
    id = "linreg"

    def check(self, options: Options) -> None:
        _check_period(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _on_the_line(inputs, options, options["period"] - 1)


class LinRegIntercept(Model):
    id = "linregintercept"

    def check(self, options: Options) -> None:
        _check_period(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _on_the_line(inputs, options, 0)


class Tsf(Model):
    id = "tsf"

    def check(self, options: Options) -> None:
        _check_period(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _on_the_line(inputs, options, options["period"])


class LinRegSlope(Model):
    id = "linregslope"

    def check(self, options: Options) -> None:
        _check_period(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        _, slopes = _lines(inputs.numbers("SLOT"), options["period"])
        return Outputs(Rows.INPUT, {"result": slopes})


def _check_period(transform: str, options: Options) -> None:
    if options["period"] < 2:
        raise OptionsRefused(f"{transform}: a line needs a period of at least 2, got {options['period']}")


def _on_the_line(inputs: Inputs, options: Options, bar: int) -> Outputs:
    intercepts, slopes = _lines(inputs.numbers("SLOT"), options["period"])
    return Outputs(Rows.INPUT, {"result": intercepts + slopes * bar})


def _lines(values: np.ndarray, period: int) -> np.ndarray:
    """(intercepts, slopes) of the line through each `period` present values, on the last one's row.

    Bars count from 0, so an intercept is the line at the first bar. Every window has the same bar
    numbers, which lets one call of the library fit many windows.
    """
    lines = np.full((2, len(values)), np.nan)
    present = np.flatnonzero(np.isfinite(values))
    if len(present) < period:
        return lines
    samples = sliding_window_view(values[present], period)
    last = present[period - 1 :]
    design = _design(np.arange(period), constant=True)
    for start in range(0, len(samples), WINDOWS_PER_FIT):
        block = slice(start, start + WINDOWS_PER_FIT)
        series = samples[block].T
        library = MultivariateLS if series.shape[1] > 1 else OLS  # the first refuses a lone series
        lines[:, last[block]] = library(series, design).fit().params.reshape(2, -1)
    return lines


# One regression across the assets at each time


class CsBeta(Model):
    id = "cs_beta"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        asset, market = inputs.numbers("asset_returns"), inputs.numbers("market_returns")
        result = np.full(len(asset), np.nan)
        for row, line in _each_time(asset, market[..., None], options):
            result[row] = line.slopes[0]
        return Outputs(Rows.INPUT, {"result": result}, too_few_assets(asset, options))


class CsLinearFit(Model):
    """`fitted` is always missing, as its metadata says."""

    id = "cs_linear_fit"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        y, x = inputs.numbers("y"), inputs.numbers("x")[..., None]
        names = ("slope", "intercept", "fitted", "r_squared")
        columns = {name: np.full(len(y), np.nan) for name in names} | {"residual": np.full(y.shape, np.nan)}
        for row, line in _each_time(y, x, options):
            columns["slope"][row] = line.slopes[0]
            columns["intercept"][row] = line.intercept
            columns["residual"][row] = y[row] - line.at(x[row])
            columns["r_squared"][row] = line.r_squared
        return Outputs(Rows.INPUT, columns, too_few_assets(y, options))


class CsMultiLinearFit(Model):
    id = "cs_multi_linear_fit"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        y, x = inputs.numbers("y"), _regressors(self.id, inputs, options)
        columns = {
            "coefficients": np.full((len(y), options["num_vars"]), np.nan),
            "intercept": np.full(len(y), np.nan),
            "residual": np.full(y.shape, np.nan),
            "r_squared": np.full(len(y), np.nan),
        }
        for row, line in _each_time(y, x, options):
            columns["coefficients"][row] = line.slopes
            columns["intercept"][row] = line.intercept
            columns["residual"][row] = y[row] - line.at(x[row])
            columns["r_squared"][row] = line.r_squared
        return Outputs(Rows.INPUT, columns, too_few_assets(y, options))


def _each_time(y: np.ndarray, x: np.ndarray, options: Options) -> Iterator[tuple[int, Line]]:
    """The regression at each time when at least `min_obs` assets have every value."""
    complete = np.isfinite(y) & np.isfinite(x).all(axis=-1)
    for row in np.flatnonzero(complete.sum(axis=1) >= options["min_obs"]):
        assets = complete[row]
        line = regress(y[row, assets], x[row, assets])
        if line is not None:
            yield row, line


def too_few_assets(values: np.ndarray, options: Options) -> list[str]:
    """The warning of a cross-sectional transform that can never have enough assets."""
    assets, fewest = values.shape[1], options["min_obs"]
    if assets >= fewest:
        return []
    return [f"too few assets: {assets} where min_obs asks for {fewest}. It produces no output here"]


def _regressors(transform: str, inputs: Inputs, options: Options) -> np.ndarray:
    x = inputs.features("x_vars")
    if x.shape[-1] != options["num_vars"]:
        raise ExecutionFailed(
            f"{transform}: num_vars ({options['num_vars']}) must equal the number of regressors "
            f"({x.shape[-1]})"
        )
    return x


# A regression kept for later rows


class OlsFit(Model):
    id = "ols_fit"

    def execute(self, inputs: Inputs, options: Options) -> Fit:
        x, y = inputs.features("SLOT"), inputs.numbers("target")
        usable = np.isfinite(y) & np.isfinite(x).all(axis=1)
        x, y = x[usable], y[usable]
        fewest = x.shape[1] + options["fit_intercept"]
        if len(y) < fewest:
            raise ExecutionFailed(f"ols_fit: {len(y)} usable rows where this fit needs at least {fewest}")
        line = regress(y, x, options["fit_intercept"])
        if line is None:
            raise ExecutionFailed(
                "ols_fit: a predictor never changes, or follows exactly from the others, so there is "
                "no single best fit"
            )
        state = {
            "intercept": float(line.intercept),
            "slopes": line.slopes.tolist(),
            "target_mean": float(y.mean()),
        }
        return Fit(state, method="ordinary least squares")


class OlsInfer(Model):
    id = "ols_infer"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        x, slopes = inputs.features("SLOT"), np.array(inputs.saved["slopes"])
        if x.shape[1] != len(slopes):
            raise ExecutionFailed(f"ols_infer: {x.shape[1]} predictors for a model fitted on {len(slopes)}")
        columns = {
            "prediction": inputs.saved["intercept"] + x @ slopes,
            "baseline": np.full(len(x), inputs.saved["target_mean"]),
        }
        return Outputs(Rows.INPUT, columns)
