"""GARCH models by arch: `rolling_garch`, `garch_fit`, and the three transforms that use its fits.

arch fits the parameters but has no public way to continue from where a fit ended. A GARCH
variance is a linear filter of past squared residuals, so SciPy's `lfilter` does that.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from arch.univariate import GARCH, Normal, StudentsT, ZeroMean
from scipy import stats
from scipy.signal import lfilter, lfiltic

from ..errors import ExecutionFailed
from ..model import Fit, Inputs, Model, Options, Outputs, Rows
from ..windows import check_walk_forward, walk_forward

RESTARTS = 3
DEGREES_OF_FREEDOM = 8.0  # what the `distribution` option promises for studentt


class _StudentsT(StudentsT):
    """arch estimates the degrees of freedom. The option declares them fixed."""

    def bounds(self, resids):
        return [(DEGREES_OF_FREEDOM, DEGREES_OF_FREEDOM)]

    def starting_values(self, std_resid):
        return np.array([DEGREES_OF_FREEDOM])


class _StationaryGARCH(GARCH):
    """arch searches up to a persistence of exactly one, where a model is no longer stationary."""

    def constraints(self) -> tuple[np.ndarray, np.ndarray]:
        matrix, bounds = super().constraints()
        bounds[-1] += 1e-6  # the last row is: persistence at most one
        return matrix, bounds


class GarchFit(Model):
    id = "garch_fit"

    def execute(self, inputs: Inputs, options: Options) -> Fit:
        returns = _returns(self.id, inputs)
        if len(returns) < options["min_training_samples"]:
            raise ExecutionFailed(
                f"garch_fit: needs at least {options['min_training_samples']} returns, got {len(returns)}"
            )
        state, restarts = _estimate(self.id, returns, options, seed=options["random_state"])
        return Fit(state, method="arch maximum likelihood (SLSQP)", restarts=restarts)


class RollingGarch(Model):
    id = "rolling_garch"

    def check(self, options: Options) -> None:
        check_walk_forward(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        returns = _returns(self.id, inputs)
        window = options["window_size"]
        names = (
            "conditional_variance", "forecast_variance", "volatility", "forecast_volatility",
            "persistence", "var_95", "var_99",
        )  # fmt: skip
        columns = {name: np.full(max(0, len(returns) - window), np.nan) for name in names}
        if len(returns) < window:
            warning = (
                f"too little history: {len(returns)} rows where this model needs a window of {window}. "
                "It produces no output here"
            )
            return Outputs(Rows.LAST, columns, warnings=[warning])

        quantile = _quantile(options["distribution"])
        fits = walk_forward(len(returns), options)
        for number, (training, rows) in enumerate(fits, 1):
            where = f"{self.id}: window {number} of {len(fits)}"
            state, _ = _estimate(where, returns[training], options, seed=0)
            ahead = _forecast(Rows.SCALAR, state, *_end(state), options["forecast_horizon"]).columns
            volatility = ahead["forecast_volatility"]
            columns["conditional_variance"][rows] = state["variances"][0]
            columns["forecast_variance"][rows] = ahead["forecast_variance"]
            columns["volatility"][rows] = math.sqrt(state["variances"][0])
            columns["forecast_volatility"][rows] = volatility
            columns["persistence"][rows] = _persistence(state)
            columns["var_95"][rows] = quantile(0.95) * volatility
            columns["var_99"][rows] = quantile(0.99) * volatility
        return Outputs(Rows.LAST, columns)


class GarchInfer(Model):
    id = "garch_infer"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        residuals, variances = _continue(self.id, inputs)
        volatility = np.sqrt(variances)
        saved = inputs.saved
        constants = {
            "persistence": _persistence(saved),
            "log_likelihood": saved["log_likelihood"],
            "aic": saved["aic"],
            "bic": saved["bic"],
        }
        return Outputs(
            Rows.INPUT,
            {
                "conditional_variance": variances,
                "volatility": volatility,
                "standardized_residual": residuals / volatility,
                **{name: np.full(len(residuals), value) for name, value in constants.items()},
            },
        )


class GarchForecast(Model):
    id = "garch_forecast"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        residuals, variances = _continue(self.id, inputs)
        saved = inputs.saved
        squares = _lags(saved["squared_residuals"], residuals**2)
        variances = _lags(saved["variances"], variances)
        return _forecast(Rows.INPUT, saved, squares, variances, options["horizon"])


class GarchForecastFromFit(Model):
    id = "garch_forecast_from_fit"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _forecast(Rows.SCALAR, inputs.saved, *_end(inputs.saved), options["horizon"])


def _returns(transform: str, inputs: Inputs) -> np.ndarray:
    returns = inputs.numbers("SLOT")
    if not np.isfinite(returns).all():
        raise ExecutionFailed(f"{transform}: every return must be a finite number")
    return returns


def _estimate(where: str, returns: np.ndarray, options: Options, seed: int) -> tuple[dict[str, Any], int]:
    """The fitted model as plain numbers, and how many random starting points it took."""
    mean = returns.mean()
    residuals = returns - mean
    scale = residuals.std()  # arch's optimizer needs numbers near one
    if not scale > 0:
        raise ExecutionFailed(f"{where}: the returns never change, so they have no volatility to fit")
    result, restarts = _fit(where, residuals / scale, options, seed)

    p, q = options["p"], options["q"]
    parameters = np.asarray(result.params, dtype=float)
    variances = (np.asarray(result.conditional_volatility) * scale) ** 2
    log_likelihood = float(result.loglikelihood) - len(returns) * math.log(scale)
    count = 1 + p + q
    state = {
        "mean": float(mean),
        "omega": float(parameters[0] * scale**2),
        "alpha": parameters[1 : 1 + p].tolist(),
        "beta": parameters[1 + p : count].tolist(),
        # Where the training rows end, newest first.
        "squared_residuals": (residuals[::-1][:p] ** 2).tolist(),
        "variances": variances[::-1][:q].tolist(),
        "log_likelihood": log_likelihood,
        "aic": 2 * count - 2 * log_likelihood,
        "bic": count * math.log(len(returns)) - 2 * log_likelihood,
    }
    return state, restarts


def _fit(where: str, residuals: np.ndarray, options: Options, seed: int):
    """arch's own starting point first, then random ones that the seed repeats."""
    p, q = options["p"], options["q"]
    student = options["distribution"] == "studentt"
    model = ZeroMean(
        residuals,
        volatility=_StationaryGARCH(p=p, q=q),
        distribution=_StudentsT() if student else Normal(),
        rescale=False,
    )
    random = np.random.default_rng(seed)
    start = None
    for restart in range(RESTARTS + 1):
        result = model.fit(
            starting_values=start,
            disp="off",
            show_warning=False,
            tol=options["tolerance"],
            options={"maxiter": options["max_iterations"]},
        )
        parameters = np.asarray(result.params)
        if result.convergence_flag == 0 and parameters[1 : 1 + p + q].sum() < 1:
            return result, restart
        # Shares of the long-run variance: each lag's, then the constant's.
        *lags, constant = random.dirichlet(np.ones(p + q + 1))
        start = np.array([constant, *lags, *([DEGREES_OF_FREEDOM] if student else [])])
    raise ExecutionFailed(
        f"{where}: found no stationary GARCH({p},{q}) model for these returns "
        f"from {RESTARTS + 1} starting points"
    )


def _continue(transform: str, inputs: Inputs) -> tuple[np.ndarray, np.ndarray]:
    """The residual and the variance of each new row, with the training rows' end as the past."""
    saved = inputs.saved
    residuals = _returns(transform, inputs) - saved["mean"]
    shocks = [0.0, *saved["alpha"]]
    memory = [1.0, *(-beta for beta in saved["beta"])]
    level = saved["omega"] / sum(memory)  # what the constant alone adds up to
    variances, squares = np.array(saved["variances"]), np.array(saved["squared_residuals"])
    past = lfiltic(shocks, memory, variances - level, squares)
    return residuals, level + lfilter(shocks, memory, residuals**2, zi=past)[0]


def _persistence(state: Mapping[str, Any]) -> float:
    return sum(state["alpha"]) + sum(state["beta"])


def _quantile(distribution: str) -> Callable[[float], float]:
    """Quantiles of a shock with variance one, under the distribution the fit assumes."""
    if distribution != "studentt":
        return stats.norm.ppf
    unit = math.sqrt((DEGREES_OF_FREEDOM - 2) / DEGREES_OF_FREEDOM)
    return stats.t(DEGREES_OF_FREEDOM, scale=unit).ppf


def _end(state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The last training row's lags, as the one row to forecast from."""
    return np.array([state["squared_residuals"]]), np.array([state["variances"]])


def _lags(past: list[float], values: np.ndarray) -> np.ndarray:
    """For each row, its value and the ones before it, newest first."""
    width = len(past)
    series = np.concatenate([past[::-1], values])[1:]
    return np.lib.stride_tricks.sliding_window_view(series, width)[:, ::-1]


def _forecast(
    rows: Rows, saved: Mapping[str, Any], squares: np.ndarray, variances: np.ndarray, horizon: int
) -> Outputs:
    """The expected variance `horizon` rows ahead: the recurrence, applied that many times."""
    p, q = squares.shape[1], variances.shape[1]
    step = np.eye(p + q + 1, k=-1)
    # The next square is expected to be the next variance, so both get the same row.
    step[0] = step[p] = [*saved["alpha"], *saved["beta"], saved["omega"]]
    step[-1] = 0
    step[-1, -1] = 1
    origins = np.column_stack([squares, variances, np.ones(len(squares))])
    variance = origins @ np.linalg.matrix_power(step, horizon)[p]
    return Outputs(rows, {"forecast_variance": variance, "forecast_volatility": np.sqrt(variance)})
