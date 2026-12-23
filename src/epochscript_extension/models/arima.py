"""ARIMA models by statsmodels: `rolling_arima`, `arima_fit`, and the three transforms that use its fits.

SARIMAX's constant is the intercept of the differenced equation, which is what `with_constant` means.
A model is fitted and used in units of the training rows' own spread, because the library's optimizer
needs numbers near one. Results are in the units of the input.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..errors import ExecutionFailed
from ..model import Fit, Inputs, Model, Options, Outputs, Rows
from ..windows import check_walk_forward, too_little_history, walk_forward

RANDOM_STARTS = 3


@dataclasses.dataclass(frozen=True)
class _Fitted:
    result: Any  # statsmodels' own result, in the model's units
    origin: float
    scale: float
    restarts: int

    @property
    def phi_1(self) -> float:
        names = self.result.param_names
        return float(self.result.params[names.index("ar.L1")]) if "ar.L1" in names else 0.0

    @property
    def log_likelihood(self) -> float:
        return float(self.result.llf) - self._rows * math.log(self.scale)

    @property
    def aic(self) -> float:
        return float(self.result.aic) + 2 * self._rows * math.log(self.scale)

    @property
    def bic(self) -> float:
        return float(self.result.bic) + 2 * self._rows * math.log(self.scale)

    @property
    def _rows(self) -> int:
        """The rows the likelihood counts: the first `d` only set the level."""
        return self.result.nobs_effective


class ArimaFit(Model):
    id = "arima_fit"

    def execute(self, inputs: Inputs, options: Options) -> Fit:
        rows = _finite(self.id, inputs)
        if len(rows) < options["min_training_samples"]:
            raise ExecutionFailed(
                f"arima_fit: needs at least {options['min_training_samples']} rows, got {len(rows)}"
            )
        fitted = _fit(self.id, rows, options, seed=options["random_state"])
        state = {
            "order": [options["p"], options["d"], options["q"]],
            "with_constant": options["with_constant"],
            "parameters": fitted.result.params.tolist(),
            "origin": fitted.origin,
            "scale": fitted.scale,
            # What the model expects of the row after the training rows.
            "next_state": fitted.result.predicted_state[:, -1].tolist(),
            "next_covariance": fitted.result.predicted_state_cov[:, :, -1].tolist(),
            "phi_1": fitted.phi_1,
            "log_likelihood": fitted.log_likelihood,
            "aic": fitted.aic,
            "bic": fitted.bic,
        }
        return Fit(state, method="statsmodels SARIMAX maximum likelihood (L-BFGS)", restarts=fitted.restarts)


class RollingArima(Model):
    id = "rolling_arima"

    def check(self, options: Options) -> None:
        check_walk_forward(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        values = _finite(self.id, inputs)
        window, horizon = options["window_size"], options["forecast_horizon"]
        names = (
            "forecast", "forecast_lower", "forecast_upper", "fitted", "residual", "phi_1", "aic",
        )  # fmt: skip
        columns = {name: np.full(max(0, len(values) - window), np.nan) for name in names}
        if len(values) < window:
            return Outputs(Rows.LAST, columns, warnings=[too_little_history(len(values), window)])

        reach = _reach(options["confidence_level"])
        fits = walk_forward(len(values), options)
        for number, (training, rows) in enumerate(fits, 1):
            fitted = _fit(f"{self.id}: window {number} of {len(fits)}", values[training], options, seed=0)
            ahead = fitted.result.get_forecast(horizon)
            middle = fitted.origin + fitted.scale * ahead.predicted_mean
            spread = fitted.scale * reach * np.sqrt(ahead.var_pred_mean)
            # Row i of the block is i + 1 steps ahead. Rows past the horizon repeat its value.
            steps = np.arange(1, rows.stop - rows.start + 1)
            step = np.minimum(steps, horizon) - 1
            shown = steps == horizon if options["full_horizon_only"] else np.full(len(steps), True)
            for name, path in (
                ("forecast", middle),
                ("forecast_lower", middle - spread),
                ("forecast_upper", middle + spread),
            ):
                columns[name][rows] = np.where(shown, path[step], np.nan)
            columns["fitted"][rows] = fitted.origin + fitted.scale * fitted.result.fittedvalues[-1]
            columns["residual"][rows] = fitted.scale * fitted.result.resid[-1]
            columns["phi_1"][rows] = fitted.phi_1
            columns["aic"][rows] = fitted.aic
        return Outputs(Rows.LAST, columns)


class ArimaInfer(Model):
    id = "arima_infer"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        saved, rows = inputs.saved, _finite(self.id, inputs)
        fitted = saved["origin"] + saved["scale"] * _continue(saved, rows).forecasts[0]
        same = ("phi_1", "log_likelihood", "aic", "bic")
        return Outputs(
            Rows.INPUT,
            {"fitted": fitted, "residual": rows - fitted}
            | {name: np.full(len(rows), saved[name]) for name in same},
        )


class ArimaForecast(Model):
    id = "arima_forecast"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        result = _continue(inputs.saved, _finite(self.id, inputs))
        # Column t + 1 is what the model expects after row t.
        states, covariances = result.predicted_state[:, 1:], result.predicted_state_cov[:, :, 1:]
        return _forecast(Rows.INPUT, inputs.saved, states, covariances, options)


class ArimaForecastFromFit(Model):
    id = "arima_forecast_from_fit"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        states = np.array(inputs.saved["next_state"])[:, None]
        covariances = np.array(inputs.saved["next_covariance"])[:, :, None]
        return _forecast(Rows.SCALAR, inputs.saved, states, covariances, options)


def _finite(transform: str, inputs: Inputs) -> np.ndarray:
    values = inputs.numbers("SLOT")
    if not np.isfinite(values).all():
        raise ExecutionFailed(f"{transform}: every value must be a finite number")
    return values


def _model(values: np.ndarray, order: tuple[int, int, int], with_constant: bool) -> SARIMAX:
    return SARIMAX(values, order=order, trend="c" if with_constant else "n")


def _fit(where: str, values: np.ndarray, options: Options, seed: int) -> _Fitted:
    """statsmodels' own starting point first, then where it stopped, then random ones the seed repeats."""
    order = options["p"], options["d"], options["q"]
    # Differencing removes the level, so it can be taken out before. Without differencing it is
    # part of the model.
    origin = float(values[0]) if options["d"] else 0.0
    scale = float(np.diff(values, options["d"]).std())
    if not scale > 0:
        raise ExecutionFailed(f"{where}: the values never change, so there is nothing to fit")
    model = _model((values - origin) / scale, order, options["with_constant"])

    random, start = np.random.default_rng(seed), None
    for restart in range(RANDOM_STARTS + 2):
        stopped = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # whether it converged is checked below
            try:
                result = model.fit(
                    start_params=start,
                    disp=False,
                    maxiter=options["max_iterations"],
                    pgtol=options["tolerance"],
                )
                if result.mle_retvals["converged"] and np.isfinite(result.params).all():
                    return _Fitted(result, origin, scale, restart)
                stopped = result.params
            except np.linalg.LinAlgError:
                pass  # a starting point the filter cannot use
        if restart > 0 or stopped is None or not np.isfinite(stopped).all():
            stopped = model.transform_params(random.standard_normal(model.k_params))
        start = stopped
    raise ExecutionFailed(
        f"{where}: found no ARIMA({order[0]},{order[1]},{order[2]}) model for these values "
        f"from {RANDOM_STARTS + 2} starting points"
    )


def _continue(saved: Mapping[str, Any], rows: np.ndarray):
    """The fixed model run over new rows, from where its training rows ended."""
    model = _model((rows - saved["origin"]) / saved["scale"], tuple(saved["order"]), saved["with_constant"])
    model.update(np.array(saved["parameters"]))
    model.ssm.initialize_known(np.array(saved["next_state"]), np.array(saved["next_covariance"]))
    return model.ssm.filter()


def _forecast(
    rows: Rows, saved: Mapping[str, Any], states: np.ndarray, covariances: np.ndarray, options: Options
) -> Outputs:
    """The value `horizon` rows ahead of each origin, given what is expected of the row after it."""
    system = _model(np.zeros(1), tuple(saved["order"]), saved["with_constant"])
    system.update(np.array(saved["parameters"]))
    matrix = system.ssm
    transition, design = matrix["transition"], matrix["design"]
    noise = matrix["selection"] @ matrix["state_cov"] @ matrix["selection"].T

    size = len(transition)
    intercept = matrix["state_intercept"].reshape(size, -1)[:, :1]
    jump, drift, spread = np.eye(size), np.zeros((size, 1)), np.zeros((size, size))
    for _ in range(options["horizon"] - 1):
        jump = transition @ jump
        drift = transition @ drift + intercept
        spread = transition @ spread @ transition.T + noise
    reached = (design @ jump)[0]
    middle = reached @ states + (design @ drift).item()
    variance = np.einsum("i,ijt,j->t", reached, covariances, reached) + (design @ spread @ design.T).item()

    middle = saved["origin"] + saved["scale"] * middle
    distance = saved["scale"] * _reach(options["confidence_level"]) * np.sqrt(variance)
    return Outputs(
        rows,
        {"forecast": middle, "forecast_lower": middle - distance, "forecast_upper": middle + distance},
    )


def _reach(confidence_level: float) -> float:
    """How many standard deviations the two-sided interval goes to each side."""
    return float(stats.norm.ppf((1 + confidence_level) / 2))
