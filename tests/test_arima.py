"""The code around statsmodels' SARIMAX: units, what a fit saves, and which row gets which forecast."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from epochscript_extension.errors import ExecutionFailed
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models.arima import (
    ArimaFit,
    ArimaForecast,
    ArimaForecastFromFit,
    ArimaInfer,
    RollingArima,
)

FIT = {
    "model_ref": "level", "p": 1, "d": 1, "q": 1, "with_constant": True, "max_iterations": 500,
    "tolerance": 1e-8, "min_training_samples": 100, "random_state": 7,
}  # fmt: skip
AHEAD = {"horizon": 7, "confidence_level": 0.9}
ROLLING = {
    "p": 1, "d": 1, "q": 0, "with_constant": False, "max_iterations": 500, "tolerance": 1e-8,
    "confidence_level": 0.9, "window_size": 150, "step_size": 4, "window_type": "Rolling",
    "forecast_horizon": 3, "full_horizon_only": False, "min_training_samples": 100,
}  # fmt: skip


def inputs(values, saved=None):
    return Inputs(pa.table({"SLOT": pa.array(values, pa.float64())}), {"SLOT": ["SLOT"]}, saved)


def prices(count=260):
    return 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(1).standard_normal(count)))


def fit(values, **options):
    return json.loads(json.dumps(ArimaFit().execute(inputs(values), FIT | options).state))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"p": 2, "d": 0},
        {"p": 0, "d": 2, "with_constant": False},
        {"p": 0, "d": 0, "q": 0},
    ],
)
def test_new_rows_continue_from_the_saved_end(options):
    training, new = np.split(prices(), [200])
    saved = fit(training, **options)

    # The same model in the units of the input, kept in one piece by the library.
    parameters = np.array(saved["parameters"])
    parameters[-1] *= saved["scale"] ** 2
    if saved["with_constant"]:
        parameters[0] *= saved["scale"]
    trend = "c" if saved["with_constant"] else "n"
    whole = SARIMAX(training - saved["origin"], order=tuple(saved["order"]), trend=trend).smooth(parameters)
    assert [saved[name] for name in ("log_likelihood", "aic", "bic")] == pytest.approx(
        [whole.llf, whole.aic, whole.bic]
    )

    def expected(result):
        ahead = result.get_forecast(7)
        return [ahead.predicted_mean[-1] + saved["origin"], *(ahead.conf_int(alpha=0.1)[-1] + saved["origin"])]

    names = ("forecast", "forecast_lower", "forecast_upper")
    from_fit = ArimaForecastFromFit().execute(Inputs(pa.table({}), {}, saved), AHEAD)
    assert from_fit.rows is Rows.SCALAR
    assert [from_fit.columns[name].item() for name in names] == pytest.approx(expected(whole))

    longer = whole.append(new - saved["origin"])
    infer = ArimaInfer().execute(inputs(new, saved), {})
    assert infer.rows is Rows.INPUT
    assert infer.columns["fitted"] == pytest.approx(longer.fittedvalues[200:] + saved["origin"])
    assert infer.columns["fitted"] + infer.columns["residual"] == pytest.approx(new)
    assert set(infer.columns["aic"]) == {saved["aic"]}

    forecast = ArimaForecast().execute(inputs(new, saved), AHEAD)
    assert forecast.rows is Rows.INPUT
    for row in (0, 30, 59):
        so_far = whole.append(new[: row + 1] - saved["origin"])
        assert [forecast.columns[name][row] for name in names] == pytest.approx(expected(so_far))


def test_a_fit_does_not_depend_on_the_unit_of_the_values():
    small, large = fit(prices()), fit(prices() * 1000)
    assert large["parameters"] == pytest.approx(small["parameters"], abs=1e-5)
    assert small["phi_1"] == small["parameters"][1]
    assert large["scale"] == pytest.approx(1000 * small["scale"])
    assert fit(prices(), p=0)["phi_1"] == 0


@pytest.mark.parametrize("only_last", [False, True])
def test_each_row_gets_the_forecast_made_for_it(only_last):
    values = prices(160)
    result = RollingArima().execute(inputs(values), ROLLING | {"full_horizon_only": only_last})
    assert result.rows is Rows.LAST and not result.warnings
    assert {len(column) for column in result.columns.values()} == {10}

    names = ("forecast", "forecast_lower", "forecast_upper")
    for start, count in ((0, 4), (8, 2)):  # a whole block, and the last one, which is cut short
        saved = fit(values[start : start + 150], **(ROLLING | {"random_state": 0}))
        for row in range(count):
            shown = [result.columns[name][start + row] for name in names]
            if only_last and row != 2:
                assert np.isnan(shown).all()
                continue
            # Rows past the horizon of three repeat its value.
            options = {"horizon": min(row + 1, 3), "confidence_level": 0.9}
            ahead = ArimaForecastFromFit().execute(Inputs(pa.table({}), {}, saved), options).columns
            assert shown == pytest.approx([ahead[name].item() for name in names])
        block = slice(start, start + count)
        assert result.columns["phi_1"][block] == pytest.approx(saved["phi_1"])
        assert result.columns["aic"][block] == pytest.approx(saved["aic"])
        assert (result.columns["fitted"] + result.columns["residual"])[block] == pytest.approx(
            values[start + 149]
        )


def test_too_little_history_gives_no_rows_and_says_so():
    result = RollingArima().execute(inputs(prices(149)), ROLLING)
    assert {len(column) for column in result.columns.values()} == {0}
    assert result.warnings[0].startswith("too little history: 149 rows")


@pytest.mark.parametrize(
    ("values", "options", "message"),
    [
        (prices(99), {}, "needs at least 100 rows, got 99"),
        (np.append(prices(), np.inf), {}, "every value must be a finite number"),
        (np.full(200, 3.0), {}, "the values never change"),
        (prices(), {"max_iterations": 1}, "found no ARIMA(1,1,1) model for these values from 5 starting"),
    ],
)
def test_a_fit_that_cannot_be_used_is_refused(values, options, message):
    with pytest.raises(ExecutionFailed) as error:
        fit(values, **options)
    assert message in str(error.value)


def test_a_window_that_cannot_be_fitted_is_named():
    with pytest.raises(ExecutionFailed, match=r"rolling_arima: window 39 of 40: the values never change"):
        RollingArima().execute(inputs(np.append(prices(150), np.full(160, 3.0))), ROLLING)
