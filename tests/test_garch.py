"""The code around arch: what a fit saves, and how later rows continue from it."""

from __future__ import annotations

import json
import math

import numpy as np
import pyarrow as pa
import pytest
from client import execute_request, read_table
from running_server import Server

from epochscript_extension.errors import ExecutionFailed
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models.garch import GarchFit, GarchForecast, GarchForecastFromFit, GarchInfer, RollingGarch, _fit

FIT = {
    "model_ref": "vol", "p": 2, "q": 1, "distribution": "normal", "max_iterations": 500,
    "tolerance": 1e-8, "min_training_samples": 100, "random_state": 7,
}  # fmt: skip
USE = {"model_ref": "vol", "fit_execution_id": "", "p": 2, "q": 1, "distribution": "normal",
       "model_manifest_sha256": ""}  # fmt: skip
SAVED = {
    "mean": 0.01, "omega": 0.02, "alpha": [0.1, 0.05], "beta": [0.3, 0.2, 0.1],
    "squared_residuals": [0.5, 0.01], "variances": [0.2, 0.4, 0.1],
    "log_likelihood": -3.0, "aic": 18.0, "bic": 20.0,
}  # fmt: skip
NEW = [0.3, -0.4, 0.05, 0.9]


def inputs(returns, saved=None):
    return Inputs(pa.table({"SLOT": pa.array(returns, pa.float64())}), {"SLOT": ["SLOT"]}, saved)


def returns(count=600):
    """Quiet and wild stretches, in the size of real daily returns."""
    random, variance, values = np.random.default_rng(3), 1.0, []
    for _ in range(count):
        values.append(math.sqrt(variance) * random.standard_normal())
        variance = 0.05 + 0.15 * values[-1] ** 2 + 0.8 * variance
    return 0.01 * np.array(values)


def variance_after(squares, variances, steps=1):
    """The recurrence written out. Both lists are oldest first."""
    squares, variances = list(squares), list(variances)
    for _ in range(steps):
        variance = (
            SAVED["omega"]
            + sum(a * squares[-lag] for lag, a in enumerate(SAVED["alpha"], 1))
            + sum(b * variances[-lag] for lag, b in enumerate(SAVED["beta"], 1))
        )
        squares.append(variance)  # what the next square is expected to be
        variances.append(variance)
    return variance


@pytest.mark.parametrize("horizon", [1, 4])
def test_new_rows_continue_from_the_saved_end(horizon):
    squares, variances = SAVED["squared_residuals"][::-1], SAVED["variances"][::-1]
    from_fit = GarchForecastFromFit().execute(Inputs(pa.table({}), {}, SAVED), {"horizon": horizon})
    assert from_fit.rows is Rows.SCALAR
    assert from_fit.columns["forecast_variance"] == pytest.approx([variance_after(squares, variances, horizon)])

    forecasts, residuals = [], [value - SAVED["mean"] for value in NEW]
    for residual in residuals:
        variances.append(variance_after(squares, variances))
        squares.append(residual**2)
        forecasts.append(variance_after(squares, variances, horizon))

    inferred = GarchInfer().execute(inputs(NEW, SAVED), {})
    assert inferred.columns["conditional_variance"] == pytest.approx(variances[3:])
    assert inferred.columns["standardized_residual"] == pytest.approx(
        [residual / math.sqrt(variance) for residual, variance in zip(residuals, variances[3:], strict=True)]
    )
    assert inferred.columns["persistence"] == pytest.approx([0.75] * 4)
    forecast = GarchForecast().execute(inputs(NEW, SAVED), {"horizon": horizon})
    assert forecast.rows is Rows.INPUT
    assert forecast.columns["forecast_variance"] == pytest.approx(forecasts)
    assert forecast.columns["forecast_volatility"] == pytest.approx(np.sqrt(forecasts))


def test_the_longest_declared_horizon_reaches_the_long_run_variance():
    result = GarchForecastFromFit().execute(Inputs(pa.table({}), {}, SAVED), {"horizon": 2147483647})
    assert result.columns["forecast_variance"] == pytest.approx([0.02 / (1 - 0.75)])


@pytest.mark.parametrize("distribution", ["normal", "studentt"])
def test_a_fit_saves_where_its_rows_end(distribution):
    rows = returns()
    options = FIT | {"distribution": distribution}
    fit = GarchFit().execute(inputs(rows), options)
    last = rows[-1] - rows.mean(), rows[-2] - rows.mean()
    assert fit.state["squared_residuals"] == pytest.approx([last[0] ** 2, last[1] ** 2])
    assert [len(fit.state[name]) for name in ("alpha", "beta", "variances")] == [2, 1, 1]
    assert sum(fit.state["alpha"] + fit.state["beta"]) < 1
    # The fixed degrees of freedom are not a fitted parameter, so both distributions have four.
    assert fit.state["aic"] + 2 * fit.state["log_likelihood"] == pytest.approx(2 * 4)
    assert json.dumps(GarchFit().execute(inputs(rows), options).state) == json.dumps(fit.state)


def test_a_fit_does_not_depend_on_the_unit_of_the_returns():
    small, large = (GarchFit().execute(inputs(returns() * unit), FIT).state for unit in (1, 100))
    assert large["alpha"] + large["beta"] == pytest.approx(small["alpha"] + small["beta"])
    assert large["omega"] == pytest.approx(small["omega"] * 100**2)
    assert large["variances"] == pytest.approx([small["variances"][0] * 100**2])
    assert large["log_likelihood"] == pytest.approx(small["log_likelihood"] - 600 * math.log(100))


def test_student_t_keeps_the_declared_degrees_of_freedom():
    rows = returns()  # normal shocks: left free, the estimate would be far above eight
    result, _ = _fit("test", (rows - rows.mean()) / rows.std(), FIT | {"distribution": "studentt"}, seed=7)
    assert np.asarray(result.params)[-1] == 8


def test_returns_that_only_get_wilder_still_have_a_stationary_fit():
    state = GarchFit().execute(inputs(returns(400) * np.exp(np.linspace(0, 6, 400))), FIT).state
    assert 0.999 < sum(state["alpha"] + state["beta"]) < 1


@pytest.mark.parametrize(
    ("rows", "options", "message"),
    [
        (returns(99), {}, "needs at least 100 returns, got 99"),
        (np.full(200, 0.01), {}, "the returns never change"),
        (np.append(returns(200), np.nan), {}, "every return must be a finite number"),
        (returns(200), {"max_iterations": 1}, "found no stationary GARCH(2,1) model"),
        (returns(200), {"max_iterations": 1, "distribution": "studentt"}, "from 4 starting points"),
    ],
)
def test_a_fit_that_cannot_be_used_is_refused(rows, options, message):
    with pytest.raises(ExecutionFailed) as error:
        GarchFit().execute(inputs(rows), FIT | options)
    assert message in str(error.value)


ROLLING = {
    "p": 1, "q": 1, "distribution": "normal", "max_iterations": 500, "tolerance": 1e-8, "window_size": 150,
    "step_size": 4, "window_type": "Rolling", "forecast_horizon": 3, "min_training_samples": 100,
}  # fmt: skip


@pytest.mark.parametrize("distribution", ["normal", "studentt"])
def test_each_block_of_rows_gets_the_fit_of_the_rows_before_it(distribution):
    rows, options = returns(160), ROLLING | {"distribution": distribution}
    result = RollingGarch().execute(inputs(rows), options)
    assert result.rows is Rows.LAST and not result.warnings
    assert {len(column) for column in result.columns.values()} == {10}

    for block, training in ((slice(0, 4), slice(0, 150)), (slice(8, 10), slice(8, 158))):
        saved = GarchFit().execute(inputs(rows[training]), options | {"random_state": 0}).state
        ahead = GarchForecastFromFit().execute(inputs([], saved), {"horizon": 3}).columns
        volatility = ahead["forecast_volatility"][0]
        # From the metadata: the quantiles of the distribution the fit assumes.
        q95, q99 = (1.645, 2.326) if distribution == "normal" else (1.610, 2.508)
        for name, value in {
            "conditional_variance": saved["variances"][0],
            "volatility": math.sqrt(saved["variances"][0]),
            "forecast_variance": ahead["forecast_variance"][0],
            "forecast_volatility": volatility,
            "persistence": saved["alpha"][0] + saved["beta"][0],
            "var_95": q95 * volatility,
            "var_99": q99 * volatility,
        }.items():
            assert result.columns[name][block] == pytest.approx(value, rel=1e-3), name


def test_too_little_history_gives_no_rows_and_says_so():
    result = RollingGarch().execute(inputs(returns(149)), ROLLING)
    assert result.rows is Rows.LAST
    assert {len(column) for column in result.columns.values()} == {0}
    assert result.warnings == [
        "too little history: 149 rows where this model needs a window of 150. It produces no output here"
    ]


def test_a_window_that_cannot_be_fitted_is_named():
    # The second window holds only zeros. One with a few zeros at its end can fail for another
    # reason, and which one does depends on rounding.
    rows = np.concatenate([returns(150), np.zeros(160)])
    with pytest.raises(ExecutionFailed, match="rolling_garch: window 2 of 2: the returns never change"):
        RollingGarch().execute(inputs(rows), ROLLING | {"step_size": 150})


def test_the_server_fits_in_one_call_and_uses_the_fit_in_later_ones(tmp_path):
    server = Server(tmp_path)
    try:
        folder = server.folder("fit", returns().tolist())
        request = execute_request("garch_fit", folder, FIT) | {"model_output_path": str(folder / "model.json")}
        status, body = server.connect().call("POST", "/v1/execute", request)
        assert (status, body.get("error")) == (200, None)
        assert body["model"]["payload_format"] == "arch.garch.json.v1"
        model = str(folder / "model.json")

        for transform, options, slots, rows in (
            ("garch_infer", USE, {"SLOT": ["SLOT"]}, 4),
            ("garch_forecast", USE | {"horizon": 5}, {"SLOT": ["SLOT"]}, 4),
            ("garch_forecast_from_fit", USE | {"horizon": 5}, {}, 1),
        ):
            folder = server.folder(transform, [value / 100 for value in NEW])
            request = execute_request(transform, folder, options) | {
                "model_input_path": model, "held_out": True, "inputs": slots,
            }  # fmt: skip
            status, body = server.connect().call("POST", "/v1/execute", request)
            assert (status, body.get("error")) == (200, None)
            table = read_table(folder / "output.arrow")
            assert table.num_rows == rows
            assert all(np.isfinite(column.to_numpy()).all() for column in table.columns)
    finally:
        server.close()
