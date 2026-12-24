"""The code around arch's asymmetric models: which returns a forecast knows, and what each output is."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import ExecutionFailed, OptionsRefused
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models.asymmetric_garch import RollingEgarch, RollingGjrGarch

MODELS = pytest.mark.parametrize("model", [RollingGjrGarch(), RollingEgarch()], ids=lambda model: model.id)
OPTIONS = {"p": 1, "o": 1, "q": 1, "distribution": "normal", "window_size": 300, "step_size": 50,
           "window_type": "Rolling"}  # fmt: skip


def falls_count_more(count=500):
    random, variance, values = np.random.default_rng(5), 1.0, []
    for _ in range(count):
        values.append(np.sqrt(variance) * random.standard_normal())
        variance = 0.05 + (0.02 + 0.2 * (values[-1] < 0)) * values[-1] ** 2 + 0.82 * variance
    return 0.01 * np.array(values)


RETURNS = falls_count_more()


def run(model, returns=RETURNS, **options):
    table = pa.table({"SLOT": pa.array(returns, pa.float64())})
    return model.execute(Inputs(table, {"SLOT": ["SLOT"]}), OPTIONS | options)


@MODELS
def test_each_row_is_forecast_from_the_rows_before_it(model):
    outputs = run(model)
    assert outputs.rows is Rows.LAST
    assert outputs.warnings == []
    forecast = outputs.columns["forecast_variance"]
    assert len(forecast) == 200
    assert len(set(forecast)) == 200  # it moves between two fits
    assert len(set(outputs.columns["persistence"])) == 4  # one value for each fit

    changed = RETURNS.copy()
    changed[420] *= 8
    after = run(model, changed).columns["forecast_variance"]
    assert after[:121].tolist() == forecast[:121].tolist()  # row 420 included
    assert after[121] > forecast[121]


@MODELS
def test_the_outputs_are_in_the_units_of_the_returns(model):
    small, large = run(model).columns, run(model, 100 * RETURNS).columns
    for name in ("forecast_volatility", "var_95", "var_99"):
        assert large[name] == pytest.approx(100 * small[name])
    assert small["forecast_variance"] == pytest.approx(small["forecast_volatility"] ** 2)
    assert (small["var_99"] > small["var_95"]).all()


def test_the_sign_of_the_asymmetry_is_as_the_metadata_says():
    assert (run(RollingGjrGarch()).columns["asymmetry"] > 0).all()
    assert (run(RollingEgarch()).columns["asymmetry"] < 0).all()


@MODELS
def test_degrees_of_freedom_belong_to_studentt(model):
    assert np.isnan(run(model).columns["degrees_of_freedom"]).all()
    assert (run(model, distribution="studentt").columns["degrees_of_freedom"] > 2).all()


@MODELS
def test_a_fit_without_a_model_is_reported_and_leaves_its_rows_missing(model):
    returns = np.concatenate([np.zeros(300), RETURNS[:100]])
    outputs = run(model, returns)
    assert outputs.warnings == ["1 of 2 fits found no model, so their rows are missing"]
    present = np.isfinite(outputs.columns["forecast_variance"])
    assert present.tolist() == [False] * 50 + [True] * 50


@MODELS
def test_what_is_refused(model):
    with pytest.raises(OptionsRefused, match="window_type must be Rolling or Expanding, got 'Full'"):
        model.check(OPTIONS | {"window_type": "Full"})
    with pytest.raises(ExecutionFailed, match="every return must be a finite number"):
        run(model, np.append(RETURNS, np.inf))
    short = run(model, RETURNS[:200])
    assert len(short.columns["forecast_variance"]) == 0
    assert "too little history: 200 rows" in short.warnings[0]
