"""The code around statsmodels' VAR: which rows a forecast knows, and what each output is."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import ExecutionFailed, OptionsRefused
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models.vector_autoregression import RollingVar

OPTIONS = {"num_vars": 2, "lags": 2, "window_size": 100, "step_size": 20, "window_type": "Rolling"}
FIRST = np.random.default_rng(7).standard_normal(160)
SECOND = np.append(0, 0.8 * FIRST[:-1]) + 0.1 * np.random.default_rng(8).standard_normal(160)


def run(*series, **options):
    names = [f"f{place}" for place in range(len(series))]
    table = pa.table({name: pa.array(values, pa.float64()) for name, values in zip(names, series)})
    return RollingVar().execute(Inputs(table, {"SLOT": names}), OPTIONS | options)


def test_each_row_is_forecast_from_the_rows_before_it():
    outputs = run(FIRST, SECOND)
    assert outputs.rows is Rows.LAST
    assert outputs.warnings == []
    forecast, error = outputs.columns["forecast"], outputs.columns["forecast_error"]
    assert forecast.shape == (60, 2)
    assert forecast + error == pytest.approx(np.column_stack([FIRST, SECOND])[100:])
    assert outputs.columns["is_stable"].tolist() == [1.0] * 60
    # The second series follows the first one row later, so only its forecast is close.
    assert error[:, 1].std() < 0.2 < error[:, 0].std()

    changed = FIRST.copy()
    changed[130] += 5
    after = run(changed, SECOND).columns["forecast"]
    assert after[:31].tolist() == forecast[:31].tolist()  # row 130 included
    assert after[31, 1] > forecast[31, 1] + 3


def test_a_series_that_follows_from_the_others_has_no_model():
    outputs = run(FIRST, 2 * FIRST)
    assert outputs.warnings == ["3 of 3 fits found no model, so their rows are missing"]
    assert np.isnan(outputs.columns["forecast"]).all()


def test_what_is_refused():
    RollingVar().check(OPTIONS)
    with pytest.raises(OptionsRefused, match="window_size \\(100\\) is too small for 101 coefficients"):
        RollingVar().check(OPTIONS | {"num_vars": 10, "lags": 10})
    with pytest.raises(ExecutionFailed, match="num_vars \\(3\\) must equal the number of series \\(2\\)"):
        run(FIRST, SECOND, num_vars=3)
    with pytest.raises(ExecutionFailed, match="every value must be a finite number"):
        run(np.append(FIRST, np.inf), np.append(SECOND, 0))
    assert "too little history: 90 rows" in run(FIRST[:90], SECOND[:90]).warnings[0]
