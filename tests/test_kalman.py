"""How the options and the first row become a statsmodels model."""

from __future__ import annotations

import math

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import ExecutionFailed
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models.kalman import KalmanFilter

OPTIONS = {
    "model_type": "random_walk", "process_noise": 0.5, "obs_noise": 2.0, "initial_state_cov": 10.0,
    "confidence_level": 0.9,
}  # fmt: skip
VALUES = [5.0, 7.0, 6.0, 8.0, 9.0, 7.5, 8.5, 9.5, 10.0, 11.0]


def run(values, **options):
    table = pa.table({"SLOT": pa.array(values, pa.float64())})
    return KalmanFilter().execute(Inputs(table, {"SLOT": ["SLOT"]}), OPTIONS | options)


def test_a_random_walk_starts_at_the_first_value():
    result = run(VALUES)
    assert result.rows is Rows.INPUT
    columns = result.columns

    level, variance, likelihood = 5.0, 10.0, 0.0
    for row, value in enumerate(VALUES):
        variance += 0.5
        assert columns["predicted"][row] == pytest.approx(level)
        surprise = value - level
        likelihood -= (math.log(2 * math.pi * (variance + 2)) + surprise**2 / (variance + 2)) / 2
        gain = variance / (variance + 2)
        level, variance = level + gain * surprise, variance * (1 - gain)
        assert columns["filtered_level"][row] == pytest.approx(level)
        assert columns["level_variance"][row] == pytest.approx(variance)
    assert columns["level_upper"][-1] - level == pytest.approx(1.6449 * math.sqrt(variance), rel=1e-4)
    assert level - columns["level_lower"][-1] == pytest.approx(1.6449 * math.sqrt(variance), rel=1e-4)
    assert columns["log_likelihood"][-1] == pytest.approx(likelihood)
    assert np.isnan(columns["log_likelihood"][:-1]).all()
    for name in ("filtered_trend", "trend_upper", "trend_lower"):
        assert np.isnan(columns[name]).all()


def test_constant_velocity_also_follows_a_trend_that_starts_at_zero():
    columns = run(VALUES, model_type="constant_velocity").columns
    # Before the first row: level 5 and trend 0, each with variance 10.
    assert columns["predicted"][0] == pytest.approx(5)
    assert columns["filtered_trend"][0] == pytest.approx(0)
    level = 10 + 10 + 0.5
    assert columns["level_variance"][0] == pytest.approx(level * 2 / (level + 2))
    # The trend moves the level, so the first surprise moves both.
    surprise = 7 - columns["predicted"][1]
    assert surprise > 0 and columns["filtered_trend"][1] > 0
    assert (columns["trend_lower"] < columns["filtered_trend"]).all()
    assert (columns["filtered_trend"] < columns["trend_upper"]).all()


def test_too_few_or_unusable_values():
    result = run(VALUES[:9])
    assert {len(column) for column in result.columns.values()} == {0}
    assert result.warnings[0].startswith("too little history: 9 rows")
    with pytest.raises(ExecutionFailed, match="every value must be a finite number"):
        run([*VALUES, math.nan])
