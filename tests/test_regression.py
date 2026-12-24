"""The code around statsmodels' regressions: which rows each one uses, and when there is no line."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import ExecutionFailed, OptionsRefused
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models import regression

NAN = np.nan
RANDOM = np.random.default_rng(5)
X, OTHER, NOISE = RANDOM.standard_normal((3, 30))
Y = 3 + 2 * X - OTHER + 0.1 * NOISE

WINDOW = {"window": 12, "window_type": "Rolling"}


def run(model, options, **slots):
    """Each slot is one column, or a list of them. A column with two axes has one for the assets."""
    table, names = {}, {}
    for slot, columns in slots.items():
        columns = columns if isinstance(columns, list) else [columns]
        names[slot] = [f"{slot}_{place}" for place in range(len(columns))]
        table |= {name: column(values) for name, values in zip(names[slot], columns)}
    return model().execute(Inputs(pa.table(table), names), options)


def column(values):
    values = np.asarray(values, float)
    if values.ndim == 1:
        return pa.array(values)
    return pa.FixedSizeListArray.from_arrays(values.reshape(-1), values.shape[1])


def line(y=Y, x=X, **options):
    return run(regression.LinearFit, WINDOW | options, y=y, x=x)


def plane(y=Y, x=X, other=OTHER, **options):
    options = WINDOW | {"num_vars": 2, "min_periods": 0} | options
    return run(regression.MultiLinearFit, options, y=y, x_vars=[x, other])


def rows_with(values):
    return np.flatnonzero(np.isfinite(values)).tolist()


# Windows


@pytest.mark.parametrize("fit", [line, plane])
def test_which_rows_have_a_line(fit):
    assert rows_with(fit().columns["r_squared"]) == list(range(11, 30))
    assert rows_with(fit(window_type="Expanding").columns["r_squared"]) == list(range(11, 30))
    whole = fit(window_type="Full")
    assert (whole.rows, rows_with(whole.columns["r_squared"])) == (Rows.SCALAR, [0])
    assert rows_with(fit(window=31, window_type="Full").columns["r_squared"]) == []


def test_a_window_with_a_gap_needs_min_periods():
    gap = X.copy()
    gap[20] = NAN
    assert rows_with(plane(x=gap).columns["intercept"]) == list(range(11, 20))
    columns = plane(x=gap, min_periods=11).columns
    assert rows_with(columns["intercept"]) == list(range(10, 30))
    # Row 20 has a line from the rows before it, and no value of its own to compare.
    assert rows_with(columns["residual"]) == [*range(10, 20), *range(21, 30)]


@pytest.mark.parametrize("window_type", ["Rolling", "Expanding", "Full"])
def test_the_outputs_describe_the_newest_row(window_type):
    columns = line(window_type=window_type).columns
    fitted = columns["intercept"][-1] + columns["slope"][-1] * X[-1]
    assert columns["fitted"][-1] == pytest.approx(fitted)
    assert columns["residual"][-1] == pytest.approx(Y[-1] - fitted)

    columns = plane(window_type=window_type).columns
    fitted = columns["intercept"][-1] + columns["coefficients"][-1] @ [X[-1], OTHER[-1]]
    assert columns["residual"][-1] == pytest.approx(Y[-1] - fitted)


def test_beta_is_the_slope_of_the_asset_on_the_market():
    outputs = run(regression.Beta, WINDOW, asset_returns=Y, market_returns=X)
    np.testing.assert_array_equal(outputs.columns["result"], line().columns["slope"])


@pytest.mark.parametrize(
    ("model", "options", "message"),
    [
        (regression.MultiLinearFit, {"num_vars": 12}, "window (12) must be larger than num_vars (12)"),
        (regression.LinRegSlope, {"period": 1}, "a line needs a period of at least 2, got 1"),
    ],
)
def test_options_that_never_give_a_line_are_refused(model, options, message):
    with pytest.raises(OptionsRefused) as refusal:
        model().check(WINDOW | {"num_vars": 2, "min_periods": 0} | options)
    assert str(refusal.value) == f"{model.id}: {message}"


# No single best line


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e9])
def test_regressors_that_follow_from_each_other_have_no_line(scale):
    assert rows_with(plane(other=scale * X).columns["intercept"]) == []
    assert rows_with(plane(other=np.full(30, scale)).columns["intercept"]) == []
    # A different size alone is not a reason to refuse.
    columns = plane(other=scale * OTHER).columns
    assert columns["coefficients"][-1] == pytest.approx([2, -1 / scale], rel=0.2)


def test_a_series_that_never_moves_has_a_flat_line_and_no_r_squared():
    columns = line(y=np.full(30, 7.0)).columns
    assert columns["slope"][-1] == pytest.approx(0, abs=1e-12)
    assert columns["intercept"][-1] == pytest.approx(7)
    assert rows_with(columns["r_squared"]) == []


# A line on the bar number


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (regression.LinReg, 11),  # the line at the newest bar
        (regression.LinRegSlope, 2),
        (regression.LinRegIntercept, 3),  # at the window's first bar
        (regression.Tsf, 13),  # at the next bar
    ],
)
def test_where_each_line_is_read(model, expected):
    result = run(model, {"period": 5}, SLOT=np.array([3, 5, 7, 9, 11])).columns["result"]
    assert rows_with(result) == [4]
    assert result[4] == pytest.approx(expected)


def test_every_window_gets_its_own_line_and_a_gap_does_not_count():
    # One window more than a call of the library fits, after the gap and the first five rows.
    values = np.cumsum(RANDOM.standard_normal(regression.WINDOWS_PER_FIT + 7))
    values[7] = NAN
    slopes = run(regression.LinRegSlope, {"period": 6}, SLOT=values).columns["result"]
    assert rows_with(slopes) == [5, 6, *range(8, len(values))]
    for row in (8, len(values) - 1):
        newest = values[: row + 1][np.isfinite(values[: row + 1])][-6:]
        assert slopes[row] == pytest.approx(np.polyfit(np.arange(6), newest, 1)[0])


# Across the assets


def test_each_time_uses_the_assets_that_have_every_value():
    y, x, other = (series.reshape(5, 6).copy() for series in (Y, X, OTHER))
    y[1, 2] = x[2, 4] = NAN  # five of six assets left
    y[3, :3] = NAN  # three left
    options = {"min_obs": 4, "num_vars": 2}
    outputs = run(regression.CsMultiLinearFit, options, y=y, x_vars=[x, other])
    columns = outputs.columns
    assert (outputs.rows, outputs.warnings) == (Rows.INPUT, [])
    assert rows_with(columns["r_squared"]) == [0, 1, 2, 4]
    slopes = columns["coefficients"][:, None]
    fitted = columns["intercept"][:, None] + slopes[..., 0] * x + slopes[..., 1] * other
    np.testing.assert_allclose(columns["residual"], y - fitted)
    assert np.isnan(columns["residual"]).sum() == 1 + 1 + 6

    one = run(regression.CsLinearFit, options, y=y, x=x).columns
    assert rows_with(one["slope"]) == [0, 1, 2, 4]
    assert rows_with(one["fitted"]) == []
    beta = run(regression.CsBeta, options, asset_returns=y, market_returns=x).columns["result"]
    np.testing.assert_array_equal(beta, one["slope"])


def test_too_few_assets_is_a_warning():
    asset, market = Y.reshape(15, 2), X.reshape(15, 2)
    outputs = run(regression.CsBeta, {"min_obs": 3}, asset_returns=asset, market_returns=market)
    assert outputs.warnings == ["too few assets: 2 where min_obs asks for 3. It produces no output here"]
    assert rows_with(outputs.columns["result"]) == []


def test_num_vars_must_match_the_regressors():
    with pytest.raises(ExecutionFailed, match=r"num_vars \(3\) must equal the number of regressors \(2\)"):
        plane(num_vars=3)


# A saved regression


def saved(y, x, **options):
    return run(regression.OlsFit, {"fit_intercept": True} | options, SLOT=x, target=y)


def test_a_saved_regression_predicts_later_rows():
    gap = Y.copy()
    gap[3] = NAN
    fit = saved(gap, [X, OTHER])
    assert fit.state["target_mean"] == pytest.approx(np.nanmean(gap))
    later = pa.table({"a": [1.0, NAN], "b": [0.5, 1.0]})
    inputs = Inputs(later, {"SLOT": ["a", "b"]}, saved=fit.state)
    columns = regression.OlsInfer().execute(inputs, {}).columns
    slopes = fit.state["slopes"]
    assert columns["prediction"][0] == pytest.approx(fit.state["intercept"] + slopes[0] + 0.5 * slopes[1])
    assert np.isnan(columns["prediction"][1])
    assert columns["baseline"].tolist() == [fit.state["target_mean"]] * 2

    assert saved(Y, [X], fit_intercept=False).state["intercept"] == 0
    with pytest.raises(ExecutionFailed, match="1 predictors for a model fitted on 2"):
        regression.OlsInfer().execute(Inputs(later, {"SLOT": ["a"]}, saved=fit.state), {})


@pytest.mark.parametrize(
    ("y", "x", "message"),
    [
        (Y, [X, 2 * X], "a predictor never changes, or follows exactly from the others"),
        (Y[:2], [X[:2], OTHER[:2]], "2 usable rows where this fit needs at least 3"),
    ],
)
def test_a_fit_without_one_answer_fails(y, x, message):
    with pytest.raises(ExecutionFailed, match=message):
        saved(y, x)
