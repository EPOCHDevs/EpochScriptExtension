"""What every allocator has in common: when it decides, what it may hold and whose estimates it uses."""

import warnings

import numpy as np
import pytest
from allocators import ALLOCATORS, NAMES, returns, run

from epochscript_extension.errors import ExecutionFailed, OptionsRefused
from epochscript_extension.portfolio import allocate, decisions

ROLLING = {"window_type": "Rolling", "lookback": 3, "step_size": 2, "max_weight": 1.0}
GONE = np.nan


def when(values, **changes):
    found = decisions(np.array(values, float), ROLLING | changes)
    return [(d.row, d.held.tolist(), d.assets.tolist(), d.returns[:, 0].tolist()) for d in found]


def test_a_decision_uses_the_rows_before_it_and_holds_until_the_next():
    values = np.arange(8.0)[:, None]
    assert when(values) == [(3, [3, 4], [0], [0, 1, 2]), (5, [5, 6], [0], [2, 3, 4]), (7, [7], [0], [4, 5, 6])]
    grown = when(values, window_type="Expanding")
    assert [window for *_, window in grown] == [[0, 1, 2], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5, 6]]


def test_a_row_without_any_return_does_not_count():
    values = [[0, 0], [GONE, GONE], [1, 1], [2, 2], [3, 3], [GONE, GONE], [4, 4]]
    assert when(values) == [(4, [4, 6], [0, 1], [0, 1, 2])]


def test_an_asset_takes_part_once_its_window_is_complete():
    values = [[0, 0], [1, GONE], [2, 2], [3, 3], [4, 4], [5, 5]]
    assert [(row, assets) for row, _, assets, _ in when(values)] == [(3, [0]), (5, [0, 1])]


def shared(values, decide, **changes):
    return allocate("model", np.array(values, float), ROLLING | changes, decide, ("weight", "score"))


def test_rows_before_the_first_decision_and_of_an_absent_asset():
    values = [[0, GONE], [1, 1], [2, 2], [3, 3], [4, 4]]
    columns = shared(values, lambda decision: {"weight": np.ones(1), "score": 7.0}).columns
    np.testing.assert_equal(columns["weight"], [[GONE, GONE]] * 3 + [[1, 0]] * 2)
    np.testing.assert_equal(columns["score"], [[GONE, GONE]] * 3 + [[7, GONE]] * 2)


def test_no_estimate_means_no_weights_until_the_next_decision():
    answers = iter([None, {"weight": np.array([0.5, 0.5])}])
    columns = shared(np.ones((7, 2)), lambda _: next(answers)).columns
    assert np.isnan(columns["weight"][:, 0]).tolist() == [True] * 5 + [False] * 2


def test_a_lone_asset_has_its_weight_from_the_start():
    def decide(_):
        return {"weight": np.ones(1)}

    assert shared(np.ones((5, 1)), decide).columns["weight"].tolist() == [[1.0]] * 5
    capped = shared(np.ones((5, 1)), decide, max_weight=0.5).columns["weight"]
    assert np.isnan(capped[:3]).all()


def test_what_cannot_be_used_is_an_error():
    with pytest.raises(ExecutionFailed, match="a return is infinite"):
        shared([[0, np.inf]] * 5, None)
    with pytest.raises(ExecutionFailed, match="do not determine the weights"):
        shared(np.ones((5, 2)), lambda _: {"weight": np.array([GONE, 1])})


def test_the_author_hears_of_short_history_and_rough_answers():
    def rough(_):
        warnings.warn("Solution may be inaccurate. Try another solver", stacklevel=1)
        return {"weight": np.ones(2) / 2}

    assert shared(np.ones((6, 2)), rough).warnings == [
        "on 2 of 2 rebalances the solver stopped short of its usual accuracy"
    ]
    (short,) = shared(np.ones((3, 2)), rough).warnings
    assert "too little history: 3 rows" in short


@pytest.mark.parametrize("transform", ALLOCATORS)
def test_no_weight_depends_on_its_own_row_or_a_later_one(transform):
    known = returns()
    other = known.copy()
    other[100:] = returns(seed=9)[100:]
    before, after = (run(transform, values).columns["weight"] for values in (known, other))
    np.testing.assert_array_equal(before[:120], after[:120])  # decided on row 100, from the rows before it
    assert not np.array_equal(before[120:], after[120:])
    np.testing.assert_allclose(before[60:].sum(axis=1), 1)


@pytest.mark.parametrize("transform", ALLOCATORS)
def test_a_cap_holds_and_an_impossible_one_is_refused(transform):
    weights = run(transform, returns(), max_weight=0.21).columns["weight"][60:]
    assert weights.max() <= 0.21
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    with pytest.raises(ExecutionFailed, match="no portfolio"):
        run(transform, returns(), max_weight=0.19)


@pytest.mark.parametrize("transform", ["max_diversification", "risk_parity", "risk_budgeting", "hrp", "herc"])
def test_an_asset_without_risk_is_named(transform):
    values = returns()
    values[:, 3] = 0.0001
    with pytest.raises(ExecutionFailed, match="'D' never changes"):
        run(transform, values)


def test_a_window_that_grows_or_covers_everything():
    run("min_variance", returns(), window_type="Expanding")
    with pytest.raises(OptionsRefused, match="window_type must be Rolling or Expanding, got 'Full'"):
        run("min_variance", returns(), window_type="Full")


# Mandates


def test_a_mandate_holds():
    mandate = {
        "default_bounds": {"lower": -0.5, "upper": 0.5},
        "asset_bounds": {"B": {"lower": 0.1, "upper": 0.15}},
        "net_investment": 0.0,
        "exposures": [{"coefficients": {"A": 1, "C": 2}, "lower": 0.2, "upper": 0.3}],
    }
    weights = run("min_variance", returns(), mandate=mandate).columns["weight"][60:]
    assert (weights[:, 1] >= 0.1).all() and (weights[:, 1] <= 0.15).all() and (np.abs(weights) <= 0.5).all()
    np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-7)
    exposure = weights[:, 0] + 2 * weights[:, 2]
    assert (exposure > 0.2 - 1e-7).all() and (exposure < 0.3 + 1e-7).all()


@pytest.mark.parametrize(
    ("transform", "chosen", "message"),
    [
        ("min_cvar", {"mandate": {"net_investment": 0}, "max_weight": 0.5}, "use mandate or max_weight, not both"),
        ("min_cvar", {"mandate": {"asset_bounds": {"A": {"lower": 1, "upper": 0}}}}, "asset_bounds.A has a lower"),
        ("max_sharpe", {"mandate": {"net_investment": 0}}, "net_investment must be 1"),
        ("herc", {"mandate": {"default_bounds": {"lower": -1, "upper": 1}}}, "within 0 and 1"),
        ("herc", {"mandate": {"exposures": [{"coefficients": {"A": 1}}]}}, "within 0 and 1"),
    ],
)
def test_a_mandate_the_method_cannot_follow_is_refused(transform, chosen, message):
    with pytest.raises(OptionsRefused, match=message):
        run(transform, returns(), **chosen)


def test_a_mandate_is_about_the_assets_there_are():
    with pytest.raises(ExecutionFailed, match=r"mandate names assets that are not in the portfolio: \['Z'\]"):
        run("min_variance", returns(), mandate={"asset_bounds": {"Z": {"upper": 0.1}}})
    values = returns()
    values[:30, 1] = GONE
    run("min_variance", values, mandate={"asset_bounds": {"B": {"lower": 0, "upper": 0.5}}})
    with pytest.raises(ExecutionFailed, match="'B' lacks the history to be held"):
        run("min_variance", values, mandate={"asset_bounds": {"B": {"lower": 0.1, "upper": 0.5}}})


# Estimates

EXPECTED = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 1000
SPREAD = np.cov(returns(seed=4), rowvar=False)


def table(matrix):
    return {one: dict(zip(NAMES, row)) for one, row in zip(NAMES, matrix.tolist())}


def every_row(matrix):
    return np.broadcast_to(matrix, (130, 5, 5))


def sharpe(more=None, **moments):
    return run("max_sharpe", returns(), more, moments=moments).columns["weight"]


def test_estimates_from_an_option_or_an_input_are_the_same():
    fixed = sharpe(expected_returns=dict(zip(NAMES, EXPECTED)), covariance=table(SPREAD))
    turned = [4, 2, 0, 1, 3]
    named = {"expected_returns": EXPECTED, "covariance": (every_row(SPREAD[:, turned]), [NAMES[i] for i in turned])}
    np.testing.assert_allclose(sharpe(named), fixed, atol=1e-7)
    places = (every_row(SPREAD), [f"${place}" for place in range(5)])
    listed = sharpe({"expected_returns": EXPECTED, "covariance": places}, covariance_assets=NAMES)
    np.testing.assert_allclose(listed, fixed, atol=1e-7)
    assert not np.allclose(sharpe()[60:], fixed[60:], atol=1e-3)


@pytest.mark.parametrize("slot", ["expected_returns", "covariance"])
def test_an_estimate_is_read_on_the_row_of_the_decision(slot):
    expected, spread = np.tile(EXPECTED, (130, 1)), every_row(SPREAD).copy()
    column = {"expected_returns": expected, "covariance": spread}[slot]
    column[61:80] = column[81:] = GONE  # nobody looks at these
    column[80, 2] = GONE
    weights = sharpe({"expected_returns": expected, "covariance": (spread, NAMES)})
    assert np.isnan(weights).all(axis=1).tolist() == [not 60 <= row < 80 for row in range(130)]


@pytest.mark.parametrize(
    ("more", "moments", "message"),
    [
        ({"expected_returns": EXPECTED}, {"expected_returns": dict.fromkeys(NAMES, 1)}, "or the input 'expected_ret"),
        ({}, {"expected_returns": {"A": 1}}, "moments.expected_returns must have every asset and no other"),
        ({}, {"covariance": {"A": {"A": 1}}}, "moments.covariance must have every pair of assets"),
        ({}, {"covariance_assets": NAMES}, "covariance_assets needs the input 'covariance'"),
        ({"covariance": (every_row(SPREAD), list("vwxyz"))}, {}, "which do not name the assets"),
        ({"covariance": (every_row(SPREAD), NAMES)}, {"covariance_assets": NAMES[::-1]}, "do not name the assets"),
        ({"covariance": (every_row(SPREAD - 1), NAMES)}, {}, "'covariance' gives some portfolio a negative variance"),
        ({"covariance": (every_row(np.triu(SPREAD)), NAMES)}, {}, "must be finite and symmetric"),
        ({"expected_returns": EXPECTED * np.inf}, {}, "a value of 'expected_returns' is infinite"),
    ],
)
def test_an_estimate_that_does_not_fit_is_an_error(more, moments, message):
    with pytest.raises(ExecutionFailed, match=message):
        sharpe(more, **moments)


@pytest.mark.parametrize(
    ("transform", "chosen", "message"),
    [
        ("max_diversification", {"moments": {"expected_returns": {"A": 1}}}, "expected_returns has no effect"),
        ("min_cvar", {"moments": {"covariance": {"A": {"A": 1}}}}, "moments.covariance has no effect"),
        ("herc", {"clustering_moments": {"expected_returns": {"A": 1}}}, "clustering_moments.expected_returns has no"),
        ("max_sharpe", {"moments": {"covariance_assets": ["A", "A"]}}, "covariance_assets repeats a name"),
        ("max_sharpe", {"covariance_decay": 0.9}, "covariance_decay needs covariance_method to be one of"),
        ("max_sharpe", {"covariance_method": "fixed", "covariance_market_components": 2}, "needs covariance_detone"),
        ("max_sharpe", {"covariance_method": "ewma1", "covariance_decay": 1}, "must be between 0 and 1"),
        ("max_sharpe", {"covariance_method": "oas", "moments": {"covariance": table(SPREAD)}}, "not both"),
    ],
)
def test_an_option_without_effect_is_refused(transform, chosen, message):
    with pytest.raises(OptionsRefused, match=message):
        run(transform, returns(), **chosen)


def test_a_covariance_method_that_needs_more_assets_says_so():
    with pytest.raises(ExecutionFailed, match="jlogo needs at least 4 assets with the history, got 3"):
        run("min_variance", returns(assets=3), covariance_method="jlogo")


@pytest.mark.parametrize("method", ["semi", "ewma2", "ledoit", "gl", "jlogo", "shrink", "gerber1"])
def test_the_covariance_method_reaches_the_library(method):
    chosen, sample = (run("min_variance", returns(), covariance_method=m).columns["weight"] for m in (method, "hist"))
    assert not np.allclose(chosen[60:], sample[60:], atol=1e-4)
