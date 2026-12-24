"""Priors and views, each fixed or from an input."""

import numpy as np
import pytest
from allocators import NAMES, returns, run

from epochscript_extension.errors import ExecutionFailed, OptionsRefused

VALUES = returns()
YEAR = 252 * VALUES[60:120].mean(axis=0)
PAIR = {
    "asset_order": ["C", "A"], "view_loadings": [-1, 1, 0, 1], "view_returns": [0.05, 0.2],
    "view_order": ["A over C", "A"],
}  # fmt: skip


def last(more=None, values=VALUES, **chosen):
    return {name: column[-1] for name, column in run("black_litterman", values, more, **chosen).columns.items()}


def test_without_a_view_the_posterior_is_the_prior():
    found = last()
    np.testing.assert_allclose(found["posterior_return"], found["equilibrium_return"])
    np.testing.assert_allclose(found["prior_weight"], 0.2)
    np.testing.assert_allclose(found["posterior_weight"], 0.2)
    np.testing.assert_allclose(last(prior_mode="equal")["posterior_return"], 0.2)
    found = last(prior_mode="zero", maximize_quadratic_utility=True)
    assert found["posterior_return"].tolist() == [0] * 5 and np.isnan(found["normalized_posterior_weight"]).all()


def test_the_same_prior_from_an_option_or_an_input():
    prior = np.array([0.02, 0.03, 0.05, 0.04, 0.06])
    listed = last(prior_returns=prior[::-1].tolist(), asset_order=NAMES[::-1])["posterior_return"]
    np.testing.assert_allclose(listed, prior)
    np.testing.assert_allclose(last({"expected_returns": prior / 252})["posterior_return"], prior)
    np.testing.assert_allclose(
        last(moments={"expected_returns": dict(zip(NAMES, prior / 252))})["posterior_return"], prior
    )


def test_sizes_of_the_market_set_the_prior():
    found = last({"market_weights": np.array([3.0, 1, -5, 0, 0])})
    np.testing.assert_allclose(found["prior_weight"], [0.75, 0.25, 0, 0, 0])
    np.testing.assert_allclose(found["normalized_posterior_weight"], [0.75, 0.25, 0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(last({"market_weights": np.zeros(5)})["prior_weight"], 0.2)


def test_the_historical_blend_is_asked_for_by_name():
    found = last(historical_prior_blend=True, tau=0.5)
    np.testing.assert_allclose(found["posterior_return"], (found["equilibrium_return"] + 0.5 * YEAR) / 1.5)


def test_a_view_from_an_option_or_an_input():
    fixed = last(**PAIR, view_confidences=[0.5, 0.8])
    assert fixed["posterior_return"][0] > fixed["equilibrium_return"][0]
    order = {"view_order": PAIR["view_order"]}
    loadings = np.broadcast_to(np.array([[1, 1], [0, 0], [-1, 0], [0, 0], [0, 0]]), (130, 5, 2))
    pairs = {
        "view_loadings": loadings,
        "view_returns": np.broadcast_to([0.05, 0.2], (130, 5, 2)),
        "view_confidences": np.broadcast_to([0.5, 0.8], (130, 5, 2)),
    }
    moving = last({name: (value, order["view_order"]) for name, value in pairs.items()}, **order)
    np.testing.assert_allclose(moving["posterior_return"], fixed["posterior_return"])


def test_a_single_view_is_a_list_of_one():
    single = last({"view": np.array([1.0, 0, -1, 0, 0])}, view_return=0.05, view_confidence=0.7)
    listed = {"asset_order": ["A", "C"], "view_loadings": [1, -1], "view_returns": [0.05], "view_confidences": [0.7]}
    np.testing.assert_allclose(single["posterior_return"], last(**listed)["posterior_return"])
    np.testing.assert_allclose(last({"view": np.zeros(5)})["posterior_return"], last()["posterior_return"])


def test_confidence_of_zero_leaves_a_view_out_and_one_makes_it_certain():
    found = last(**PAIR, view_confidences=[0, 0])
    np.testing.assert_allclose(found["posterior_return"], found["equilibrium_return"])
    found = last(**PAIR, view_confidences=[1, 0])["posterior_return"]
    assert found[0] - found[2] == pytest.approx(0.05)


def test_certain_views_may_repeat_but_not_contradict():
    twice = {"asset_order": ["A"], "view_loadings": [1, 1], "view_confidences": [1, 1]}
    assert last(**twice, view_returns=[0.3, 0.3])["posterior_return"][0] == pytest.approx(0.3)
    with pytest.raises(ExecutionFailed, match="views without any uncertainty contradict each other"):
        last(**twice, view_returns=[0.3, 0.5])


def test_uncertainty_of_the_views_has_a_row_and_a_column_for_each():
    certain, loose = (last(**PAIR, view_covariance=[v, 0, 0, v])["posterior_return"] for v in (1e-12, 1e6))
    assert certain[0] - certain[2] == pytest.approx(0.05) and certain[0] == pytest.approx(0.2)
    np.testing.assert_allclose(loose, last()["posterior_return"], atol=1e-6)


def test_the_posterior_covariance_is_for_one_observation():
    names = ["later", *NAMES[::-1]]
    found = last(**PAIR, emit_posterior_covariance=True, posterior_covariance_assets=names)["posterior_covariance"]
    assert found.shape == (5, 6) and np.isnan(found[:, 0]).all()
    matrix = found[:, :0:-1]
    np.testing.assert_allclose(matrix, matrix.T)
    sample = np.cov(VALUES[60:120], rowvar=False)
    assert (np.diag(matrix) > np.diag(sample)).all() and (np.diag(matrix) < 1.06 * np.diag(sample)).all()


def test_a_missing_view_means_no_weights():
    view = np.tile([1.0, 0, -1, 0, 0], (130, 1))
    view[80, 1] = np.nan
    weights = run("black_litterman", VALUES, {"view": view}).columns["weight"]
    assert np.isnan(weights[80:100]).all() and not np.isnan(weights[60:80]).any()


def test_a_view_needs_the_assets_it_is_about():
    values = VALUES.copy()
    values[70, 2] = np.nan
    assert last({"view": np.array([1.0, -1, 0, 0, 0])}, values)["weight"][2] == 0
    for more, chosen in (({"view": np.array([1.0, 0, -1, 0, 0])}, {}), ({}, PAIR)):
        with pytest.raises(ExecutionFailed, match="a view is about an asset that lacks the history"):
            last(more, values, **chosen)


def tuples(shape, names):
    return np.zeros((130, 5, shape)), names


@pytest.mark.parametrize(
    ("more", "chosen", "message"),
    [
        ({}, {"view_returns": [0.1]}, "views need both view_loadings and view_returns"),
        ({}, PAIR | {"view_returns": [0.1]}, "view_returns has 1 values where these views need 2"),
        ({}, PAIR | {"asset_order": ["A", "Z"]}, r"asset_order names assets that are not in the portfolio: \['Z'\]"),
        ({"view": np.ones(5)}, PAIR, "use the input 'view' or the views in view_order"),
        ({"view_returns": tuples(2, ["a", "b"])}, {}, "views that come from an input need view_order"),
        ({"view_returns": tuples(2, ["a", "b"])}, PAIR, "given both as an option and as an input"),
        ({"view_covariance": tuples(4, list("abcd"))}, PAIR | {"view_confidences": [1, 1]}, "or a view covariance, not"),
        ({"view_confidences": tuples(2, ["A", "A over C"])}, PAIR, "not in the order of view_order"),
        ({"view_confidences": (np.arange(1300.0).reshape(130, 5, 2), ["a", "b"])}, PAIR, "same values for every asset"),
        ({"expected_returns": np.ones(5)}, {"prior_mode": "zero"}, "use only one source of prior returns"),
        ({}, {"prior_returns": [0.1], "asset_order": ["A"]}, "prior_returns needs asset_order to have every asset"),
        ({}, {"emit_posterior_covariance": True, "posterior_covariance_assets": ["A"]}, "must have every asset"),
    ],
)
def test_inputs_and_options_that_do_not_agree_are_an_error(more, chosen, message):
    with pytest.raises(ExecutionFailed, match=message):
        last(more, **chosen)


@pytest.mark.parametrize(
    ("chosen", "message"),
    [
        ({"tau": 0}, "tau must be more than 0"),
        ({"view_order": ["a", "a"]}, "view_order must have a different name in each place"),
        ({"view_confidences": [1.5]}, "view_confidences must be between 0 and 1"),
        ({"view_confidences": [1], "view_covariance": [1]}, "use view_confidences or view_covariance, not both"),
        ({"prior_returns": [1], "asset_order": ["A"], "prior_mode": "zero"}, "use only one of prior_returns and prior"),
        ({"prior_returns": [1, 2], "asset_order": ["A"]}, "prior_returns needs a value for each name in asset_order"),
        ({"emit_posterior_covariance": True}, "needs posterior_covariance_assets"),
        ({"mandate": {"net_investment": 0}}, "net_investment must be 1"),
    ],
)
def test_options_that_do_not_agree_are_refused(chosen, message):
    with pytest.raises(OptionsRefused, match=message):
        last(**chosen)


def test_a_market_neutral_portfolio_needs_quadratic_utility():
    mandate = {"net_investment": 0, "default_bounds": {"lower": -1, "upper": 1}}
    weights = last(**PAIR, mandate=mandate, maximize_quadratic_utility=True)["weight"]
    assert weights.sum() == pytest.approx(0, abs=1e-7) and weights[0] > 0.1
