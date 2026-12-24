"""What each allocator adds to the shared rules."""

import numpy as np
import pytest
from allocators import NAMES, returns, run

from epochscript_extension.errors import ExecutionFailed, OptionsRefused
from epochscript_extension.models import risk_budgets
from epochscript_extension.models.hierarchy import merges

VALUES = returns()
WINDOW = VALUES[60:120]  # what the last decision looks at
MEAN, SPREAD = WINDOW.mean(axis=0), np.cov(WINDOW, rowvar=False)
OPEN = {"default_bounds": {"lower": -2, "upper": 2}}


def last(transform, more=None, **chosen):
    return run(transform, VALUES, more, **chosen).columns["weight"][-1]


def tail_loss(weights):
    return -np.sort(WINDOW @ weights)[:3].mean()  # the worst 5% of 60 rows


RISK = {
    "min_variance": lambda weights: np.sqrt(weights @ SPREAD @ weights),
    "min_semivariance": lambda weights: np.sqrt(np.mean(np.minimum(WINDOW @ weights, 0) ** 2)),
    "min_cvar": tail_loss,
}


@pytest.mark.parametrize("transform", RISK)
def test_the_targets_are_in_the_units_of_the_returns(transform):
    least = last(transform)
    target = (MEAN @ least + MEAN.max()) / 2
    earning = last(transform, objective="EfficientReturn", target_return=target)
    assert MEAN @ earning == pytest.approx(target, rel=1e-4)
    assert RISK[transform](least) < RISK[transform](earning)
    # The most return for that risk is the same portfolio.
    risking = last(transform, objective="EfficientRisk", target_risk=RISK[transform](earning))
    np.testing.assert_allclose(risking, earning, atol=2e-3)
    for objective in ({"objective": "EfficientReturn", "target_return": 1}, {"objective": "EfficientRisk", "target_risk": 0}):
        with pytest.raises(ExecutionFailed, match="no portfolio meets every limit and target"):
            last(transform, **objective)


@pytest.mark.parametrize("transform", ["min_variance", "min_semivariance"])
def test_quadratic_utility_trades_return_for_risk(transform):
    bold, careful = (last(transform, objective="QuadraticUtility", risk_aversion=each) for each in (0.01, 1e6))
    assert bold[MEAN.argmax()] == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(careful, last(transform), atol=1e-3)
    with pytest.raises(OptionsRefused, match="risk_aversion must be more than 0"):
        last(transform, objective="QuadraticUtility", risk_aversion=0)


def test_a_target_of_zero_risk_is_exact():
    values = VALUES.copy()
    values[:, 2] = 0.0001
    none = {"objective": "EfficientRisk", "target_risk": 0}
    still = run("min_variance", values, **none).columns["weight"][-1]
    np.testing.assert_allclose(still, [0, 0, 1, 0, 0], atol=1e-6)
    # What the third asset earns on every row pays for the losses of a little of the others.
    earned = values[60:120] @ run("min_semivariance", values, **none).columns["weight"][-1]
    assert earned.min() > -1e-9 and earned.mean() > 0.00011


def test_the_benchmark_counts_once_for_each_unit_invested():
    one, two = ({"default_bounds": {"lower": 0, "upper": 2}, "net_investment": net} for net in (1, 2))
    single = last("min_semivariance", benchmark=0.002, mandate=one)
    np.testing.assert_allclose(last("min_semivariance", benchmark=0.002, mandate=two), 2 * single, atol=1e-3)
    assert not np.allclose(last("min_semivariance"), single, atol=1e-3)
    assert not np.allclose(last("min_semivariance", benchmark=0.002, portfolio_downside=False), single, atol=1e-3)
    with pytest.raises(OptionsRefused, match="supports only objective=MinimumRisk"):
        last("min_semivariance", portfolio_downside=False, objective="EfficientRisk")


def test_the_worst_tail_needs_a_size():
    with pytest.raises(OptionsRefused, match="alpha must be more than 0"):
        last("min_cvar", alpha=0)
    # The mean of all losses: everything in the asset with the best mean.
    assert last("min_cvar", alpha=1)[MEAN.argmax()] == pytest.approx(1, abs=1e-5)


def test_max_sharpe_describes_its_portfolio():
    columns = run("max_sharpe", VALUES, risk_free_rate=0.02, annualization=52).columns
    weights = columns["weight"][-1]
    earned, volatility = 52 * MEAN @ weights, np.sqrt(52 * weights @ SPREAD @ weights)
    expected = {"expected_return": earned, "volatility": volatility, "sharpe_ratio": (earned - 0.02) / volatility}
    for name, value in expected.items():
        np.testing.assert_allclose(columns[name][-1], np.full(5, value))


def test_a_short_position_can_beat_the_risk_free_rate_when_no_asset_does():
    moments = {"expected_returns": dict(zip(NAMES, [-0.001, -0.004, -0.004, -0.004, -0.004]))}
    with pytest.raises(ExecutionFailed, match="no portfolio within the limits is expected to earn more"):
        last("max_sharpe", moments=moments)
    weights = last("max_sharpe", moments=moments, mandate=OPEN)
    assert weights[0] > 1 and weights.sum() == pytest.approx(1)


def test_weights_that_cancel_out_cannot_be_scaled():
    moments = {"expected_returns": dict(zip(NAMES, [0.001, -0.004, -0.004, -0.004, -0.004]))}
    with pytest.raises(ExecutionFailed, match="the best weights sum to zero or less"):
        last("max_sharpe", moments=moments, mandate={"default_bounds": {}})


def test_growth_counts_what_large_swings_cost():
    # The first asset gains 1% on average, but loses 1% a row when compounded. The second gains a steady 0.1%.
    values = np.tile([[0.21, 0.001], [-0.19, 0.001]], (65, 1))
    weights = run("max_growth", values).columns["weight"][-1]
    assert 0 < weights[0] < 1 and weights.sum() == pytest.approx(1)


# Risk budgets


def test_shares_of_risk_follow_the_budget_and_move_between_decisions():
    budget = np.array([4.0, 3, 2, 1, 0])
    columns = run("risk_budgeting", VALUES, {"budget": budget}).columns
    weights, shares = columns["weight"], columns["risk_contribution"]
    np.testing.assert_allclose(shares[[60, 80, 100, 120]], np.tile(budget / 10, (4, 1)), atol=1e-4)
    assert (weights[60:, 4] == 0).all() and (shares[60:, 4] == 0).all()
    np.testing.assert_allclose(shares[60:].sum(axis=1), 1)
    assert not np.allclose(shares[79], shares[60], atol=1e-3)
    assert np.isnan(shares[:60]).all()


def test_no_budget_means_equal_shares():
    np.testing.assert_allclose(last("risk_budgeting"), last("risk_parity"), atol=1e-5)
    for budget in ([1, 1, 1, 1, -1], [0, 0, 0, 0, 0]):
        with pytest.raises(ExecutionFailed, match="a budget must not be negative, and one must be more than 0"):
            last("risk_budgeting", {"budget": np.array(budget, float)})
    late = np.ones((130, 5))
    late[60, 2] = np.nan
    weights = run("risk_budgeting", VALUES, {"budget": late}).columns["weight"]
    assert np.isnan(weights[60:80]).all() and not np.isnan(weights[80:]).any()


def test_the_solver_gets_its_settings():
    with pytest.warns(UserWarning, match="may be inaccurate"):  # which `allocate` reports
        risk_budgets._weights("risk_parity", VALUES, np.full(5, 0.2), 1.0, {"max_iter": 3})


# Trees


def test_a_tree_is_written_on_the_order_of_its_assets():
    # A and C join first, then D and E, then B joins A and C, then all.
    linkage = np.array([[0, 2, 0.1, 2], [3, 4, 0.2, 2], [1, 5, 0.3, 3], [6, 7, 0.9, 5]])
    rank, height, above, own = merges(linkage, order=[3, 4, 1, 0, 2])
    assert rank.tolist() == [3, 2, 4, 0, 1]
    # By rank: D|E is on 0, the root on 1, B|(A C) on 2, A|C on 3.
    by_rank = [3, 4, 1, 0, 2]
    assert height[by_rank].tolist() == [0.2, 0.9, 0.3, 0.1, -1]
    assert above[by_rank].tolist() == [1, -1, 1, 2, -1]
    assert own[by_rank].tolist() == [0, 0, 2, 3, 3]


@pytest.mark.parametrize("linkage", ["single", "ward", "centroid", "DBHT"])
def test_hrp_gives_the_tree_it_used(linkage):
    columns = {name: values[-1] for name, values in run("hrp", VALUES, linkage=linkage).columns.items()}
    by_rank = np.argsort(columns["cluster_order"])
    height, above = columns["merge_height"][by_rank], columns["merge_parent"][by_rank]
    assert height[-1] == above[-1] == -1
    assert (height[:-1] > 0).all() and (above[:-1] == -1).sum() == 1
    root = int(np.flatnonzero(above[:-1] == -1)[0])
    for place in range(4):  # every merge leads to the root
        for _ in range(4):
            place = int(above[place]) if above[place] >= 0 else place
        assert place == root


def test_hrp_of_one_asset_has_no_merge():
    columns = run("hrp", VALUES[:, :1]).columns
    assert [columns[name][-1, 0] for name in ("weight", "cluster_order", "merge_height", "leaf_parent")] == [1, 0, -1, -1]


def test_dbht_needs_four_assets():
    for transform in ("hrp", "herc"):
        with pytest.raises(ExecutionFailed, match="DBHT needs at least 4 assets with the history, got 3"):
            run(transform, VALUES[:, :3], linkage="DBHT")


def test_herc_says_which_cluster_each_asset_is_in():
    columns = run("herc", VALUES, n_clusters=3).columns
    assert set(columns["cluster"][-1]) == {0, 1, 2} and (columns["num_clusters"][60:] == 3).all()
    pair = run("herc", VALUES[:, :2]).columns
    assert pair["num_clusters"][-1].tolist() == [1, 1]
    with pytest.raises(ExecutionFailed, match="n_clusters is 6, but only 5 assets have the history"):
        last("herc", n_clusters=6)


def test_a_tree_without_the_cut_asked_for_is_an_error():
    twins = VALUES[:, [0, 0, 1, 1, 2]]
    run("herc", twins, n_clusters=3)
    with pytest.raises(ExecutionFailed, match="linkage=ward cannot be cut into the clusters asked for"):
        run("herc", twins, n_clusters=4)


@pytest.mark.parametrize(
    "chosen",
    [
        {"equal_within_clusters": True}, {"risk_measure": "CVaR"}, {"codependence": "gerber2"}, {"linkage": "DBHT"},
        {"covariance_method": "semi"}, {"moments": {"covariance": dict.fromkeys(NAMES)}},
    ],
)  # fmt: skip
def test_the_options_of_herc_reach_the_library(chosen):
    if "moments" in chosen:
        spread = np.diag([1.0, 2, 3, 4, 5]).tolist()
        chosen = {"moments": {"covariance": {one: dict(zip(NAMES, row)) for one, row in zip(NAMES, spread)}}}
    assert not np.allclose(last("herc", n_clusters=2, **chosen), last("herc", n_clusters=2), atol=1e-4)


def test_herc_may_cluster_by_a_covariance_of_the_authors():
    blocks = np.eye(5) + 0.9 * (np.equal.outer([0, 1, 0, 1, 0], [0, 1, 0, 1, 0]) - np.eye(5))
    clusters = {"clustering_covariance": (np.broadcast_to(blocks, (130, 5, 5)), NAMES)}
    risk = {"covariance": clusters["clustering_covariance"]}
    for more in (clusters, risk):
        cluster = run("herc", VALUES, more, codependence="custom_cov", n_clusters=2).columns["cluster"][-1]
        assert np.unique(cluster[::2]).size == np.unique(cluster[1::2]).size == 1 and cluster[0] != cluster[1]
    for more, codependence, message in (
        (clusters, "pearson", "a clustering covariance needs codependence=custom_cov"),
        ({}, "custom_cov", "codependence=custom_cov needs a supplied covariance"),
        (clusters | risk, "custom_cov", "for the risk or for the clusters, not both"),
    ):
        with pytest.raises(ExecutionFailed, match=message):
            last("herc", more, codependence=codependence)


@pytest.mark.parametrize("measure", ["VaR", "CVaR", "TG", "EVaR", "RLVaR", "WR"])
def test_a_tail_without_a_loss_is_refused(measure):
    small = {"lookback": 20, "step_size": 252, "n_clusters": 2, "risk_measure": measure}
    last("herc", **small)
    gains = np.abs(VALUES[:25, :4]) + 0.001
    with pytest.raises(ExecutionFailed, match=f"{measure} of an asset or a cluster is not a loss"):
        run("herc", gains, **small)
    # Four assets that offset each other form one cluster, which gains on every row.
    swings = np.tile([[0.01], [-0.01]], (13, 1))[:25] * [1, 1, -1, -1, 0]
    hedged = swings + VALUES[25:50] / [100, 100, 100, 100, 1] + np.array([0.002] * 4 + [0])
    with pytest.raises(ExecutionFailed, match=f"{measure} of an asset or a cluster is not a loss"):
        run("herc", hedged, **small, codependence="abs_pearson")
    run("herc", hedged, **small | {"n_clusters": 1}, codependence="abs_pearson")


@pytest.mark.parametrize("parameters", [{"p_em": 3}, {"alpha": 2}, {"kappa": 1}])
def test_risk_parameters_the_library_cannot_use_are_refused(parameters):
    with pytest.raises(OptionsRefused, match="risk_parameters"):
        last("herc", risk_parameters=parameters)
