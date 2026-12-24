"""The code around statsmodels' tests: which windows are tested, and what each output is."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import ExecutionFailed, OptionsRefused
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models.cointegration import EngleGranger, Johansen, Kpss

NAN = np.nan
RANDOM = np.random.default_rng(3)
WALK, OTHER = 100 + RANDOM.standard_normal((2, 60)).cumsum(axis=1)
NEAR = 4 + 2 * WALK + 0.1 * RANDOM.standard_normal(60)  # cointegrated with WALK

WINDOW = {"window": 40, "min_periods": 0, "significance": 0.05, "window_type": "Rolling"}
PAIR = WINDOW | {"adf_lag": 1}
BASKET = WINDOW | {"num_vars": 2, "lag_p": 1, "det_order": 0}


def pair(y, x, **options):
    table = pa.table({"y": pa.array(y, pa.float64()), "x": pa.array(x, pa.float64())})
    return EngleGranger().execute(Inputs(table, {"y": ["y"], "x": ["x"]}), PAIR | options)


def basket(*series, **options):
    names = [f"f{place}" for place in range(len(series))]
    table = pa.table({name: pa.array(values, pa.float64()) for name, values in zip(names, series)})
    return Johansen().execute(Inputs(table, {"SLOT": names}), BASKET | options)


def rows_with_a_test(outputs, name):
    """The rows that have a result, after checking that every output agrees on them."""
    rows = np.isfinite(outputs.columns[name])
    for column in outputs.columns.values():
        assert (np.isfinite(column).reshape(len(rows), -1) == rows[:, None]).all()
    return np.flatnonzero(rows).tolist()


@pytest.mark.parametrize(
    ("run", "flag"), [(pair, "is_cointegrated"), (basket, "rank")], ids=["engle_granger", "johansen"]
)
def test_which_rows_are_tested(run, flag):
    assert rows_with_a_test(run(NEAR, WALK), flag) == list(range(39, 60))
    assert rows_with_a_test(run(NEAR, WALK, window_type="Expanding"), flag) == list(range(39, 60))

    gap = WALK.copy()
    gap[45] = NAN
    # The window counts all rows, so every window with the gap has 39 pairs.
    assert rows_with_a_test(run(NEAR, gap), flag) == list(range(39, 45))
    assert rows_with_a_test(run(NEAR, gap, min_periods=39), flag) == list(range(38, 60))

    whole = run(NEAR, WALK, window_type="Full")
    assert whole.rows is Rows.SCALAR
    assert rows_with_a_test(whole, flag) == [0]
    assert rows_with_a_test(run(NEAR[:39], WALK[:39], window_type="Full"), flag) == []


def test_the_pair_outputs_fit_together():
    columns = pair(NEAR, WALK).columns
    assert columns["hedge_ratio"][-1] == pytest.approx(2, abs=0.1)
    spread = NEAR[-1] - columns["intercept"][-1] - columns["hedge_ratio"][-1] * WALK[-1]
    assert columns["spread"][-1] == pytest.approx(spread)
    critical = [columns[f"critical_{level}pct"][-1] for level in (1, 5, 10)]
    assert critical == sorted(critical)


@pytest.mark.parametrize(("level", "name"), [(0.01, "1pct"), (0.05, "5pct"), (0.10, "10pct")])
def test_the_flag_follows_the_chosen_level(level, name):
    columns = pair(OTHER, WALK, window=20, significance=level).columns
    rows = np.isfinite(columns["adf_stat"])
    below = columns["adf_stat"][rows] < columns[f"critical_{name}"][rows]
    assert columns["is_cointegrated"][rows].tolist() == below.tolist()


def test_a_pair_on_one_line_has_a_hedge_ratio_and_no_test():
    columns = pair(3 + 2 * WALK, WALK).columns
    assert columns["hedge_ratio"][-1] == pytest.approx(2)
    assert np.isnan(columns["adf_stat"]).all() and np.isnan(columns["is_cointegrated"]).all()


def test_a_pair_that_cannot_be_tested_has_no_outputs():
    assert rows_with_a_test(pair(WALK, np.full(60, 5.0)), "is_cointegrated") == []
    assert rows_with_a_test(pair(NEAR, WALK, window=20, adf_lag=9), "is_cointegrated") == []
    assert rows_with_a_test(pair(NEAR, WALK, window=21, adf_lag=9), "is_cointegrated") == list(range(20, 60))


def test_the_basket_outputs_fit_together():
    columns = basket(NEAR, WALK).columns
    assert columns["betas"][-1] == pytest.approx([1, -2], abs=0.1)
    assert columns["spread"][-1] == pytest.approx([NEAR[-1], WALK[-1]] @ columns["betas"][-1])
    for name in ("trace_stats", "max_stats", "eigvals", "betas", "trace_crit", "max_crit"):
        assert columns[name].shape == (60, 2)


def test_the_rank_counts_the_rejections_before_the_first_that_fails():
    columns = basket(OTHER, WALK, NEAR, num_vars=3, window=20).columns
    ranks = set()
    for rank, trace, critical in zip(columns["rank"], columns["trace_stats"], columns["trace_crit"]):
        if np.isfinite(rank):
            assert (trace[: int(rank)] >= critical[: int(rank)]).all()
            assert rank == 3 or trace[int(rank)] < critical[int(rank)]
            ranks.add(rank)
    assert len(ranks) > 1


def test_the_level_chooses_the_critical_values():
    strict, usual, loose = (basket(NEAR, WALK, significance=s).columns for s in (0.01, 0.05, 0.10))
    for name in ("trace_crit", "max_crit"):
        assert (strict[name][-1] > usual[name][-1]).all() and (usual[name][-1] > loose[name][-1]).all()


@pytest.mark.parametrize("lag_p", [1, 2, 3])
@pytest.mark.parametrize("det_order", [-1, 0, 1])
@pytest.mark.parametrize(
    "series",
    [(WALK, np.full(60, 5.0)), (WALK, WALK), (WALK, 2.5 * WALK), (WALK, OTHER, WALK + OTHER)],
    ids=["constant", "copy", "multiple", "sum"],
)
def test_a_series_that_follows_from_the_others_is_not_tested(series, det_order, lag_p):
    outputs = basket(*series, num_vars=len(series), det_order=det_order, lag_p=lag_p)
    assert rows_with_a_test(outputs, "rank") == []


@pytest.mark.parametrize("det_order", [-1, 0, 1])
@pytest.mark.parametrize(("lag_p", "rows"), [(1, 6), (2, 9), (4, 15)])
def test_the_fewest_rows_of_a_basket(lag_p, rows, det_order):
    options = {"window": rows, "lag_p": lag_p, "det_order": det_order, "window_type": "Full"}
    assert rows_with_a_test(basket(OTHER[:rows], WALK[:rows], **options), "rank") == [0]
    options["window"] = rows - 1
    assert rows_with_a_test(basket(OTHER[: rows - 1], WALK[: rows - 1], **options), "rank") == []


def test_the_number_of_series_must_match():
    with pytest.raises(ExecutionFailed, match=r"num_vars \(3\) must equal the number of series \(2\)"):
        basket(NEAR, WALK, num_vars=3)


@pytest.mark.parametrize(("model", "options"), [(EngleGranger, PAIR), (Johansen, BASKET)])
@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"significance": 0.07}, "significance must be 0.01, 0.05 or 0.10, got 0.07"),
        ({"window_type": "Expanding", "min_periods": 5}, "only with window_type=Rolling"),
        ({"min_periods": 41}, r"min_periods \(41\) must not be larger than window \(40\)"),
    ],
)
def test_options_the_metadata_cannot_rule_out(model, options, changed, message):
    model().check(options)
    with pytest.raises(OptionsRefused, match=f"{model.id}: .*{message}"):
        model().check(options | changed)


KPSS = WINDOW | {"lags": 0, "deterministic": "c"}


def kpss(values, **options):
    table = pa.table({"SLOT": pa.array(values, pa.float64())})
    return Kpss().execute(Inputs(table, {"SLOT": ["SLOT"]}), KPSS | options)


def test_kpss_waits_for_present_values_and_passes_over_flat_windows():
    gap = WALK.copy()
    gap[45] = NAN
    assert rows_with_a_test(kpss(gap), "kpss_stat") == [*range(39, 45), *range(46, 60)]
    flat = np.concatenate([np.ones(45), WALK[45:]])
    assert rows_with_a_test(kpss(flat), "kpss_stat") == list(range(45, 60))
    whole = kpss(WALK, window_type="Full")
    assert whole.rows is Rows.SCALAR
    assert rows_with_a_test(whole, "kpss_stat") == [0]


@pytest.mark.parametrize(("level", "name"), [(0.01, "1pct"), (0.05, "5pct"), (0.10, "10pct")])
def test_kpss_is_stationary_when_the_statistic_is_below_the_level(level, name):
    columns = kpss(WALK, significance=level, window=20).columns
    rows = np.isfinite(columns["kpss_stat"])
    below = columns["kpss_stat"][rows] < columns[f"critical_{name}"][rows]
    assert set(below) == {True, False}
    assert columns["is_stationary"][rows].tolist() == below.tolist()


def test_kpss_options():
    with pytest.raises(OptionsRefused, match="deterministic must be c or ct, got 'nc'"):
        Kpss().check(KPSS | {"deterministic": "nc"})
    chosen, given = kpss(WALK).columns["kpss_stat"][-1], kpss(WALK, lags=1).columns["kpss_stat"][-1]
    assert chosen != given
    assert not np.isfinite(kpss(WALK[:40], lags=40).columns["kpss_stat"]).any()  # too many lags for the window
