"""The code around scipy's correlations: which times have one, and the statistics made from it."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from scipy import stats

from epochscript_extension.model import Inputs
from epochscript_extension.models.factor_analysis import CsFactorAnalysis

RANDOM = np.random.default_rng(9)
SIGNAL = RANDOM.standard_normal((40, 8))
RETURNS = SIGNAL + RANDOM.standard_normal((40, 8))
OPTIONS = {"method": "pearson", "min_obs": 5, "ir_window": 20}


def analyse(signal=SIGNAL, returns=RETURNS, **options):
    assets = signal.shape[1]
    columns = {
        name: pa.FixedSizeListArray.from_arrays(values.reshape(-1), assets)
        for name, values in {"signal_x": signal, "signal_y": returns}.items()
    }
    slots = {name: [name] for name in columns}
    return CsFactorAnalysis().execute(Inputs(pa.table(columns), slots), OPTIONS | options)


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
def test_the_statistics_follow_from_the_correlation(method):
    columns = analyse(method=method).columns
    ic = columns["ic"]
    np.testing.assert_allclose(columns["t_stat"], ic * np.sqrt(6 / (1 - ic**2)))
    np.testing.assert_allclose(columns["p_value"], 2 * stats.t.sf(np.abs(columns["t_stat"]), 6))


def test_a_missing_asset_is_left_out_and_too_few_give_nothing():
    signal, returns = SIGNAL.copy(), RETURNS.copy()
    signal[0, 0] = returns[1, :4] = np.nan
    columns = analyse(signal, returns).columns
    assert columns["ic"][0] == pytest.approx(np.corrcoef(SIGNAL[0, 1:], RETURNS[0, 1:])[0, 1])
    assert columns["t_stat"][0] == pytest.approx(columns["ic"][0] * np.sqrt(5 / (1 - columns["ic"][0] ** 2)))
    assert np.isnan([columns[name][1] for name in columns]).all()


def test_the_ends_of_the_scale():
    signal = np.stack([SIGNAL[0], SIGNAL[0], np.full(8, 3.0)])
    returns = np.stack([2 * SIGNAL[0] + 1, -SIGNAL[0], RETURNS[0]])
    columns = analyse(signal, returns).columns
    assert columns["t_stat"][:2].tolist() == [np.inf, -np.inf]
    assert np.isnan(columns["p_value"]).all()
    assert np.isnan([columns["ic"][2], columns["t_stat"][2]]).all()  # a signal that is the same everywhere


def test_the_information_ratio_reads_the_last_window():
    signal = SIGNAL.copy()
    signal[30] = np.nan
    columns = analyse(signal).columns
    assert np.flatnonzero(np.isfinite(columns["ir"])).tolist() == list(range(19, 40))
    seen = np.delete(columns["ic"], 30)[-19:]
    assert columns["ir"][-1] == pytest.approx(seen.mean() / seen.std(ddof=1))

    same = np.tile(SIGNAL[0], (40, 1))
    assert np.isnan(analyse(same, 2 * same).columns["ir"]).all()  # no spread to divide by


def test_too_few_assets_is_a_warning():
    outputs = analyse(SIGNAL[:, :4], RETURNS[:, :4])
    assert outputs.warnings == ["too few assets: 4 where min_obs asks for 5. It produces no output here"]
