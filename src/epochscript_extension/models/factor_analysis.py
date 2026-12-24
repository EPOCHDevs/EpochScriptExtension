"""`cs_factor_analysis`: scipy's correlation between a signal and later returns, across the assets."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from ..model import Inputs, Model, Options, Outputs, Rows
from .regression import too_few_assets

CORRELATIONS = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}
PERFECT = 1e-10  # a squared correlation this close to 1 differs from it by rounding only
NO_SPREAD = 1e-15


class CsFactorAnalysis(Model):
    id = "cs_factor_analysis"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        signal, returns = inputs.numbers("signal_x"), inputs.numbers("signal_y")
        correlation = CORRELATIONS[options["method"]]
        complete = np.isfinite(signal) & np.isfinite(returns)
        counts = complete.sum(axis=1)
        ic = np.full(len(signal), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", stats.ConstantInputWarning)  # its correlation is missing
            for row in np.flatnonzero(counts >= options["min_obs"]):
                assets = complete[row]
                ic[row] = correlation(signal[row, assets], returns[row, assets]).statistic

        # The metadata promises this one t-statistic and its p-value for every method.
        freedom, left = np.maximum(counts - 2, 1), 1 - ic**2
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(left < PERFECT, np.sign(ic) * np.inf, ic * np.sqrt(freedom / left))
        p = np.where(np.isfinite(t), 2 * stats.t.sf(np.abs(t), freedom), np.nan)
        columns = {"ic": ic, "t_stat": t, "p_value": p, "ir": _information_ratio(ic, options["ir_window"])}
        return Outputs(Rows.INPUT, columns, too_few_assets(signal, options))


def _information_ratio(ic: np.ndarray, window: int) -> np.ndarray:
    ratio = np.full(len(ic), np.nan)
    for row in range(window - 1, len(ic)):
        seen = ic[row + 1 - window : row + 1]
        seen = seen[~np.isnan(seen)]
        if len(seen) >= 2 and (spread := seen.std(ddof=1)) > NO_SPREAD:
            ratio[row] = seen.mean() / spread
    return ratio
