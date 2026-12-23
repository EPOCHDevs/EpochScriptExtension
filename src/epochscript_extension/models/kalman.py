"""`kalman_filter`: statsmodels' structural models, with the variances the author gives."""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.tsa.statespace.structural import UnobservedComponents

from ..errors import ExecutionFailed
from ..model import Inputs, Model, Options, Outputs, Rows

LEVELS = {"random_walk": "local level", "constant_velocity": "local linear trend"}
FEWEST_ROWS = 10


class KalmanFilter(Model):
    id = "kalman_filter"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        values = inputs.numbers("SLOT")
        if not np.isfinite(values).all():
            raise ExecutionFailed("kalman_filter: every value must be a finite number")
        names = (
            "filtered_level", "level_upper", "level_lower", "level_variance",
            "filtered_trend", "trend_upper", "trend_lower", "predicted", "log_likelihood",
        )  # fmt: skip
        if len(values) < FEWEST_ROWS:
            warning = (
                f"too little history: {len(values)} rows where the filter needs at least {FEWEST_ROWS}. "
                "It produces no output here"
            )
            return Outputs(Rows.LAST, {name: np.empty(0) for name in names}, warnings=[warning])

        model = UnobservedComponents(values, level=LEVELS[options["model_type"]])
        size, moving = model.k_states, options["process_noise"]
        model.update(np.array([options["obs_noise"], *([moving] * size)]))
        # The state before the first row: at the first value, with no trend. The library wants what
        # that makes of the first row itself.
        transition = model.ssm["transition"]
        before = np.array([values[0], 0.0])[:size]
        model.ssm.initialize_known(
            transition @ before,
            options["initial_state_cov"] * transition @ transition.T + moving * np.eye(size),
        )
        model.ssm.loglikelihood_burn = 0  # the first rows count: the state before them is given
        result = model.ssm.filter()

        reach = stats.norm.ppf((1 + options["confidence_level"]) / 2)
        columns = {name: np.full(len(values), np.nan) for name in names}
        for state, name in enumerate(("level", "trend")[:size]):
            middle, variance = result.filtered_state[state], result.filtered_state_cov[state, state]
            columns[f"filtered_{name}"] = middle
            columns[f"{name}_upper"] = middle + reach * np.sqrt(variance)
            columns[f"{name}_lower"] = middle - reach * np.sqrt(variance)
        columns["level_variance"] = result.filtered_state_cov[0, 0]
        columns["predicted"] = result.predicted_state[0, :-1]
        columns["log_likelihood"][-1] = result.llf_obs.sum()
        return Outputs(Rows.INPUT, columns)
