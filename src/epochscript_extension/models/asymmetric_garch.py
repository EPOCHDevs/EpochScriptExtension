"""Volatility models by arch in which a fall and a rise of the same size count differently.

Between two fits the parameters stay fixed, and the variance follows the returns. So each row's
forecast knows every return before that row, and none from the row on.
"""

from __future__ import annotations

import abc

import numpy as np
from arch.univariate import EGARCH, GARCH, Normal, StudentsT, ZeroMean
from arch.univariate.volatility import VolatilityProcess

from ..errors import ExecutionFailed
from ..model import Inputs, Model, Options, Outputs, Rows
from ..windows import check_training_window, too_little_history, walk_forward


class _Rolling(Model):
    """One forecast for each row after the first window, for the row itself."""

    @abc.abstractmethod
    def process(self, options: Options) -> VolatilityProcess: ...

    @abc.abstractmethod
    def persistence(self, alpha: float, gamma: float, beta: float) -> float:
        """How much of a change in variance is left one row later."""

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        returns = inputs.numbers("SLOT")
        if not np.isfinite(returns).all():
            raise ExecutionFailed(f"{self.id}: every return must be a finite number")
        window = options["window_size"]
        names = (
            "forecast_variance", "forecast_volatility", "var_95", "var_99",
            "asymmetry", "persistence", "degrees_of_freedom",
        )  # fmt: skip
        columns = {name: np.full(max(0, len(returns) - window), np.nan) for name in names}
        if len(returns) < window:
            return Outputs(Rows.LAST, columns, warnings=[too_little_history(len(returns), window)])

        fits, failed = walk_forward(len(returns), options), 0
        for training, rows in fits:
            found = self._block(returns[training.start : window + rows.stop], training, options)
            if found is None:
                failed += 1
                continue
            for name, values in found.items():
                columns[name][rows] = values
        warnings = [f"{failed} of {len(fits)} fits found no model, so their rows are missing"] if failed else []
        return Outputs(Rows.LAST, columns, warnings=warnings)

    def _block(self, returns: np.ndarray, training: slice, options: Options) -> dict[str, np.ndarray] | None:
        """Fit on the training rows and forecast each row after them. None where there is no model."""
        fitted = training.stop - training.start
        mean, scale = returns[:fitted].mean(), returns[:fitted].std()
        if not scale > 0:
            return None  # returns that never change have no volatility
        student = options["distribution"] == "studentt"
        distribution = StudentsT() if student else Normal()
        model = ZeroMean(
            (returns - mean) / scale,  # arch's optimizer needs numbers near one
            volatility=self.process(options),
            distribution=distribution,
            rescale=False,
        )
        result = model.fit(last_obs=fitted, disp="off", show_warning=False)
        parameters = np.asarray(result.params, dtype=float)
        if result.convergence_flag != 0 or not np.isfinite(parameters).all():
            return None
        # A forecast's origin is the row before it. The last row is no origin.
        ahead = model.forecast(parameters, start=fitted - 1, horizon=1, reindex=False).variance
        volatility = np.sqrt(ahead.to_numpy()[:-1, 0]) * scale
        p, o, q = options["p"], options["o"], options["q"]
        alpha, gamma, beta = (
            part.sum() for part in np.split(parameters[1 : 1 + p + o + q], [p, p + o])
        )
        shape = parameters[-1:] if student else None
        return {
            "forecast_variance": volatility**2,
            "forecast_volatility": volatility,
            "var_95": distribution.ppf(0.95, shape) * volatility,
            "var_99": distribution.ppf(0.99, shape) * volatility,
            "asymmetry": gamma,
            "persistence": self.persistence(alpha, gamma, beta),
            "degrees_of_freedom": parameters[-1] if student else np.nan,
        }


class RollingGjrGarch(_Rolling):
    id = "rolling_gjr_garch"

    def process(self, options: Options) -> VolatilityProcess:
        return GARCH(p=options["p"], o=options["o"], q=options["q"])

    def persistence(self, alpha: float, gamma: float, beta: float) -> float:
        return alpha + gamma / 2 + beta  # half of the shocks are falls


class RollingEgarch(_Rolling):
    id = "rolling_egarch"

    def process(self, options: Options) -> VolatilityProcess:
        return EGARCH(p=options["p"], o=options["o"], q=options["q"])

    def persistence(self, alpha: float, gamma: float, beta: float) -> float:
        return beta
