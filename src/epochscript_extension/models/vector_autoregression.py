"""A vector autoregression by statsmodels: several series, each forecast from the past of all."""

from __future__ import annotations

import numpy as np
from statsmodels.tsa.api import VAR

from ..errors import ExecutionFailed, OptionsRefused
from ..model import Inputs, Model, Options, Outputs, Rows
from ..windows import check_training_window, too_little_history, walk_forward


class RollingVar(Model):
    """Between two fits the coefficients stay fixed, and each row's forecast starts from the row before."""

    id = "rolling_var"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)
        coefficients = 1 + options["num_vars"] * options["lags"]
        if options["window_size"] - options["lags"] <= coefficients:
            raise OptionsRefused(
                f"rolling_var: window_size ({options['window_size']}) is too small for {coefficients} "
                "coefficients in each equation"
            )

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        series, lags = inputs.features("SLOT"), options["lags"]
        count, window = options["num_vars"], options["window_size"]
        if series.shape[1] != count:
            raise ExecutionFailed(
                f"rolling_var: num_vars ({count}) must equal the number of series ({series.shape[1]})"
            )
        if not np.isfinite(series).all():
            raise ExecutionFailed("rolling_var: every value must be a finite number")
        length = max(0, len(series) - window)
        columns = {
            "forecast": np.full((length, count), np.nan),
            "forecast_error": np.full((length, count), np.nan),
            "is_stable": np.full(length, np.nan),
        }
        if len(series) < window:
            return Outputs(Rows.LAST, columns, warnings=[too_little_history(len(series), window)])

        fits, failed = walk_forward(len(series), options), 0
        for training, rows in fits:
            sample = series[training]
            if np.linalg.matrix_rank(sample - sample.mean(axis=0)) < count:
                failed += 1  # one series follows from the others
                continue
            result = VAR(sample).fit(maxlags=lags, trend="c")
            for row in range(rows.start, rows.stop):
                now = window + row
                columns["forecast"][row] = result.forecast(series[now - lags : now], steps=1)[0]
                columns["forecast_error"][row] = series[now] - columns["forecast"][row]
            columns["is_stable"][rows] = float(result.is_stable())
        warnings = [f"{failed} of {len(fits)} fits found no model, so their rows are missing"] if failed else []
        return Outputs(Rows.LAST, columns, warnings=warnings)
