"""Feature scaling by scikit-learn. Each scaler runs over a moving window, or once on every row."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ..fits import Columns, rolling, whole_sample
from ..model import Inputs, Model, Options, Outputs
from ..windows import check_training_window

FEWEST = 2  # one row has no spread to scale by


class RollingZScore(Model):
    id = "ml_zscore"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _rolling(self.id, inputs, options, StandardScaler)


class RollingMinMax(Model):
    id = "ml_minmax"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _rolling(self.id, inputs, options, MinMaxScaler)


class RollingRobust(Model):
    id = "ml_robust"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _rolling(self.id, inputs, options, RobustScaler)


class ZScoreFullSample(Model):
    id = "ml_zscore_full_sample"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _whole_sample(self.id, inputs, options, StandardScaler)


class MinMaxFullSample(Model):
    id = "ml_minmax_full_sample"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _whole_sample(self.id, inputs, options, MinMaxScaler)


class RobustFullSample(Model):
    id = "ml_robust_full_sample"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return _whole_sample(self.id, inputs, options, RobustScaler)


def _rolling(transform: str, inputs: Inputs, options: Options, scaler: type) -> Outputs:
    def train(where: str, rows: np.ndarray) -> Callable[[np.ndarray], Columns]:
        fitted = scaler().fit(rows)
        return lambda later: {"result": fitted.transform(later)}

    return rolling(transform, inputs, options, _as_many_as(inputs), FEWEST, train)


def _whole_sample(transform: str, inputs: Inputs, options: Options, scaler: type) -> Outputs:
    def describe(where: str, rows: np.ndarray) -> Columns:
        return {"result": scaler().fit_transform(rows)}

    return whole_sample(transform, inputs, options, _as_many_as(inputs), FEWEST, describe)


def _as_many_as(inputs: Inputs) -> dict[str, tuple[int, ...]]:
    return {"result": (inputs.features("SLOT").shape[1],)}
