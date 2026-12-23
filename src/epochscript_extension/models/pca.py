"""Principal components by scikit-learn, over a moving window or once on every row."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.decomposition import PCA

from ..errors import ExecutionFailed
from ..fits import Columns, rolling, whole_sample
from ..model import Inputs, Model, Options, Outputs
from ..windows import check_training_window

FEWEST = 10


class RollingPca(Model):
    id = "pca"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def train(where: str, rows: np.ndarray) -> Callable[[np.ndarray], Columns]:
            return _scores(rows, options)

        shapes, fewest = _shapes(self.id, inputs, options)
        return rolling(self.id, inputs, options, shapes, fewest, train)


class PcaFullSample(Model):
    id = "pca_full_sample"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def describe(where: str, rows: np.ndarray) -> Columns:
            return _scores(rows, options)(rows)

        shapes, fewest = _shapes(self.id, inputs, options)
        return whole_sample(self.id, inputs, options, shapes, fewest, describe)


def _shapes(transform: str, inputs: Inputs, options: Options) -> tuple[dict[str, tuple[int, ...]], int]:
    """The outputs, and the fewest rows a fit needs."""
    wanted, features = options["n_components"], inputs.features("SLOT").shape[1]
    if wanted > features:
        raise ExecutionFailed(
            f"{transform}: n_components ({wanted}) cannot exceed the number of features ({features})"
        )
    return {"components": (wanted,), "explained_variance_ratio": ()}, max(FEWEST, wanted)


def _scores(rows: np.ndarray, options: Options) -> Callable[[np.ndarray], Columns]:
    with np.errstate(invalid="ignore"):  # rows that never vary have no variance to explain
        fitted = PCA(options["n_components"]).fit(rows)
    explained = float(np.nan_to_num(fitted.explained_variance_ratio_).sum())

    def describe(later: np.ndarray) -> Columns:
        return {
            "components": fitted.transform(later),
            "explained_variance_ratio": np.full(len(later), explained),
        }

    return describe
