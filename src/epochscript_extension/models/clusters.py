"""k-means and DBSCAN by scikit-learn. Each one runs over a moving window, or once on every row."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import NearestNeighbors

from ..errors import ExecutionFailed
from ..fits import Columns, rolling, whole_sample
from ..model import Inputs, Model, Options, Outputs
from ..windows import check_training_window

STARTS = 10  # k-means keeps the best of these. The seed is fixed, so a study repeats exactly.
NOISE = -1


class RollingKMeans(Model):
    id = "kmeans"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def train(where: str, rows: np.ndarray) -> Callable[[np.ndarray], Columns]:
            return _nearest_centre(_kmeans(where, rows, options))

        return rolling(self.id, inputs, options, _centres(options), 2 * options["num_clusters"], train)


class KMeansFullSample(Model):
    id = "kmeans_full_sample"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def describe(where: str, rows: np.ndarray) -> Columns:
            return _nearest_centre(_kmeans(where, rows, options))(rows)

        return whole_sample(
            self.id, inputs, options, _centres(options), 2 * options["num_clusters"], describe
        )


class RollingDbscan(Model):
    id = "dbscan"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def train(where: str, rows: np.ndarray) -> Callable[[np.ndarray], Columns]:
            labels = _dbscan(rows, options)
            count, inside = labels.max() + 1, labels != NOISE
            if not count:
                return lambda later: _labelled(np.full(len(later), NOISE), count)
            clustered = NearestNeighbors(n_neighbors=1).fit(rows[inside])

            def describe(later: np.ndarray) -> Columns:
                distance, position = clustered.kneighbors(later)
                near = distance[:, 0] <= options["epsilon"]
                return _labelled(np.where(near, labels[inside][position[:, 0]], NOISE), count)

            return describe

        return rolling(self.id, inputs, options, DENSITY, 2 * options["min_points"], train)


class DbscanFullSample(Model):
    id = "dbscan_full_sample"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def describe(where: str, rows: np.ndarray) -> Columns:
            labels = _dbscan(rows, options)
            return _labelled(labels, labels.max() + 1)

        return whole_sample(self.id, inputs, options, DENSITY, 2 * options["min_points"], describe)


DENSITY = {"cluster_label": (), "is_anomaly": (), "cluster_count": ()}


def _centres(options: Options) -> dict[str, tuple[int, ...]]:
    return {"cluster_label": (), "cluster_dists": (options["num_clusters"],)}


def _kmeans(where: str, rows: np.ndarray, options: Options) -> KMeans:
    wanted = options["num_clusters"]
    model = KMeans(wanted, n_init=STARTS, max_iter=options["max_iterations"], random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # too few different rows: refused below
        found = len(np.unique(model.fit(rows).labels_))
    if found < wanted:
        raise ExecutionFailed(f"{where}: the rows form only {found} of the {wanted} clusters")
    return model


def _nearest_centre(model: KMeans) -> Callable[[np.ndarray], Columns]:
    def describe(rows: np.ndarray) -> Columns:
        distances = model.transform(rows)
        return {"cluster_label": distances.argmin(axis=1), "cluster_dists": distances}

    return describe


def _dbscan(rows: np.ndarray, options: Options) -> np.ndarray:
    return DBSCAN(eps=options["epsilon"], min_samples=options["min_points"]).fit(rows).labels_


def _labelled(labels: np.ndarray, count: int) -> Columns:
    return {
        "cluster_label": labels,
        "is_anomaly": labels == NOISE,
        "cluster_count": np.full(len(labels), count),
    }
