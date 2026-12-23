"""The code around scikit-learn: labels for later rows, noise, and fits that cannot be used."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import ExecutionFailed
from epochscript_extension.model import Inputs
from epochscript_extension.models.clusters import (
    DbscanFullSample,
    KMeansFullSample,
    RollingDbscan,
    RollingKMeans,
)

ROLLING = {
    "window_size": 10, "window_type": "Rolling", "refit_every": 5, "predict_step": 1,
    "min_training_samples": 10,
}  # fmt: skip
WHOLE = {"min_training_samples": 10}
KMEANS = {"num_clusters": 2, "max_iterations": 20}
DBSCAN = {"epsilon": 0.5, "min_points": 3}
GROUPS = [0.0, 0.1, 0.2, 0.3, 0.4, 9.0, 9.1, 9.2, 9.3, 9.4]


def run(model, values, options):
    table = pa.table({"SLOT": pa.array(values, pa.float64())})
    return model().execute(Inputs(table, {"SLOT": ["SLOT"]}), options).columns


def test_kmeans_labels_later_rows_by_their_nearest_centre():
    later = [0.2, 9.0, 5.0]
    columns = run(RollingKMeans, GROUPS + later, ROLLING | KMEANS)
    low = int(columns["cluster_label"][0])
    centres = [0.2, 9.2]
    assert columns["cluster_label"].tolist() == [low, 1 - low, 1 - low]
    for place, centre in ((low, centres[0]), (1 - low, centres[1])):
        assert columns["cluster_dists"][:, place] == pytest.approx(
            [abs(row - centre) for row in later], abs=1e-6
        )


def test_kmeans_whole_sample_and_too_few_different_rows():
    columns = run(KMeansFullSample, GROUPS, WHOLE | KMEANS)
    labels = columns["cluster_label"].astype(int)
    assert len(set(labels[:5])) == len(set(labels[5:])) == 1 and labels[0] != labels[5]
    assert columns["cluster_dists"].argmin(axis=1).tolist() == labels.tolist()
    with pytest.raises(ExecutionFailed, match="kmeans_full_sample: the rows form only 1 of the 2 clusters"):
        run(KMeansFullSample, [3.0] * 10, WHOLE | KMEANS)


def test_dbscan_gives_later_rows_the_cluster_they_are_close_to():
    # The training rows have noise at 50. A later row next to it is noise too.
    training = [*GROUPS[:4], *GROUPS[5:], 50.0]
    columns = run(RollingDbscan, [*training, 0.8, 0.9, 8.6, 50.0], ROLLING | DBSCAN)
    assert columns["cluster_label"].tolist() == [0, -1, 1, -1]
    assert columns["is_anomaly"].tolist() == [0, 1, 0, 1]
    assert columns["cluster_count"].tolist() == [2] * 4


def test_dbscan_without_any_cluster():
    columns = run(RollingDbscan, np.arange(12) * 10.0, ROLLING | DBSCAN)
    assert columns["cluster_label"].tolist() == [-1, -1]
    assert columns["is_anomaly"].tolist() == [1, 1]
    assert columns["cluster_count"].tolist() == [0, 0]


def test_dbscan_whole_sample_keeps_the_labels_of_the_fit():
    # 1.25 is on the edge of the first cluster. 2.2 is close to that row and to no other: noise.
    values = [0.0, 0.1, 0.2, 0.3, 1.25, 2.2, 9.0, 9.1, 9.2, 9.3]
    options = {"epsilon": 1.0, "min_points": 4}
    columns = run(DbscanFullSample, values, WHOLE | options)
    assert columns["cluster_label"].tolist() == [0] * 5 + [-1] + [1] * 4
    assert columns["is_anomaly"].tolist() == [0] * 5 + [1] + [0] * 4
    assert columns["cluster_count"].tolist() == [2] * 10
    # As a later row, the same value belongs to the cluster of the row it is close to.
    assert run(RollingDbscan, [*values, 2.2], ROLLING | options)["cluster_label"].tolist() == [0]
