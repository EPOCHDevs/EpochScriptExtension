"""The code around scikit-learn: what a later row is scaled by, and features that never change."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import ExecutionFailed
from epochscript_extension.model import Inputs
from epochscript_extension.models.pca import PcaFullSample, RollingPca
from epochscript_extension.models.scalers import (
    MinMaxFullSample,
    RobustFullSample,
    RollingMinMax,
    RollingRobust,
    RollingZScore,
    ZScoreFullSample,
)

ROLLING = {
    "window_size": 10, "window_type": "Rolling", "refit_every": 5, "predict_step": 1,
    "min_training_samples": 10,
}  # fmt: skip
WHOLE = {"min_training_samples": 10}
RAMP = np.arange(10.0)
WHOLE_SAMPLE = {
    RollingZScore: ZScoreFullSample,
    RollingMinMax: MinMaxFullSample,
    RollingRobust: RobustFullSample,
}


def run(model, features, options):
    names = [f"f{place}" for place in range(len(features))]
    table = pa.table({name: pa.array(values, pa.float64()) for name, values in zip(names, features)})
    return model().execute(Inputs(table, {"SLOT": names}), options).columns


@pytest.mark.parametrize("model", [RollingZScore, RollingMinMax, RollingRobust])
def test_later_rows_are_scaled_by_the_window_before_them(model):
    # The largest value of the window is 9. Going past it does not change what 9 becomes.
    features = [[*RAMP, 9.0, 18.0], [*RAMP * 100, 900.0, 1800.0]]
    result = run(model, features, ROLLING)["result"]
    window = run(WHOLE_SAMPLE[model], [RAMP, RAMP * 100], WHOLE)["result"]
    assert result.shape == (2, 2)
    assert result[0] == pytest.approx(window[-1])
    assert (result[1] > result[0]).all()
    assert result[:, 0] == pytest.approx(result[:, 1])  # each feature has its own scale


@pytest.mark.parametrize("model", [RollingZScore, RollingMinMax, RollingRobust])
def test_a_feature_that_never_changed_keeps_its_distance(model):
    assert run(model, [[5.0] * 10 + [5.0, 7.0]], ROLLING)["result"].tolist() == [[0.0], [2.0]]


@pytest.mark.parametrize("model", [ZScoreFullSample, MinMaxFullSample, RobustFullSample])
def test_a_row_with_a_missing_feature_is_not_scaled(model):
    result = run(model, [[*RAMP, 50.0], [*RAMP, np.nan]], WHOLE)["result"]
    assert np.isnan(result[-1]).all()
    assert result[:-1] == pytest.approx(run(model, [RAMP, RAMP], WHOLE)["result"])


def test_pca_scores_and_the_variance_they_explain():
    # Everything moves together, so one axis explains it all and points the way the features grow.
    columns = run(PcaFullSample, [RAMP, RAMP * 2], WHOLE | {"n_components": 1})
    assert columns["components"][:, 0] == pytest.approx((RAMP - 4.5) * 5**0.5)
    assert columns["explained_variance_ratio"] == pytest.approx([1.0] * 10)

    later = run(RollingPca, [[*RAMP, 4.5], [*RAMP * 2, 9.0]], ROLLING | {"n_components": 2})
    assert later["components"] == pytest.approx(np.zeros((1, 2)), abs=1e-12)
    assert later["explained_variance_ratio"] == pytest.approx([1.0])


def test_pca_of_rows_that_never_change_explains_nothing():
    columns = run(PcaFullSample, [[1.0] * 10, [2.0] * 10], WHOLE | {"n_components": 2})
    assert columns["components"].tolist() == [[0.0, 0.0]] * 10
    assert columns["explained_variance_ratio"].tolist() == [0.0] * 10


@pytest.mark.parametrize(("model", "options"), [(RollingPca, ROLLING), (PcaFullSample, WHOLE)])
def test_pca_needs_a_feature_for_each_component(model, options):
    with pytest.raises(ExecutionFailed, match=r"\(3\) cannot exceed the number of features \(2\)"):
        run(model, [RAMP, RAMP], options | {"n_components": 3})
