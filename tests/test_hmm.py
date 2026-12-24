"""The code around hmmlearn: the causal filter, the scaling, saved fits and refusals."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from hmmlearn.hmm import GaussianHMM

from epochscript_extension.errors import ExecutionFailed
from epochscript_extension.model import Inputs, Rows
from epochscript_extension.models import hmm

OPTIONS = {"num_states": 2, "tolerance": 1e-8, "random_state": 7}
ROLLING = OPTIONS | {
    "window_size": 120, "window_type": "Rolling", "refit_every": 20, "predict_step": 1,
    "min_training_samples": 100,
}  # fmt: skip


def two_regimes(rows=200, seed=1):
    """Daily returns and their size, with a calm and a wild regime of 30 rows each."""
    random = np.random.default_rng(seed)
    wild = (np.arange(rows) // 30) % 2 == 1
    returns = np.where(wild, 0.03, 0.006) * random.standard_normal(rows)
    size = np.where(wild, 0.03, 0.006) * np.exp(0.2 * random.standard_normal(rows))
    return np.column_stack([returns, size])


ROWS = two_regimes()
TRAINING, LATER = ROWS[:150], ROWS[150:]


def inputs(rows, **extra):
    names = [f"SLOT_{place}" for place in range(rows.shape[1])]
    return Inputs(pa.table(dict(zip(names, rows.T))), {"SLOT": names}, **extra)


def fitted(rows=TRAINING, **options):
    return hmm.HmmFit().execute(inputs(rows), OPTIONS | options).state


def use(model, rows, saved, held_out=True, **options):
    return model().execute(inputs(rows, saved=saved, held_out=held_out), OPTIONS | options)


def whole(saved):
    """hmmlearn's own model with the fitted parameters."""
    model = GaussianHMM(len(saved["first"]), covariance_type="full")
    model.startprob_, model.transmat_ = np.array(saved["first"]), np.array(saved["transitions"])
    model.means_, model.covars_ = np.array(saved["means"]), np.array(saved["covariances"])
    return model


def test_the_filter_is_the_library_seeing_only_the_rows_so_far():
    saved = fitted()
    probabilities = use(hmm.HmmInfer, LATER, saved).columns["state_probs"]
    units = (ROWS - np.array(saved["location"])) @ np.array(saved["directions"])
    for row in (0, 1, 25, 49):
        so_far = whole(saved).predict_proba(units[: 151 + row])[-1]
        assert probabilities[row] == pytest.approx(so_far, abs=1e-9)


def test_the_scores_add_up_to_the_likelihood_of_the_rows():
    saved = fitted()
    scores = use(hmm.HmmPredictiveScore, LATER, saved).columns["log_predictive_density"]
    directions = np.array(saved["directions"])
    units = (ROWS - np.array(saved["location"])) @ directions
    gained = whole(saved).score(units) - whole(saved).score(units[:150])
    to_features = len(LATER) * np.log(abs(np.linalg.det(directions)))
    assert scores.sum() == pytest.approx(gained + to_features, abs=1e-7)


def test_units_do_not_change_the_states():
    factors = np.array([1e4, 1e-3])
    plain, scaled = fitted(), fitted(TRAINING * factors)
    first, second = (
        use(hmm.HmmInfer, LATER * factor, saved).columns["state_probs"]
        for factor, saved in ((1, plain), (factors, scaled))
    )
    assert first == pytest.approx(second, abs=1e-6)
    scores, others = (
        use(hmm.HmmPredictiveScore, LATER * factor, saved).columns["log_predictive_density"]
        for factor, saved in ((1, plain), (factors, scaled))
    )
    assert scores == pytest.approx(others + np.log(factors).sum(), abs=1e-6)


def test_a_feature_that_adds_nothing_is_allowed():
    constant, twice = np.full((150, 1), 0.1), 2 * TRAINING[:, :1]
    saved = fitted(np.hstack([TRAINING, constant, twice]))
    assert np.array(saved["directions"]).shape == (4, 2)
    more = np.hstack([LATER, np.full((50, 1), 0.1), 2 * LATER[:, :1]])
    states = use(hmm.HmmInfer, more, saved).columns["state"]
    plain = use(hmm.HmmInfer, LATER, fitted()).columns["state"]
    assert (states == plain).all() or (states == 1 - plain).all()


def test_a_forecast_moves_the_filtered_state_through_the_transitions():
    saved = fitted()
    now = use(hmm.HmmInfer, LATER, saved).columns["state_probs"]
    transitions = np.array(saved["transitions"])
    for horizon, expected in ((1, now @ transitions), (2, now @ transitions @ transitions)):
        found = use(hmm.HmmForecast, LATER, saved, horizon=horizon).columns["state_probs"]
        assert found == pytest.approx(expected, abs=1e-12)
    far = use(hmm.HmmForecast, LATER, saved, horizon=2**31 - 1).columns["state_probs"]
    assert far == pytest.approx(np.tile(far[0], (50, 1)), abs=1e-6)
    assert far.sum(axis=1) == pytest.approx(1)


def test_rolling_is_a_fit_and_its_inference_for_each_window():
    result = hmm.RollingHmm().execute(inputs(ROWS), ROLLING)
    assert result.rows is Rows.LAST and len(result.columns["state"]) == 80
    expected = use(hmm.HmmInfer, ROWS[140:160], fitted(ROWS[20:140])).columns
    for name, values in expected.items():
        assert result.columns[name][20:40] == pytest.approx(values, abs=1e-12)


def test_smoothing_looks_ahead_inside_its_block_only():
    names = ("smoothed_state", "smoothed_state_probs")
    smooth = hmm.RollingHmmSmooth().execute(inputs(ROWS), ROLLING).columns
    causal = hmm.RollingHmm().execute(inputs(ROWS), ROLLING).columns
    ends = np.arange(19, 80, 20)
    assert smooth[names[1]][ends] == pytest.approx(causal["state_probs"][ends], abs=1e-9)
    assert not np.allclose(smooth[names[1]], causal["state_probs"])
    changed = ROWS.copy()
    changed[140:] = two_regimes(seed=2)[140:]
    again = hmm.RollingHmmSmooth().execute(inputs(changed), ROLLING).columns
    for name in names:
        assert (again[name][:20] == smooth[name][:20]).all()


def test_the_whole_sample_is_described_with_one_model():
    result = hmm.HmmFullSample().execute(inputs(ROWS), OPTIONS | {"min_training_samples": 100})
    states = result.columns["state"].astype(int)
    transitions = np.array(fitted(ROWS)["transitions"])  # the same seed and rows: the same model
    assert result.columns["transition_probs"] == pytest.approx(transitions[states], abs=1e-12)
    assert result.columns["state_probs"].sum(axis=1) == pytest.approx(1)
    wild = (np.arange(200) // 30) % 2
    agreement = (states == wild).mean()
    assert max(agreement, 1 - agreement) > 0.9


def test_a_seed_repeats_and_no_seed_still_works():
    assert fitted() == fitted()
    result = hmm.RollingHmm().execute(inputs(ROWS), ROLLING | {"random_state": -1})
    assert np.isfinite(result.columns["state"]).all()


def test_scores_on_training_rows_carry_a_warning():
    saved = fitted()
    inside = use(hmm.HmmPredictiveScore, TRAINING, saved, held_out=False)
    assert [text.split(":")[0] for text in inside.warnings] == ["MODEL_SCORE_NOT_HELD_OUT"]
    assert not use(hmm.HmmPredictiveScore, LATER, saved).warnings


def test_a_fit_skips_unusable_rows_and_needs_enough_of_the_others():
    holes = np.insert(TRAINING, [3, 90], [[np.nan, 1], [1, np.inf]], axis=0)
    assert fitted(holes) == fitted()
    with pytest.raises(ExecutionFailed, match="hmm_fit: 9 usable rows where a fit needs 10"):
        fitted(TRAINING[:9])
    with pytest.raises(ExecutionFailed, match="hmm_fit: the features never change"):
        fitted(np.ones((50, 2)))


def test_a_saved_model_needs_the_features_it_was_fitted_on():
    with pytest.raises(ExecutionFailed, match="fitted on 2 features, got 1"):
        use(hmm.HmmInfer, LATER[:, :1], fitted())
    with pytest.raises(ExecutionFailed, match="every value must be a finite number"):
        use(hmm.HmmInfer, np.full((3, 2), np.nan), fitted())


def test_a_state_seen_only_on_the_last_training_row_can_be_left():
    """An outlier there is a state of its own from every starting point, and no row shows where it goes."""
    rows = np.vstack([TRAINING, [-0.5, 0.4]])
    saved = fitted(rows, num_states=3)
    state = int(np.argmax(saved["last"]))
    np.testing.assert_allclose(saved["transitions"][state], [1 / 3] * 3)
    probabilities = use(hmm.HmmInfer, LATER, saved, num_states=3).columns["state_probs"]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert probabilities[0].argmax() != state


def test_a_fit_that_never_settles_is_not_used(monkeypatch):
    monkeypatch.setattr(hmm, "ITERATIONS", 2)
    with pytest.raises(ExecutionFailed, match="4 starting points.*still improving after 2 steps"):
        fitted()
