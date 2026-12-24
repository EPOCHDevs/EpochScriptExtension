"""Gaussian hidden Markov models by hmmlearn: moving windows, one whole sample, and saved fits.

hmmlearn fits the model and decodes a complete sequence. The probability of a state given the rows
up to now is not in the library, so the usual forward recursion for it is here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from hmmlearn.hmm import GaussianHMM
from hmmlearn.stats import log_multivariate_normal_density
from scipy.special import logsumexp

from ..errors import ExecutionFailed
from ..fits import Columns, rolling, whole_sample
from ..model import Fit, Inputs, Model, Options, Outputs, Rows
from ..windows import check_training_window

RESTARTS = 3
ITERATIONS = 10_000  # far more than a fit takes; the author's tolerance ends it
ROWS_PER_STATE = 5
FLOOR = 0.01  # added to each state's sum of squares, so that a state with few rows keeps a width
UNSEEN = 1e-6  # added to each count of moves between states, so that a state seen only on the last row has a way out
SAME = 1e-10  # a direction with less of the variance than this repeats the other features

Saved = Mapping[str, Any]

# It reports every fit whose last step gained nothing, which is how a fit ends here.
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


class RollingHmm(Model):
    id = "hmm"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def describe(saved: Saved, rows: np.ndarray) -> Columns:
            probabilities, _ = _filter(saved, rows)
            return {"state": probabilities.argmax(axis=1), "state_probs": probabilities}

        return _rolling(self.id, inputs, options, ("state", "state_probs"), describe)


class RollingHmmSmooth(Model):
    id = "hmm_smooth"

    def check(self, options: Options) -> None:
        check_training_window(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def describe(saved: Saved, rows: np.ndarray) -> Columns:
            states, probabilities = _decode(saved, rows, first=_next(saved, saved["last"]))
            return {"smoothed_state": states, "smoothed_state_probs": probabilities}

        return _rolling(
            self.id, inputs, options, ("smoothed_state", "smoothed_state_probs"), describe
        )


class HmmFullSample(Model):
    id = "hmm_full_sample"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def describe(where: str, rows: np.ndarray) -> Columns:
            saved, _ = _fit(where, rows, options, options["random_state"])
            states, probabilities = _decode(saved, rows, first=np.array(saved["first"]))
            return {
                "state": states,
                "state_probs": probabilities,
                "transition_probs": np.array(saved["transitions"])[states],
            }

        count = options["num_states"]
        shapes = {"state": (), "state_probs": (count,), "transition_probs": (count,)}
        return whole_sample(self.id, inputs, options, shapes, ROWS_PER_STATE * count, describe)


class HmmFit(Model):
    id = "hmm_fit"

    def execute(self, inputs: Inputs, options: Options) -> Fit:
        rows = inputs.features("SLOT")
        rows = rows[np.isfinite(rows).all(axis=1)]
        fewest = ROWS_PER_STATE * options["num_states"]
        if len(rows) < fewest:
            raise ExecutionFailed(f"{self.id}: {len(rows)} usable rows where a fit needs {fewest}")
        saved, restarts = _fit(self.id, rows, options, options["random_state"])
        return Fit(saved, method="expectation maximization", restarts=restarts)


class HmmInfer(Model):
    id = "hmm_infer"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        probabilities, _ = _continue(self.id, inputs)
        return Outputs(
            Rows.INPUT, {"state": probabilities.argmax(axis=1), "state_probs": probabilities}
        )


class HmmForecast(Model):
    id = "hmm_forecast"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        probabilities, _ = _continue(self.id, inputs)
        steps = np.linalg.matrix_power(np.array(inputs.saved["transitions"]), options["horizon"])
        return Outputs(Rows.INPUT, {"state_probs": _shares(probabilities @ steps)})


class HmmPredictiveScore(Model):
    id = "hmm_predictive_score"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        _, densities = _continue(self.id, inputs)
        warnings = []
        if not inputs.held_out:
            warnings.append(
                "MODEL_SCORE_NOT_HELD_OUT: the first row is not after the last row that the model "
                "was fitted on. The scores are computed as asked, but they are not held-out or "
                "time-causal evidence"
            )
        return Outputs(Rows.INPUT, {"log_predictive_density": densities}, warnings=warnings)


def _rolling(
    transform: str,
    inputs: Inputs,
    options: Options,
    names: tuple[str, str],
    describe: Callable[[Saved, np.ndarray], Columns],
) -> Outputs:
    count, seed = options["num_states"], options["random_state"]
    if seed < 0:
        seed = int(np.random.default_rng().integers(2**31))  # another one for each run

    def train(where: str, rows: np.ndarray) -> Callable[[np.ndarray], Columns]:
        saved, _ = _fit(where, rows, options, seed)
        return lambda later: describe(saved, later)

    shapes = {names[0]: (), names[1]: (count,)}
    return rolling(transform, inputs, options, shapes, ROWS_PER_STATE * count, train)


def _fit(where: str, rows: np.ndarray, options: Options, seed: int) -> tuple[dict[str, Any], int]:
    """The fitted model as plain numbers, and how many other starting points it took."""
    location, directions = _directions(where, rows)
    units = (rows - location) @ directions
    reason = None
    for restart in range(RESTARTS + 1):
        model = GaussianHMM(
            options["num_states"],
            covariance_type="full",
            covars_prior=FLOOR * np.eye(units.shape[1]),
            transmat_prior=1 + UNSEEN,
            tol=options["tolerance"],
            n_iter=ITERATIONS,
            random_state=seed + restart,
        )
        try:
            with np.errstate(all="ignore"):  # a state that loses all its rows ends as the error below
                last = model.fit(units).predict_proba(units)[-1]
        except ValueError as error:
            reason = error
            continue
        if model.monitor_.iter == ITERATIONS:
            reason = f"it was still improving after {ITERATIONS} steps"
            continue
        return {
            "location": location.tolist(),
            "directions": directions.tolist(),
            "means": model.means_.tolist(),
            "covariances": model.covars_.tolist(),
            "transitions": model.transmat_.tolist(),
            "first": model.startprob_.tolist(),
            "last": last.tolist(),  # the state probabilities at the last training row
        }, restart
    raise ExecutionFailed(
        f"{where}: found no model with {options['num_states']} states for these rows from "
        f"{RESTARTS + 1} starting points. The last one failed with: {reason}"
    )


def _directions(where: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the rows, and the uncorrelated directions with variance one that they vary in.

    The states of a Gaussian model do not depend on the units or the mix of its features, but
    hmmlearn's start and prior are absolute sizes, which only suit numbers near one. A constant
    feature, or one that repeats the others, has no direction of its own.
    """
    location, scale = rows.mean(axis=0), rows.std(axis=0)
    scale[np.ptp(rows, axis=0) == 0] = np.inf
    centred = (rows - location) / scale
    variances, vectors = np.linalg.eigh(centred.T @ centred / len(rows))
    kept = variances > SAME
    if not kept.any():
        raise ExecutionFailed(f"{where}: the features never change, so there are no states to find")
    return location, vectors[:, kept] / np.sqrt(variances[kept]) / scale[:, None]


def _decode(saved: Saved, rows: np.ndarray, first: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The most likely path of states, and the state probabilities given every one of the rows."""
    model = GaussianHMM(len(first), covariance_type="full")
    model.startprob_ = first
    model.transmat_ = np.array(saved["transitions"])
    model.means_ = np.array(saved["means"])
    model.covars_ = np.array(saved["covariances"])
    units = _units(saved, rows)
    return model.predict(units), model.predict_proba(units)


def _filter(saved: Saved, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row after the training rows: the state probabilities given the rows up to it, and
    the log density of the row given the rows before it."""
    likelihoods = log_multivariate_normal_density(
        _units(saved, rows), np.array(saved["means"]), np.array(saved["covariances"]), "full"
    )
    probabilities, densities = np.empty_like(likelihoods), np.empty(len(rows))
    current = np.array(saved["last"])
    for row, likelihood in enumerate(likelihoods):
        with np.errstate(divide="ignore"):  # a state that cannot be reached
            joint = np.log(_next(saved, current)) + likelihood
        densities[row] = logsumexp(joint)
        current = probabilities[row] = _shares(np.exp(joint - densities[row]))
    # From the density of the directions to the density of the features.
    sizes = np.linalg.svd(np.array(saved["directions"]), compute_uv=False)
    return probabilities, densities + np.log(sizes).sum()


def _next(saved: Saved, probabilities: np.ndarray) -> np.ndarray:
    return _shares(np.asarray(probabilities) @ np.array(saved["transitions"]))


def _shares(values: np.ndarray) -> np.ndarray:
    return values / values.sum(axis=-1, keepdims=True)


def _units(saved: Saved, rows: np.ndarray) -> np.ndarray:
    return (rows - np.array(saved["location"])) @ np.array(saved["directions"])


def _continue(transform: str, inputs: Inputs) -> tuple[np.ndarray, np.ndarray]:
    rows, expected = inputs.features("SLOT"), len(inputs.saved["location"])
    if not np.isfinite(rows).all():
        raise ExecutionFailed(f"{transform}: every value must be a finite number")
    if rows.shape[1] != expected:
        raise ExecutionFailed(
            f"{transform}: the model was fitted on {expected} features, got {rows.shape[1]}"
        )
    return _filter(inputs.saved, rows)
