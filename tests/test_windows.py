"""Which sample each output row gets. What a library computes from it is not tested here."""

import numpy as np
import pytest

from epochscript_extension.errors import OptionsRefused
from epochscript_extension.windows import check_walk_forward, walk_forward, windows

NAN = np.nan


def cut(values, window, min_periods=0, window_type="Rolling"):
    options = {"window": window, "min_periods": min_periods, "window_type": window_type}
    return [(row, sample.tolist()) for row, sample in windows(np.array(values, float), options)]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"window": 3}, [(2, [1, 2, 3]), (3, [2, 3, 4])]),
        ({"window": 3, "min_periods": 2}, [(1, [1, 2]), (2, [1, 2, 3]), (3, [2, 3, 4])]),
        ({"window": 3, "window_type": "Expanding"}, [(2, [1, 2, 3]), (3, [1, 2, 3, 4])]),
        ({"window": 3, "window_type": "Full"}, [(0, [1, 2, 3, 4])]),
        ({"window": 5}, []),
        ({"window": 5, "window_type": "Full"}, []),
    ],
)
def test_each_row_gets_its_window(arguments, expected):
    assert cut([1, 2, 3, 4], **arguments) == expected


def test_missing_rows_get_no_sample_and_do_not_count():
    assert cut([1, NAN, 2, 3, NAN, 4], window=3) == [(3, [1, 2, 3]), (5, [2, 3, 4])]
    assert cut([NAN, NAN], window=1) == []


FORWARD = {"window_size": 4, "step_size": 3, "window_type": "Rolling", "forecast_horizon": 1,
           "min_training_samples": 4}  # fmt: skip


@pytest.mark.parametrize(
    ("rows", "options", "expected"),
    [
        (11, {}, [([0, 1, 2, 3], [4, 5, 6]), ([3, 4, 5, 6], [7, 8, 9]), ([6, 7, 8, 9], [10])]),
        (8, {"window_type": "Expanding"}, [([0, 1, 2, 3], [4, 5, 6]), ([0, 1, 2, 3, 4, 5, 6], [7])]),
        (5, {"step_size": 1}, [([0, 1, 2, 3], [4])]),
        (4, {}, []),
    ],
)
def test_each_fit_trains_on_the_rows_before_the_ones_it_covers(rows, options, expected):
    every = np.arange(rows)
    cut = walk_forward(rows, FORWARD | options)
    # Output rows start after the first training window.
    assert [(every[train].tolist(), every[4:][out].tolist()) for train, out in cut] == expected


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"window_type": "Full"}, "window_type must be Rolling or Expanding, got 'Full'"),
        ({"forecast_horizon": 4}, "step_size (3) must be at least forecast_horizon (4)"),
        ({"min_training_samples": 5}, "window_size (4) must be at least min_training_samples (5)"),
    ],
)
def test_walk_forward_options_that_contradict_each_other_are_refused(options, message):
    check_walk_forward("model", FORWARD)
    with pytest.raises(OptionsRefused) as refusal:
        check_walk_forward("model", FORWARD | options)
    assert str(refusal.value) == f"model: {message}"
