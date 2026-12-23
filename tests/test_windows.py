"""Which sample each output row gets. What a library computes from it is not tested here."""

import numpy as np
import pytest

from epochscript_extension.windows import windows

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
