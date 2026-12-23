"""Which rows a model on several columns is fitted on, and which rows it describes."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from epochscript_extension.errors import BadRequest, ExecutionFailed
from epochscript_extension.fits import rolling, whole_sample
from epochscript_extension.model import Inputs, Rows

NAN, INF = np.nan, np.inf
SHAPES = {"first": (), "both": (2,)}
OPTIONS = {"window_size": 3, "window_type": "Rolling", "refit_every": 2, "predict_step": 1}


def table(first, second=None, times=None):
    second = first if second is None else second
    columns = {"SLOT_0": pa.array(first, pa.float64()), "SLOT_1": pa.array(second, pa.float64())}
    return Inputs(pa.table(columns), {"SLOT": ["SLOT_0", "SLOT_1"]}, times=times)


def days(*numbers):
    return np.datetime64("2024-01-01", "ns") + np.array(numbers) * np.timedelta64(1, "D")


def run(inputs, fewest=1, **options):
    """The first row of the training sample, for each row the fit describes."""
    samples = []

    def train(where, rows):
        samples.append(rows[:, 0].tolist())
        return lambda later: {"first": np.full(len(later), rows[0, 0]), "both": later * [1, 10]}

    return rolling("model", inputs, OPTIONS | options, SHAPES, fewest, train), samples


def test_each_fit_describes_the_rows_after_its_window():
    result, samples = run(table(range(8)))
    assert result.rows is Rows.LAST and not result.warnings
    assert samples == [[0, 1, 2], [2, 3, 4], [4, 5, 6]]
    assert result.columns["first"].tolist() == [0, 0, 2, 2, 4]
    assert result.columns["both"].tolist() == [[row, 10 * row] for row in range(3, 8)]
    assert run(table(range(6)), window_type="Expanding")[1] == [[0, 1, 2], [0, 1, 2, 3, 4]]


def test_a_length_of_time_counts_from_the_first_described_row():
    # Described rows are on days 3, 4, 9, 10, 16. Weeks from day 3 begin on days 3, 10 and 17.
    inputs = table(range(8), times=days(0, 1, 2, 3, 4, 9, 10, 16))
    week = np.timedelta64(7, "D")
    assert run(inputs, refit_every=week)[1] == [[0, 1, 2], [3, 4, 5]]
    shown = run(inputs, predict_step=week)[0].columns
    assert np.isfinite(shown["first"]).tolist() == [True, False, False, True, False]
    assert np.isfinite(shown["both"]).all(axis=1).tolist() == [True, False, False, True, False]
    assert np.isfinite(run(inputs, predict_step=2)[0].columns["first"]).tolist() == [True, False] * 2 + [True]


def test_a_length_of_time_needs_times_in_order():
    week = np.timedelta64(7, "D")
    with pytest.raises(BadRequest, match="needs the time of each row"):
        run(table(range(5)), refit_every=week)
    with pytest.raises(ExecutionFailed, match="rows in time order"):
        run(table(range(5), times=days(0, 1, 2, 2, 3)), refit_every=week)


def test_unusable_rows_are_neither_fitted_nor_described():
    inputs = table([0, NAN, 2, 3, 4, 5], [0, 1, 2, INF, 4, 5])
    result, samples = run(inputs, fewest=2)
    assert samples == [[0, 2], [2, 4]]
    assert np.isnan(result.columns["first"]).tolist() == [True, False, False]
    assert np.isnan(result.columns["both"]).all(axis=1).tolist() == [True, False, False]
    with pytest.raises(ExecutionFailed, match="model: window 1 of 2: 2 usable rows where a fit needs 3"):
        run(inputs, fewest=3)


@pytest.mark.parametrize(("rows", "warned"), [(2, True), (3, False)])
def test_no_row_to_describe(rows, warned):
    result, samples = run(table(range(rows)))
    assert samples == []
    assert [values.shape for values in result.columns.values()] == [(0,), (0, 2)]
    assert [w.startswith("too little history: 2 rows") for w in result.warnings] == [True] * warned


def test_a_whole_sample_fit_describes_its_own_rows():
    def describe(where, rows):
        return {"first": np.arange(len(rows)), "both": rows}

    inputs = table([0, NAN, 2, 3], [0, 1, 2, 3])
    result = whole_sample("model", inputs, {"min_training_samples": 3}, SHAPES, 2, describe)
    assert result.rows is Rows.INPUT and not result.warnings
    assert result.columns["first"][[0, 2, 3]].tolist() == [0, 1, 2]
    assert np.isnan(result.columns["first"][1]) and np.isnan(result.columns["both"][1]).all()

    for floors in ((4, 2), (2, 4)):  # the author's floor, and the model's own
        options = {"min_training_samples": floors[0]}
        result = whole_sample("model", inputs, options, SHAPES, floors[1], describe)
        assert [values.shape for values in result.columns.values()] == [(0,), (0, 2)]
        assert result.warnings[0].startswith("too little history: 3 usable rows")
