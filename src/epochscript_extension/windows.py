"""Cut a series into the samples a windowed model is fitted on."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np

from .errors import BadRequest, ExecutionFailed, OptionsRefused
from .model import Inputs, Options, Rows


def windows(values: np.ndarray, options: Options) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (output row, sample) for each row whose window has enough present values.

    Reads the shared options `window`, `min_periods` and `window_type`. A window counts present
    values only, so a missing row gets no sample. Full yields one sample, for output row 0.
    """
    present = np.flatnonzero(~np.isnan(values))
    series = values[present]
    width = options["window"]
    floor = options["min_periods"] or width

    if options["window_type"] == "Full":
        if len(series) >= floor:
            yield 0, series
        return
    for last in range(floor - 1, len(series)):
        first = max(0, last + 1 - width) if options["window_type"] == "Rolling" else 0
        yield int(present[last]), series[first : last + 1]


def complete_windows(rows: np.ndarray, options: Options) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (output row, sample) for each window with enough rows that have every value.

    Reads the same options as `windows`. This window counts all rows, so a missing value makes the
    sample smaller, and the row it is on still gets a sample.
    """
    complete = np.isfinite(rows).all(axis=1)
    width = options["window"]
    floor = options.get("min_periods") or width

    if options["window_type"] == "Full":
        if complete.sum() >= floor:
            yield 0, rows[complete]
        return
    before = np.concatenate([[0], np.cumsum(complete)])  # complete rows before each row
    for last in range(len(rows)):
        first = max(0, last + 1 - width) if options["window_type"] == "Rolling" else 0
        if before[last + 1] - before[first] >= floor:
            yield last, rows[first : last + 1][complete[first : last + 1]]


def empty(
    length: int, options: Options, shapes: Mapping[str, tuple[int, ...]]
) -> tuple[Rows, dict[str, np.ndarray]]:
    """Whose rows the outputs of either have, and the outputs themselves with every value missing."""
    rows = Rows.SCALAR if options["window_type"] == "Full" else Rows.INPUT
    length = 1 if rows is Rows.SCALAR else length
    return rows, {name: np.full((length, *shape), np.nan) for name, shape in shapes.items()}


def check_window(transform: str, options: Options) -> None:
    """The shared rules of the transforms that compute something from each window."""
    if options["window_type"] not in ("Rolling", "Expanding", "Full"):
        raise OptionsRefused(
            f"{transform}: window_type must be Rolling, Expanding or Full, got '{options['window_type']}'"
        )
    floor = options.get("min_periods", 0)
    if floor and options["window_type"] != "Rolling":
        raise OptionsRefused(f"{transform}: min_periods is supported only with window_type=Rolling")
    if floor > options["window"]:
        raise OptionsRefused(
            f"{transform}: min_periods ({floor}) must not be larger than window ({options['window']})"
        )


def check_walk_forward(transform: str, options: Options) -> None:
    """The shared rules of the transforms that fit on one block of rows and forecast the next."""
    check_training_window(transform, options)
    if options["step_size"] < options["forecast_horizon"]:
        raise OptionsRefused(
            f"{transform}: step_size ({options['step_size']}) must be at least forecast_horizon "
            f"({options['forecast_horizon']})"
        )


def check_training_window(transform: str, options: Options) -> None:
    """The shared rules of the transforms that fit again and again as a window moves."""
    if options["window_type"] not in ("Rolling", "Expanding"):
        raise OptionsRefused(
            f"{transform}: window_type must be Rolling or Expanding, got '{options['window_type']}'"
        )
    if options["window_size"] < options["min_training_samples"]:
        raise OptionsRefused(
            f"{transform}: window_size ({options['window_size']}) must be at least "
            f"min_training_samples ({options['min_training_samples']})"
        )


def too_little_history(rows: int, window: int) -> str:
    """The warning of a walk-forward model that has no complete training window."""
    return (
        f"too little history: {rows} rows where this model needs a window of {window}. "
        "It produces no output here"
    )


def walk_forward(rows: int, options: Options) -> list[tuple[slice, slice]]:
    """(training rows, output rows) of each fit.

    The first `window_size` rows only train, so output row 0 is input row `window_size`. Each fit
    covers the next `step_size` rows. Reads `window_size`, `step_size` and `window_type`.
    """
    return _fits(np.arange(rows), options["step_size"], options)


def refits(transform: str, inputs: Inputs, options: Options) -> list[tuple[slice, slice]]:
    """Like walk_forward, with a fit every `refit_every`: a number of rows, or a length of time."""
    every = options["refit_every"]
    return _fits(_positions(transform, inputs, every), every, options)


def shown(transform: str, inputs: Inputs, options: Options) -> np.ndarray:
    """Which output rows `predict_step` keeps: the first one, then the first of each new period."""
    every = options["predict_step"]
    after = _positions(transform, inputs, every)[options["window_size"] :]
    return np.isin(np.arange(len(after)), _starts(after, every))


def _positions(transform: str, inputs: Inputs, every: int | np.timedelta64) -> np.ndarray:
    """What `every` counts in: rows, or the time of each row."""
    if isinstance(every, int):
        return np.arange(inputs.num_rows)
    if inputs.times is None:
        raise BadRequest(f"{transform}: a length of time needs the time of each row")
    if (np.diff(inputs.times) <= np.timedelta64(0)).any():
        raise ExecutionFailed(f"{transform}: a length of time needs rows in time order, one for each time")
    return inputs.times


def _starts(after: np.ndarray, every: int | np.timedelta64) -> np.ndarray:
    """The first row of each period. Periods are counted from the first row, so a gap moves nothing."""
    if not len(after):
        return np.empty(0, int)
    return np.flatnonzero(np.diff((after - after[0]) // every, prepend=-1))


def _fits(
    positions: np.ndarray, every: int | np.timedelta64, options: Options
) -> list[tuple[slice, slice]]:
    width = options["window_size"]
    starts = _starts(positions[width:], every).tolist()
    stops = [*starts[1:], len(positions) - width]
    return [
        (slice(start if options["window_type"] == "Rolling" else 0, width + start), slice(start, stop))
        for start, stop in zip(starts, stops)
    ]
