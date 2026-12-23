"""Cut a series into the samples a windowed model is fitted on."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .errors import OptionsRefused
from .model import Options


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


def check_walk_forward(transform: str, options: Options) -> None:
    """The shared rules of the transforms that fit on one block of rows and forecast the next."""
    if options["window_type"] not in ("Rolling", "Expanding"):
        raise OptionsRefused(
            f"{transform}: window_type must be Rolling or Expanding, got '{options['window_type']}'"
        )
    if options["step_size"] < options["forecast_horizon"]:
        raise OptionsRefused(
            f"{transform}: step_size ({options['step_size']}) must be at least forecast_horizon "
            f"({options['forecast_horizon']})"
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
    width, step = options["window_size"], options["step_size"]
    return [
        (
            slice(end - width if options["window_type"] == "Rolling" else 0, end),
            slice(end - width, min(end + step, rows) - width),
        )
        for end in range(width, rows, step)
    ]
