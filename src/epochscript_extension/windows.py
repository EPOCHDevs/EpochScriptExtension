"""Cut a series into the samples a windowed model is fitted on."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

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
