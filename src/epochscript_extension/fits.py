"""Fit a model on several columns: again and again as a window moves, or once on every row.

A row counts when all its features are finite. Other rows are not fitted and get no output.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .errors import ExecutionFailed
from .model import Inputs, Options, Outputs, Rows
from .windows import refits, shown, too_little_history

Columns = Mapping[str, np.ndarray]
Shapes = Mapping[str, tuple[int, ...]]  # output id -> the shape of its value in one row


def rolling(
    transform: str,
    inputs: Inputs,
    options: Options,
    shapes: Shapes,
    fewest: int,
    train: Callable[[str, np.ndarray], Callable[[np.ndarray], Columns]],
) -> Outputs:
    """`train` fits on the rows of a window, and what it returns describes the rows after it.

    Reads the shared options `window_size`, `window_type`, `refit_every` and `predict_step`.
    """
    rows, window = inputs.features("SLOT"), options["window_size"]
    columns = _missing(max(0, len(rows) - window), shapes)
    if len(rows) < window:
        return Outputs(Rows.LAST, columns, warnings=[too_little_history(len(rows), window)])

    usable = np.isfinite(rows).all(axis=1)
    fits = refits(transform, inputs, options)
    for number, (training, block) in enumerate(fits, 1):
        where = f"{transform}: window {number} of {len(fits)}"
        sample = rows[training][usable[training]]
        if len(sample) < fewest:
            raise ExecutionFailed(f"{where}: {len(sample)} usable rows where a fit needs {fewest}")
        describe = train(where, sample)
        found = np.arange(block.start, block.stop)[usable[window:][block]]
        if len(found):
            for name, values in describe(rows[window:][found]).items():
                columns[name][found] = values
    for values in columns.values():
        values[~shown(transform, inputs, options)] = np.nan
    return Outputs(Rows.LAST, columns)


def whole_sample(
    transform: str,
    inputs: Inputs,
    options: Options,
    shapes: Shapes,
    fewest: int,
    describe: Callable[[str, np.ndarray], Columns],
) -> Outputs:
    """`describe` fits on every usable row and describes those same rows."""
    rows = inputs.features("SLOT")
    usable = np.isfinite(rows).all(axis=1)
    fewest = max(fewest, options["min_training_samples"])
    if usable.sum() < fewest:
        warning = (
            f"too little history: {usable.sum()} usable rows where this whole-sample fit needs at "
            f"least {fewest}. It produces no output here"
        )
        return Outputs(Rows.LAST, _missing(0, shapes), warnings=[warning])
    columns = _missing(len(rows), shapes)
    for name, values in describe(transform, rows[usable]).items():
        columns[name][usable] = values
    return Outputs(Rows.INPUT, columns)


def _missing(rows: int, shapes: Shapes) -> dict[str, Any]:
    return {name: np.full((rows, *shape), np.nan) for name, shape in shapes.items()}
