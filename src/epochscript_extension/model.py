"""What a model implements: `check` its options and `execute` on one table.

A model never sees graph names. It gets the input columns by slot id and returns the output columns by
output id, as its metadata names them.

A cross-sectional model gets all assets in one call. Each input has a second axis for the assets, in
the order of `assets`, and so has each output with a value for each asset.
"""

from __future__ import annotations

import abc
import dataclasses
import enum
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa

from .errors import BadRequest

Options = Mapping[str, Any]


class Rows(str, enum.Enum):
    """Whose rows the outputs have. The engine attaches the index; a model never returns one."""

    INPUT = "input"  # one output row for each input row, in the same order
    LAST = "last"  # the last input rows, as many as the columns have
    SCALAR = "scalar"  # exactly one row, with no position in time


@dataclasses.dataclass(frozen=True)
class Inputs:
    table: pa.Table
    slots: Mapping[str, Sequence[str]]  # slot id -> its columns in `table`, in authored order
    saved: Mapping[str, Any] | None = None  # the fitted state, for a transform that uses a saved model
    held_out: bool = False  # with a saved model: every row is after the rows it was fitted on
    times: np.ndarray | None = None  # when each row is, sent when an option is a length of time
    assets: Sequence[str] = ()  # the name of each asset, for a cross-sectional model
    tuple_fields: Mapping[str, Sequence[str]] = dataclasses.field(default_factory=dict)  # by slot

    @property
    def num_rows(self) -> int:
        return self.table.num_rows

    def numbers(self, slot: str) -> np.ndarray:
        """The slot's only column as float64. A missing value is NaN."""
        columns = self.slots.get(slot, ())
        if len(columns) != 1:
            raise BadRequest(f"slot '{slot}' needs exactly one column, got {len(columns)}")
        return _numbers(self.table.column(columns[0]))

    def features(self, slot: str) -> np.ndarray:
        """The slot's columns side by side, on a last axis. A tuple is several columns."""
        columns = []
        for name in self.slots.get(slot, ()):
            column = self.table.column(name)
            if pa.types.is_struct(column.type):
                columns += [_numbers(field) for field in column.combine_chunks().flatten()]
            else:
                columns.append(_numbers(column))
        if not columns:
            raise BadRequest(f"slot '{slot}' needs at least one column")
        return np.stack(columns, axis=-1)

    def at(self, slot: str, row: int) -> np.ndarray:
        """`features` of one row, without reading the others."""
        return dataclasses.replace(self, table=self.table.slice(row, 1)).features(slot)[0]


def _numbers(column: pa.Array | pa.ChunkedArray) -> np.ndarray:
    if pa.types.is_fixed_size_list(column.type):  # one number for each asset
        if column.null_count:
            raise BadRequest("a column of lists must have a list in every row")
        return _numbers(column.combine_chunks().flatten()).reshape(-1, column.type.list_size)
    return column.cast(pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)


@dataclasses.dataclass(frozen=True)
class Outputs:
    rows: Rows
    # Output id -> values. NaN means missing. An output with a value for each asset has a second axis for
    # the assets, and a tuple output has a last axis for its places.
    columns: Mapping[str, np.ndarray | pa.Array]
    warnings: Sequence[str] = ()  # shown to the author; the study goes on
    # The name of each place in a tuple output. Places without names are $0, $1, and so on.
    tuple_fields: Mapping[str, Sequence[str]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Fit:
    """What a transform that saves a model returns, in place of Outputs."""

    state: Mapping[str, Any]  # plain JSON values: everything another study needs to use the fit
    method: str  # how the library fitted it, for the model's record
    restarts: int = 0  # how many random starting points were tried after the first


class Model(abc.ABC):
    id: str

    def check(self, options: Options) -> None:
        """Raise OptionsRefused for options the metadata alone cannot rule out."""

    @abc.abstractmethod
    def execute(self, inputs: Inputs, options: Options) -> Outputs | Fit: ...
