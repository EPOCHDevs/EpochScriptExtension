"""The three calls of the contract, without any transport."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
import platform
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc

from . import saved_model
from ._version import CONTRACT_VERSION, VERSION
from .errors import BadRequest, ExecutionFailed, ModelError
from .model import Fit, Inputs, Outputs, Rows
from .options import normalise
from .registry import Registry

LIBRARIES = ("arch", "hmmlearn", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "statsmodels")
PORTFOLIO_LIBRARIES = ("clarabel", "cvxpy", "pyportfolioopt", "riskfolio-lib")  # an optional extra

# The metadata's output types and the Arrow type each one travels as.
ARROW_TYPES = {
    "Decimal": pa.float64(),
    "Number": pa.float64(),
    "Integer": pa.int64(),
    "Boolean": pa.bool_(),
    "String": pa.string(),
    "Timestamp": pa.timestamp("ns", tz="UTC"),
}


def describe(registry: Registry) -> dict[str, Any]:
    """What a server with these packages answers to GET /v1/metadata."""
    return {
        "contract": CONTRACT_VERSION,
        "versions": versions() | registry.versions,
        "transforms": registry.metadata(),
        "skills": registry.skills,
    }


class Service:
    def __init__(self, registry: Registry, exchange_dir: Path) -> None:
        self._registry = registry
        self._exchange_dir = exchange_dir.resolve(strict=True)

    def metadata(self) -> dict[str, Any]:
        return describe(self._registry)

    def _versions(self) -> dict[str, str]:
        return versions() | self._registry.versions

    def check(self, request: Mapping[str, Any]) -> dict[str, Any]:
        _fields(request, required={"transform": str, "options": dict})
        entry = self._registry.get(request["transform"])
        entry.model.check(normalise(entry.metadata, request["options"]))
        return {"accepted": True}

    def execute(self, request: Mapping[str, Any]) -> dict[str, Any]:
        _fields(
            request,
            required={
                "transform": str,
                "options": dict,
                "inputs": dict,
                "input_path": str,
                "output_path": str,
            },
        )
        entry = self._registry.get(request["transform"])
        options = normalise(entry.metadata, request["options"])
        entry.model.check(options)
        artifact = entry.metadata.get("modelArtifact", {})
        fits, uses = "produces" in artifact, "consumes" in artifact
        _model_file(request, "model_output_path", fits)
        _model_file(request, "model_input_path", uses)
        inputs = self._read(request, bool(entry.metadata.get("isCrossSectional")))
        if uses:
            _fields(request, required={"held_out": bool})
            state = saved_model.read(self._inside(request["model_input_path"]), entry.metadata)
            inputs = dataclasses.replace(inputs, saved=state, held_out=request["held_out"])

        started = time.perf_counter()
        try:
            outputs = entry.model.execute(inputs, options)
        except ModelError:
            raise
        except Exception as error:
            raise ExecutionFailed(
                f"{request['transform']}: {type(error).__name__}: {error}"
            ) from error
        elapsed = round(time.perf_counter() - started, 6)

        if isinstance(outputs, Fit) != fits:
            raise ExecutionFailed(
                f"{request['transform']}: a transform returns a fit exactly when its metadata says "
                "that it saves a model"
            )
        if fits:
            path = self._inside(request["model_output_path"])
            saved_model.write(path, entry.metadata, outputs.state, self._versions())
            return {
                "model": {
                    "implementation_id": artifact["implementationId"],
                    "implementation_schema": artifact["implementationSchema"],
                    "payload_format": artifact["payloadFormat"],
                    "method": outputs.method,
                    "restarts": outputs.restarts,
                },
                "model_seconds": elapsed,
            }

        table = _declared_table(entry.metadata, outputs, inputs.num_rows)
        with pa.OSFile(str(self._inside(request["output_path"])), "wb") as sink:
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
        return {
            "rows": outputs.rows.value,
            "num_rows": table.num_rows,
            "warnings": list(outputs.warnings),
            "model_seconds": elapsed,
        }

    def _read(self, request: Mapping[str, Any], all_assets: bool) -> Inputs:
        path = self._inside(request["input_path"])
        try:
            with pa.memory_map(str(path)) as source:
                table = pa.ipc.open_file(source).read_all()
        except (OSError, pa.ArrowInvalid) as error:
            raise BadRequest(f"cannot read the input file: {error}") from error
        slots, times = request["inputs"], request.get("times")
        for slot, columns in slots.items():
            absent = [name for name in columns if name not in table.column_names]
            if absent:
                raise BadRequest(f"slot '{slot}' names columns the file does not have: {absent}")
        inputs = Inputs(table, slots)
        if all_assets:
            _fields(request, required={"assets": list})
            sizes = {field.type.list_size for field in table.schema if pa.types.is_fixed_size_list(field.type)}
            if sizes - {len(request["assets"])}:
                raise BadRequest(f"the request names {len(request['assets'])} assets, but the file has {sizes}")
            names = request.get("tuple_fields", {})
            inputs = dataclasses.replace(inputs, assets=request["assets"], tuple_fields=names)
        if times is None:
            return inputs
        if times not in table.column_names or not pa.types.is_timestamp(table.schema.field(times).type):
            raise BadRequest(f"'times' must name a column of timestamps in the input file, got {times!r}")
        moments = table.column(times).cast(pa.timestamp("ns", tz="UTC")).to_numpy()
        return dataclasses.replace(inputs, times=moments.astype("datetime64[ns]", copy=False))

    def _inside(self, name: str) -> Path:
        path = Path(name)
        resolved = path.parent.resolve() / path.name
        if not path.is_absolute() or not resolved.is_relative_to(self._exchange_dir):
            raise BadRequest("exchange files must be absolute paths inside the exchange directory")
        return resolved


def versions() -> dict[str, str]:
    found = {"epochscript-extension": VERSION, "python": platform.python_version()}
    for name in LIBRARIES:
        found[name] = importlib.metadata.version(name)
    for name in PORTFOLIO_LIBRARIES:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            found[name] = importlib.metadata.version(name)
    return found


def _fields(request: Mapping[str, Any], required: Mapping[str, type]) -> None:
    if not isinstance(request, Mapping):
        raise BadRequest("the request body must be a JSON object")
    for name, kind in required.items():
        if not isinstance(request.get(name), kind):
            raise BadRequest(f"the request needs '{name}' as a {kind.__name__}")


def _model_file(request: Mapping[str, Any], name: str, needed: bool) -> None:
    if isinstance(request.get(name), str) != needed:
        raise BadRequest(
            f"{request['transform']}: the request {'needs' if needed else 'must not have'} '{name}'"
        )


def _declared_table(metadata: Mapping[str, Any], outputs: Outputs, input_rows: int) -> pa.Table:
    """The outputs in declared order and type. Anything else is this package's own bug."""
    name = metadata["id"]
    declared = {output["id"]: output["type"] for output in metadata["outputs"]}
    if declared.keys() != outputs.columns.keys():
        raise ExecutionFailed(
            f"{name}: returned {sorted(outputs.columns)}, but its metadata declares {sorted(declared)}"
        )
    expected = input_rows if outputs.rows is Rows.INPUT else 1
    if outputs.rows is Rows.LAST:
        expected = min(input_rows, *(len(values) for values in outputs.columns.values()))
    arrays = []
    for output, kind in declared.items():
        if kind not in ARROW_TYPES and kind != "NumericTuple":
            raise ExecutionFailed(f"{name}: output '{output}' has an unsupported type: {kind}")
        values = outputs.columns[output]
        if len(values) != expected:
            raise ExecutionFailed(
                f"{name}: output '{output}' has {len(values)} rows, expected {expected}"
            )
        each_asset = metadata.get("isCrossSectional") and np.ndim(values) == 2 + (kind == "NumericTuple")
        if kind == "NumericTuple":
            fields = outputs.tuple_fields.get(output, [f"${place}" for place in range(values.shape[-1])])
            array = _tuple(values.reshape(-1, len(fields)) if fields else values, fields)
        else:
            array = _array(values.reshape(-1) if each_asset else values, ARROW_TYPES[kind])
        if each_asset:  # one list for each row, with a place for each asset
            array = pa.FixedSizeListArray.from_arrays(array, values.shape[1])
        arrays.append(array)
    return pa.table(arrays, names=list(declared))


def _tuple(values: np.ndarray, fields: Sequence[str]) -> pa.Array:
    """One column that holds a row of `values` in each row. A row without any number is missing."""
    if not fields:
        return pa.nulls(int(np.prod(values.shape[:-1])), pa.struct([]))
    places = [_array(place, pa.float64()) for place in values.T]
    missing = pa.array(np.isnan(values).all(axis=1))
    return pa.StructArray.from_arrays(places, fields, mask=missing)


def _array(values: np.ndarray | pa.Array, kind: pa.DataType) -> pa.Array:
    if isinstance(values, pa.Array):
        return values.cast(kind)
    if values.dtype.kind == "f":
        missing = np.isnan(values)
        # Zero stands in for a missing number only until the mask hides it.
        filled = np.where(missing, 0.0, values)
        return pa.array(filled, mask=missing).cast(kind)
    return pa.array(values).cast(kind)
