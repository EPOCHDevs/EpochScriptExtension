"""Run an allocator the way the service does, from arrays with a row for each time and a column for each asset."""

from __future__ import annotations

import numpy as np
import pyarrow as pa

from epochscript_extension.model import Inputs
from epochscript_extension.options import normalise
from epochscript_extension.registry import Registry

REGISTRY = Registry()
ALLOCATORS = [e["id"] for e in REGISTRY.metadata() if "weight" in {o["id"] for o in e["outputs"]}]
NAMES = ["A", "B", "C", "D", "E"]


def returns(rows=130, assets=5, seed=1):
    draw = np.random.default_rng(seed)
    return draw.normal(0.004, 0.008, (rows, 1)) + draw.normal(0.0004, 0.01, (rows, assets))


def options(transform, **chosen):
    entry = REGISTRY.get(transform)
    declared = entry.metadata["options"]
    sent = {o["id"]: o.get("default", [] if o.get("type") == "List" else {}) for o in declared}
    read = normalise(entry.metadata, sent | {"lookback": 60, "step_size": 20} | chosen)
    entry.model.check(read)
    return read


def run(transform, values, more=None, **chosen):
    """`more` has other inputs. One that is (array, names) is a tuple, whose places are the last axis."""
    model = REGISTRY.get(transform).model
    slot = "returns" if transform in ("risk_budgeting", "black_litterman") else "SLOT"
    table, slots, fields = {}, {}, {}
    for name, column in ({slot: values} | (more or {})).items():
        places = [column]
        if isinstance(column, tuple):
            places, fields[name] = np.moveaxis(column[0], -1, 0), column[1]
        slots[name] = [f"{name}_{place}" for place in range(len(places))]
        for each, place in zip(slots[name], places, strict=True):
            place = np.broadcast_to(place, values.shape)
            table[each] = pa.FixedSizeListArray.from_arrays(
                pa.array(place.reshape(-1), from_pandas=True), values.shape[1]
            )
    inputs = Inputs(pa.table(table), slots, assets=NAMES[: values.shape[1]], tuple_fields=fields)
    return model.execute(inputs, options(transform, **chosen))
