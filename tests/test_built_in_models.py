"""Every built-in model answers through the service what its own metadata declares."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from client import execute_request, read_table, write_table

from epochscript_extension.registry import Registry
from epochscript_extension.service import Service

VALUES = 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(1).standard_normal(260)))
RETURNS = np.diff(np.log(VALUES))
ASSETS = 12
REGISTRY = Registry()

# What an author has to choose. Every other option is at its default.
CHOICES = {"model_ref": "saved", "random_state": 7, "horizon": 5, "min_training_samples": 100, "n_components": 1,
           "window": 100, "window_size": 200}  # fmt: skip


def call(service, folder, transform, values, **extra):
    metadata = REGISTRY.get(transform).metadata
    options = {o["id"]: CHOICES.get(o["id"], default(o)) for o in metadata["options"]}
    for option in metadata["options"]:
        if option.get("type") == "Duration":
            options[option["id"]] = {"rows": option["default"]}
    width = options.get("num_vars", 1)
    kept = metadata.get("modelArtifact", {}).get("supervisedCoordinateInput")  # by the engine
    slots = {
        i["id"]: [f"{i['id']}_{place}" for place in range(width if i["type"] == "NumericTuple" else 1)]
        for i in metadata["inputs"]
        if not (i["id"].startswith("__") or i["id"] == kept or i.get("optional"))
    }
    if width > 1 and "SLOT" in slots:
        slots["SLOT"] = [f"SLOT_{place}" for place in range(width)]
    # Each column starts at another row, so that none follows from the others.
    columns = {name: np.roll(values, 7 * place) for place, name in enumerate(sum(slots.values(), []))}
    if metadata.get("isCrossSectional"):
        columns = {name: per_asset(column) for name, column in columns.items()}
    write_table(folder / "input.arrow", columns)
    request = execute_request(transform, folder, options) | {"inputs": slots}
    if metadata.get("isCrossSectional"):
        request["assets"] = [f"asset {place}" for place in range(ASSETS)]
    return service.execute(request | extra)


def default(option):
    """The engine sends a list or an object where the metadata leaves its default out."""
    empty = [] if option.get("type") == "List" else {} if option.get("type", "").startswith("Portfolio") else None
    return option.get("default", empty)


def per_asset(column):
    every = np.stack([np.roll(column, 50 * asset) for asset in range(ASSETS)], axis=1)
    return pa.FixedSizeListArray.from_arrays(every.reshape(-1), ASSETS)


def families():
    entries = {entry["id"]: entry.get("modelArtifact", {}) for entry in REGISTRY.metadata()}
    uses = {
        fit: [name for name, artifact in entries.items() if artifact.get("consumes") == made["produces"]]
        for fit, made in entries.items()
        if "produces" in made
    }
    return uses, [name for name, artifact in entries.items() if not artifact]


USES, PLAIN = families()


@pytest.mark.parametrize("transform", PLAIN)
def test_a_plain_transform(tmp_path, transform):
    reply = call(Service(REGISTRY, tmp_path), tmp_path, transform, VALUES)
    assert reply["warnings"] == []
    table = read_table(tmp_path / "output.arrow")
    assert table.num_rows == reply["num_rows"] > 0
    assert any(column.null_count < len(column) for column in table.columns)


@pytest.mark.parametrize("fit", USES)
def test_a_fit_and_everything_that_uses_it(tmp_path, fit):
    service, model = Service(REGISTRY, tmp_path), tmp_path / "model.json"
    call(service, tmp_path, fit, RETURNS, model_output_path=str(model))
    assert USES[fit]
    for transform in USES[fit]:
        reply = call(service, tmp_path, transform, RETURNS[-40:], model_input_path=str(model), held_out=False)
        table = read_table(tmp_path / "output.arrow")
        assert table.num_rows == reply["num_rows"] == (1 if transform.endswith("_from_fit") else 40)
        assert all(np.isfinite(column.to_numpy()).all() for column in table.flatten().columns)
