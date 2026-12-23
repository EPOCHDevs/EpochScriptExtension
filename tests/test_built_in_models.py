"""Every built-in model answers through the service what its own metadata declares."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from client import execute_request, read_table

from epochscript_extension.registry import Registry
from epochscript_extension.service import Service

VALUES = 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(1).standard_normal(260)))
RETURNS = np.diff(np.log(VALUES))
REGISTRY = Registry()

# What an author has to choose. Every other option is at its default.
CHOICES = {"model_ref": "saved", "random_state": 7, "horizon": 5, "min_training_samples": 100, "n_components": 1}


def call(service, folder, transform, values, **extra):
    metadata = REGISTRY.get(transform).metadata
    options = {o["id"]: CHOICES.get(o["id"], o.get("default")) for o in metadata["options"]}
    for option in metadata["options"]:
        if option.get("type") == "Duration":
            options[option["id"]] = {"rows": option["default"]}
    slots = {i["id"]: [i["id"]] for i in metadata["inputs"] if not i["id"].startswith("__")}
    with pa.OSFile(str(folder / "input.arrow"), "wb") as sink:
        table = pa.table({name: pa.array(values, pa.float64()) for name in slots})
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    request = execute_request(transform, folder, options) | {"inputs": slots}
    return service.execute(request | extra)


def families():
    entries = {entry["id"]: entry.get("modelArtifact", {}) for entry in REGISTRY.metadata()}
    uses = {}
    for name, artifact in entries.items():
        if "consumes" in artifact:
            fits = [n for n, a in entries.items() if a.get("produces") == artifact["consumes"]]
            uses.setdefault(fits[0], []).append(name)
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
    assert len(USES[fit]) == 3
    for transform in USES[fit]:
        reply = call(service, tmp_path, transform, RETURNS[-40:], model_input_path=str(model), held_out=False)
        table = read_table(tmp_path / "output.arrow")
        assert table.num_rows == reply["num_rows"] == (1 if transform.endswith("_from_fit") else 40)
        assert all(np.isfinite(column.to_numpy()).all() for column in table.flatten().columns)
