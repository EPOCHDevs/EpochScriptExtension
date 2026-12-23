"""A model fitted by one call and used by a later one."""

from __future__ import annotations

import json

import pytest
from client import ADF_DEFAULTS, execute_request, read_table
from running_server import Server

VALUES = [0.1, 0.2, 0.4]
MEAN = sum(VALUES) / 3


@pytest.fixture
def server(tmp_path):
    running_server = Server(tmp_path)
    yield running_server
    running_server.close()


def fit(server, name="fit", mode="good"):
    folder = server.folder(name, VALUES)
    request = execute_request("probe_fit", folder, {"mode": mode})
    request["model_output_path"] = str(folder / "model.json")
    return folder, server.connect().call("POST", "/v1/execute", request)


def use(server, model, name="use"):
    folder = server.folder(name, [1.0, 2.0])
    request = execute_request("probe_use", folder, {}) | {
        "model_input_path": str(folder / "model.json"), "held_out": True,
    }  # fmt: skip
    (folder / "model.json").write_bytes(model)
    return folder, server.connect().call("POST", "/v1/execute", request)


def test_a_fit_is_saved_and_a_restarted_server_uses_it(server):
    folder, (status, body) = fit(server)
    assert status == 200
    assert body["model"] == {
        "implementation_id": "probe.mean", "implementation_schema": 1,
        "payload_format": "probe.mean.json.v1", "method": "arithmetic mean", "restarts": 2,
    }  # fmt: skip
    assert "rows" not in body
    assert not (folder / "output.arrow").exists()  # its only declared output is the engine's to fill
    model = (folder / "model.json").read_bytes()
    assert json.loads(model)["versions"].keys() >= {"epochscript-extension", "numpy", "python"}

    server.close()
    server.start()
    folder, (status, body) = use(server, model)
    assert (status, body["rows"]) == (200, "input")
    # Exactly equal: the file keeps every digit of the fit.
    assert read_table(folder / "output.arrow")["result"].to_pylist() == [1.0 - MEAN, 2.0 - MEAN]


@pytest.mark.parametrize(
    ("model", "found"),
    [
        (json.dumps({"format": "other.v2", "versions": {}, "state": {}}).encode(), "other.v2"),
        (b"\x00\x00\x00\x01EPOCH-NATIVE", "an unknown format"),
        (b"[]", "an unknown format"),
    ],
)
def test_a_model_from_another_implementation_is_refused(server, model, found):
    _, (status, body) = use(server, model)
    assert (status, body["error"]["code"]) == (422, "model_refused")
    assert body["error"]["message"] == (
        f"probe_use: reads models saved as probe.mean.json.v1, and this one is saved as {found}. "
        "Fit the model again"
    )


@pytest.mark.parametrize("mode", ["not a number", "no fit"])
def test_a_broken_fit_fails_and_leaves_no_model(server, mode):
    folder, (status, body) = fit(server, mode=mode)
    assert (status, body["error"]["code"]) == (500, "execution_failed")
    assert not (folder / "model.json").exists()


@pytest.mark.parametrize(
    ("transform", "options", "extra", "message"),
    [
        ("probe_fit", {"mode": "good"}, {}, "needs 'model_output_path'"),
        ("probe_use", {}, {}, "needs 'model_input_path'"),
        ("probe_use", {}, {"model_input_path": "/x"}, "needs 'held_out'"),
        ("adf", ADF_DEFAULTS, {"model_output_path": "/x"}, "must not have 'model_output_path'"),
        ("adf", ADF_DEFAULTS, {"model_input_path": "/x"}, "must not have 'model_input_path'"),
    ],
)
def test_a_model_file_is_sent_exactly_when_the_metadata_says_so(
    server, transform, options, extra, message
):
    folder = server.folder("call", VALUES)
    request = execute_request(transform, folder, options) | extra
    status, body = server.connect().call("POST", "/v1/execute", request)
    assert (status, body["error"]["code"]) == (400, "bad_request")
    assert message in body["error"]["message"]


def test_a_model_file_must_be_inside_the_exchange_folder(server, tmp_path):
    folder = server.folder("call", VALUES)
    request = execute_request("probe_fit", folder, {"mode": "good"})
    request["model_output_path"] = str(tmp_path / "outside.json")
    status, body = server.connect().call("POST", "/v1/execute", request)
    assert (status, body["error"]["code"]) == (400, "bad_request")
    assert not (tmp_path / "outside.json").exists()
