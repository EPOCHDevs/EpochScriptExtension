"""The running server: its three calls, and what happens when a process dies."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from client import ADF_DEFAULTS, execute_request, read_table
from running_server import ROOT, Server, running, wait_for

@pytest.fixture
def server(tmp_path):
    running_server = Server(tmp_path)
    yield running_server
    running_server.close()


def test_metadata_serves_the_file_and_the_versions(server):
    status, body = server.connect().call("GET", "/v1/metadata")
    assert status == 200
    assert body["contract"] == 1
    assert {"epochscript-extension", "python", "statsmodels", "numpy"} <= body["versions"].keys()
    assert body["versions"]["probe_models"] == "0.0.1"
    adf = next(entry for entry in body["transforms"] if entry["id"] == "adf")
    assert [output["id"] for output in adf["outputs"]] == [
        "adf_stat", "p_value", "critical_1pct", "critical_5pct", "critical_10pct", "is_stationary",
    ]  # fmt: skip


def test_check_accepts_and_refuses_on_one_connection(server):
    connection = server.connect()
    accepted = connection.call("POST", "/v1/check", {"transform": "adf", "options": ADF_DEFAULTS})
    assert accepted == (200, {"accepted": True})

    refused = ADF_DEFAULTS | {"window": 10}
    status, body = connection.call("POST", "/v1/check", {"transform": "adf", "options": refused})
    assert (status, body["error"]["code"]) == (422, "options_refused")
    assert body["error"]["message"] == "adf: window must be at least 20, got 10"


@pytest.mark.parametrize(
    ("request_body", "status", "code"),
    [
        ({"transform": "nope", "options": {}}, 404, "unknown_transform"),
        ({"transform": "adf", "options": {"window": 100}}, 400, "bad_request"),
        ({"transform": "adf", "options": ADF_DEFAULTS | {"extra": 1}}, 400, "bad_request"),
        ({"options": {}}, 400, "bad_request"),
        ([], 400, "bad_request"),
        (b"{not json", 400, "bad_request"),
    ],
)
def test_a_wrong_request_is_named_and_the_connection_survives(server, request_body, status, code):
    connection = server.connect()
    answer = connection.call("POST", "/v1/check", request_body)
    assert (answer[0], answer[1]["error"]["code"]) == (status, code)
    assert connection.call("GET", "/v1/metadata")[0] == 200


def test_execute_writes_the_declared_columns_and_types(server):
    values = np.random.default_rng(1).normal(size=150).cumsum()
    folder = server.folder("call", [*values[:20], None, *values[20:]])
    status, body = server.connect().call(
        "POST", "/v1/execute", execute_request("adf", folder, ADF_DEFAULTS)
    )
    assert (status, body["rows"], body["num_rows"]) == (200, "input", 151)

    output = read_table(folder / "output.arrow")
    assert [(field.name, field.type) for field in output.schema] == [
        ("adf_stat", pa.float64()), ("p_value", pa.float64()), ("critical_1pct", pa.float64()),
        ("critical_5pct", pa.float64()), ("critical_10pct", pa.float64()),
        ("is_stationary", pa.int64()),
    ]  # fmt: skip
    for column in output.columns:
        assert column.null_count == 100  # 99 to fill the window, and the missing row
        assert column[20].as_py() is None
    assert set(output["is_stationary"].drop_null().to_pylist()) <= {0, 1}


def test_full_answers_one_scalar_row(server):
    folder = server.folder("call", np.random.default_rng(1).normal(size=150))
    options = ADF_DEFAULTS | {"window_type": "Full"}
    _, body = server.connect().call("POST", "/v1/execute", execute_request("adf", folder, options))
    assert (body["rows"], body["num_rows"]) == ("scalar", 1)


@pytest.mark.parametrize("field", ["input_path", "output_path"])
@pytest.mark.parametrize("escape", ["/etc/passwd", "relative.arrow", "{exchange}/../outside.arrow"])
def test_files_outside_the_exchange_directory_are_refused(server, field, escape):
    folder = server.folder("call", [1.0])
    request = execute_request("adf", folder, ADF_DEFAULTS)
    request[field] = escape.format(exchange=server.exchange)
    status, body = server.connect().call("POST", "/v1/execute", request)
    assert (status, body["error"]["code"]) == (400, "bad_request")
    assert not (server.exchange.parent / "outside.arrow").exists()


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        ("probe_raise", "probe_raise: ZeroDivisionError: on purpose"),
        ("probe_wrong_rows", "probe_wrong_rows: output 'result' has 2 rows, expected 1"),
    ],
)
def test_a_model_that_fails_is_reported_by_name(server, transform, message):
    folder = server.folder("call", [1.0])
    connection = server.connect()
    status, body = connection.call("POST", "/v1/execute", execute_request(transform, folder, {}))
    assert (status, body["error"]) == (500, {"code": "execution_failed", "message": message})
    assert not (folder / "output.arrow").exists()
    assert connection.call("GET", "/v1/metadata")[0] == 200


def test_an_answer_can_cover_the_last_rows_and_carry_a_warning(server):
    folder = server.folder("call", [1.0, 2.0, 3.0, 4.0, 5.0])
    status, body = server.connect().call("POST", "/v1/execute", execute_request("probe_tail", folder, {}))
    assert (status, body["rows"], body["num_rows"]) == (200, "last", 3)
    assert body["warnings"] == ["two rows trained"]
    assert read_table(folder / "output.arrow")["result"].to_pylist() == [3.0, 4.0, 5.0]


def test_connections_compute_at_the_same_time(server):
    """A call that never ends must not hold up another study."""
    spinning = server.connect()
    spinning.request(
        "POST", "/v1/execute",
        body=json.dumps(execute_request("probe_spin", server.folder("a", [1.0]), {})),
    )  # fmt: skip
    worker = server.worker_pid()
    folders = [server.folder(f"b{n}", np.arange(120.0) % 7) for n in range(4)]

    def call(folder):
        request = execute_request("adf", folder, ADF_DEFAULTS)
        return server.connect().call("POST", "/v1/execute", request)[0]

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        assert list(pool.map(call, folders)) == [200] * 4
    assert running(worker)


def test_an_abandoned_call_stops_the_worker(server):
    """The engine cancels a call by closing the connection, while the study lives on."""
    connection = server.connect()
    folder = server.folder("call", [1.0])
    body = json.dumps(execute_request("probe_spin", folder, {}))
    connection.request("POST", "/v1/execute", body=body)
    worker = server.worker_pid()
    assert running(worker)

    connection.close()
    wait_for(lambda: not running(worker), 1, "the worker outlived the call")
    assert server.connect().call("GET", "/v1/metadata")[0] == 200


def test_killing_the_study_stops_the_worker(server):
    """SIGKILL gives the study no chance to say goodbye. The kernel closes its socket."""
    folder = server.folder("call", [1.0])
    script = (
        "import json, sys; from client import *; from pathlib import Path\n"
        "c = Connection(Path(sys.argv[1]))\n"
        "c.call('POST', '/v1/execute', execute_request('probe_spin', Path(sys.argv[2]), {}))"
    )
    study = subprocess.Popen(
        [sys.executable, "-c", script, server.socket, folder],
        env=os.environ | {"PYTHONPATH": str(ROOT / "tests")},
    )
    worker = server.worker_pid()
    assert running(worker) and study.poll() is None

    study.kill()
    study.wait()
    wait_for(lambda: not running(worker), 1, "the worker outlived its study")
    assert server.connect().call("GET", "/v1/metadata")[0] == 200


def test_a_killed_worker_ends_the_call_and_not_the_server(server):
    folder = server.folder("call", [1.0])
    with pytest.raises((http.client.RemoteDisconnected, ConnectionResetError)):
        server.connect().call("POST", "/v1/execute", execute_request("probe_die", folder, {}))
    assert server.connect().call("GET", "/v1/metadata")[0] == 200
    assert "was killed by signal 9" in server.log.read_text()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGKILL])
def test_no_worker_outlives_the_server(server, number):
    connection = server.connect()
    folder = server.folder("call", [1.0])
    body = json.dumps(execute_request("probe_spin", folder, {}))
    connection.request("POST", "/v1/execute", body=body)
    worker = server.worker_pid()

    server.process.send_signal(number)
    server.process.wait(5)
    wait_for(lambda: not running(worker), 1, "the worker outlived the server")
    assert server.socket.exists() == (number == signal.SIGKILL)


def test_a_restart_replaces_the_socket_a_killed_server_left(server):
    server.process.kill()
    server.process.wait()
    server.start()
    assert server.connect().call("GET", "/v1/metadata")[0] == 200


def test_only_this_user_can_reach_the_socket(server):
    assert stat.S_IMODE(server.socket.stat().st_mode) == 0o600


def test_finished_workers_are_collected(server):
    for _ in range(10):
        connection = server.connect()
        connection.call("GET", "/v1/metadata")
        connection.close()
    children = Path(f"/proc/{server.process.pid}/task/{server.process.pid}/children")
    wait_for(lambda: children.read_text().split() == [], 2, "workers were left behind")
