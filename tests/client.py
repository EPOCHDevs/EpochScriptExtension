"""A small caller that speaks the contract the way the engine does."""

from __future__ import annotations

import http.client
import json
import socket
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc

ADF_DEFAULTS = {
    "window": 100,
    "min_periods": 0,
    "adf_lag": 1,
    "significance": 0.05,
    "deterministic": "c",
    "window_type": "Rolling",
}


class Connection(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout: float = 30) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = str(path)

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)

    def call(self, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
        data = None if body is None else body if isinstance(body, bytes) else json.dumps(body)
        self.request(method, path, body=data)
        response = self.getresponse()
        return response.status, json.loads(response.read())


def write_table(path: Path, columns: dict[str, Any]) -> None:
    table = pa.table(columns)
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def read_table(path: Path) -> pa.Table:
    with pa.memory_map(str(path)) as source:
        return pa.ipc.open_file(source).read_all()


def execute_request(transform: str, folder: Path, options: dict[str, Any]) -> dict[str, Any]:
    return {
        "transform": transform,
        "options": options,
        "inputs": {"SLOT": ["SLOT"]},
        "input_path": str(folder / "input.arrow"),
        "output_path": str(folder / "output.arrow"),
    }
