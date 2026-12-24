"""A model server in a process of its own, for the tests."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
from client import Connection, write_table

ROOT = Path(__file__).resolve().parent.parent


class Server:
    def __init__(self, folder: Path, *arguments: str) -> None:
        self.arguments = arguments
        self.socket = folder / "models.sock"
        self.exchange = folder / "exchange"
        self.pid_file = folder / "worker.pid"
        self.log = folder / "server.log"
        self.packages = folder / "packages"
        declare(self.packages, "probe_models")
        self.start()

    def start(self) -> None:
        environment = os.environ | {
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'tests'}:{self.packages}",
            "PROBE_PID_FILE": str(self.pid_file),
        }
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(
                [
                    sys.executable, "-m", "epochscript_extension", "serve", "--socket", self.socket,
                    "--exchange-dir", self.exchange, *self.arguments,
                ],
                env=environment,
                stderr=log,
            )  # fmt: skip
        wait_for(self._answers, 30, "the server did not start")

    def _answers(self) -> bool:
        assert self.process.poll() is None, self.log.read_text()
        try:
            self.connect().call("GET", "/v1/metadata")
            return True
        except OSError:
            return False

    def connect(self) -> Connection:
        return Connection(self.socket)

    def folder(self, name: str, values) -> Path:
        folder = self.exchange / name
        folder.mkdir()
        write_table(folder / "input.arrow", {"SLOT": pa.array(values, type=pa.float64())})
        return folder

    def worker_pid(self) -> int:
        wait_for(lambda: self.pid_file.exists() and self.pid_file.read_text(), 10, "no worker")
        return int(self.pid_file.read_text())

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(10)


def declare(folder: Path, package: str) -> None:
    """Say in `folder`, as installing `package` would, that it has models."""
    installed = folder / f"{package}-1.dist-info"
    installed.mkdir(parents=True)
    (installed / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 1\n")
    (installed / "entry_points.txt").write_text(f"[epochscript_extension.models]\n{package} = {package}\n")


def wait_for(condition, seconds: float, message: str) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        if condition():
            return time.perf_counter() - started
        time.sleep(0.002)
    raise AssertionError(message)


def running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in "ZX"
    except FileNotFoundError:
        return False
