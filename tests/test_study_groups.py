"""Model work counts against the study that asked for it. Uses the kernel's own control groups.

Needs a user session that hands out control groups (systemd), and pytest must run inside it.
Skipped elsewhere, such as in most containers. To start pytest inside one:

    systemd-run --user --scope python -m pytest
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from client import ADF_DEFAULTS, execute_request
from running_server import ROOT, Server, running, wait_for

CGROUPS = Path("/sys/fs/cgroup")
STUDY = """
import json, sys
from client import *
from pathlib import Path
sys.stdin.readline()  # wait to be placed in the study's group
connection = Connection(Path(sys.argv[1]))
try:
    answer = connection.call('POST', '/v1/execute', json.loads(sys.argv[2]))
except OSError as error:
    answer = [None, type(error).__name__]
print(json.dumps(answer), flush=True)
"""


@pytest.fixture
def studies():
    """A folder that may hold one control group for each study."""
    if shutil.which("systemd-run") is None:
        pytest.skip("no systemd to hand out control groups")
    holder = subprocess.Popen(
        ["systemd-run", "--user", "--scope", "-q", "-p", "Delegate=yes", "sleep", "300"],
        stderr=subprocess.DEVNULL,
    )
    try:
        folder = _group_of(holder)
        if folder is None:
            pytest.skip("this session cannot hand out control groups")
        # A group that holds programs cannot limit the groups inside it.
        (folder / "holder").mkdir()
        (folder / "holder/cgroup.procs").write_text(str(holder.pid))
        (folder / "cgroup.subtree_control").write_text("+memory")
        if not _can_move_a_process_to(folder / "holder"):
            pytest.skip("pytest runs outside the user session: systemd-run --user --scope python -m pytest")
        yield folder
    finally:
        holder.kill()
        holder.wait()


def _can_move_a_process_to(group: Path) -> bool:
    """The kernel refuses when only an administrator owns the group that holds both places."""
    process = subprocess.Popen(["sleep", "30"])
    try:
        (group / "cgroup.procs").write_text(str(process.pid))
        return True
    except PermissionError:
        return False
    finally:
        process.kill()
        process.wait()


def _group_of(holder: subprocess.Popen) -> Path | None:
    def scope() -> str:
        membership = Path(f"/proc/{holder.pid}/cgroup").read_text().strip()
        return membership.removeprefix("0::") if membership.endswith(".scope") else ""

    before = Path("/proc/self/cgroup").read_text().strip().removeprefix("0::")
    try:
        wait_for(lambda: holder.poll() is not None or scope() not in ("", before), 5, "no scope")
        folder = CGROUPS / scope().lstrip("/")
        return folder if os.access(folder / "cgroup.subtree_control", os.W_OK) else None
    except (AssertionError, FileNotFoundError):
        return None


@pytest.fixture
def server(tmp_path, studies):
    running_server = Server(tmp_path, "--study-groups", str(studies))
    yield running_server
    running_server.close()


class Study:
    def __init__(self, server: Server, group: Path | None, transform: str, options: dict) -> None:
        folder = server.folder(transform, [float(n % 7) for n in range(150)])
        request = json.dumps(execute_request(transform, folder, options))
        self.process = subprocess.Popen(
            [sys.executable, "-c", STUDY, server.socket, request],
            env=os.environ | {"PYTHONPATH": str(ROOT / "tests")},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        if group is not None:
            group.mkdir()
            (group / "memory.max").write_text(str(300 * 1024**2))
            (group / "memory.swap.max").write_text("0")
            (group / "cgroup.procs").write_text(str(self.process.pid))
        self.process.stdin.write("placed\n")
        self.process.stdin.flush()

    def answer(self):
        output, _ = self.process.communicate(timeout=30)
        return json.loads(output)


def _members(group: Path) -> list[int]:
    return [int(pid) for pid in (group / "cgroup.procs").read_text().split()]


def test_a_worker_joins_its_callers_group_and_leaves_with_it(server, studies):
    group = studies / "study-1"
    study = Study(server, group, "probe_spin", {})
    worker = server.worker_pid()
    assert sorted(_members(group)) == sorted([study.process.pid, worker])
    assert server.process.pid not in _members(group)

    study.process.kill()
    study.process.wait()
    wait_for(lambda: not running(worker), 1, "the worker outlived its study")
    wait_for(lambda: _members(group) == [], 1, "the group is not empty")
    group.rmdir()


def test_a_model_that_outgrows_its_study_ends_that_study_only(server, studies):
    group = studies / "study-1"
    greedy = Study(server, group, "probe_fill", {})
    modest = Study(server, studies / "study-2", "adf", ADF_DEFAULTS)
    assert greedy.answer() == [None, "RemoteDisconnected"]
    assert "oom_kill 1" in (group / "memory.events").read_text()
    assert modest.answer()[0] == 200
    assert server.process.poll() is None


def test_a_caller_outside_every_study_cannot_execute(server):
    status, body = Study(server, None, "adf", ADF_DEFAULTS).answer()
    assert (status, body["error"]["code"]) == (500, "execution_failed")
    assert "is not in a study's control group" in body["error"]["message"]
    assert server.connect().call("GET", "/v1/metadata")[0] == 200


def test_a_folder_that_is_no_control_group_stops_the_server(tmp_path):
    with pytest.raises(AssertionError, match="is not a control group folder"):
        Server(tmp_path, "--study-groups", str(tmp_path))
