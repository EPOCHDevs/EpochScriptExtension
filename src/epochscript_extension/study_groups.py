"""Count a worker's memory and processor time against the study that called it.

Platform runs each study in a control group of its own, a direct child of one folder. A worker is
forked from the server, so it starts in the server's group, outside every study's limit. Before it
computes anything it moves into its caller's group.
"""

from __future__ import annotations

import os
import socket
import struct
from pathlib import Path

_CREDENTIALS = struct.Struct("3i")  # process id, user id, group id


def join_callers_group(connection: socket.socket, folder: Path) -> str | None:
    """Move this process into the caller's group. Returns the reason when that is impossible.

    Only the group's name is taken from the kernel's answer, because the path it reports depends on
    the control group namespace of the process that asks.
    """
    credentials = connection.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, _CREDENTIALS.size
    )
    caller, _, _ = _CREDENTIALS.unpack(credentials)
    outside = f"process {caller} is not in a study's control group under {folder}"
    try:
        name = _group_name(Path(f"/proc/{caller}/cgroup").read_text())
        members = folder / name / "cgroup.procs"
        if not name or str(caller) not in members.read_text().split():
            return outside
        members.write_text(str(os.getpid()))
    except FileNotFoundError:
        return outside
    except OSError as error:
        return f"cannot join the control group of process {caller} under {folder}: {error}"
    return None


def _group_name(membership: str) -> str:
    for line in membership.splitlines():
        if line.startswith("0::"):
            return line.rpartition("/")[2]
    return ""
