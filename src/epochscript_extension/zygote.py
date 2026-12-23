"""One process that loads the libraries once and forks a worker for each connection.

The zygote never computes a model. A library that has started its own threads can hang in a
forked child (scikit-learn's k-means does), so the parent only imports, accepts and forks.

How a worker ends:
  * The caller closes the connection, or dies for any reason: the kernel reports the hang-up
    on the zygote's copy of the socket, and the zygote kills the worker, computing or not.
  * The zygote dies: the worker asked the kernel for SIGKILL when its parent ends.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import select
import signal
import socket
import sys
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("epochscript_extension")

_PR_SET_PDEATHSIG = 1
_HANGUP = select.POLLRDHUP | select.POLLHUP | select.POLLERR
_libc = ctypes.CDLL(None, use_errno=True)

Serve = Callable[[socket.socket], None]


class Zygote:
    def __init__(self, socket_path: Path, serve: Serve) -> None:
        self._path = socket_path
        self._serve = serve
        self._workers: dict[int, socket.socket] = {}  # worker's process id -> our copy
        self._ended_by_us: set[int] = set()
        self._stopping = False
        self._poll = select.poll()

    def run(self) -> None:
        listener = _listen(self._path)
        wake_read, wake_write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        signal.set_wakeup_fd(wake_write, warn_on_full_buffer=False)
        signal.signal(signal.SIGCHLD, lambda *_: None)
        signal.signal(signal.SIGTERM, self._stop)
        signal.signal(signal.SIGINT, self._stop)
        self._poll.register(listener, select.POLLIN)
        self._poll.register(wake_read, select.POLLIN)
        gc.collect()
        gc.freeze()  # keeps the libraries' pages shared with the workers
        log.info("ready on %s", self._path)
        try:
            while not self._stopping:
                for descriptor, _ in self._poll.poll():
                    if descriptor == listener.fileno():
                        self._accept(listener, wake_read, wake_write)
                    elif descriptor == wake_read:
                        _drain(wake_read)
                    else:
                        self._hung_up(descriptor)
                self._reap()
        finally:
            listener.close()
            self._path.unlink(missing_ok=True)
            self._end_all()
            signal.set_wakeup_fd(-1)
            os.close(wake_read)
            os.close(wake_write)

    def _stop(self, *_: object) -> None:
        self._stopping = True

    def _accept(self, listener: socket.socket, *wake: int) -> None:
        try:
            connection, _ = listener.accept()
        except (BlockingIOError, ConnectionAbortedError):
            return
        connection.setblocking(True)
        parent = os.getpid()
        try:
            pid = os.fork()
        except OSError as error:
            log.error("cannot fork a worker: %s", error)
            connection.close()
            return
        if pid == 0:
            self._become_worker(parent, connection, listener, *wake)
        self._workers[pid] = connection
        self._poll.register(connection, _HANGUP)

    def _become_worker(
        self, parent: int, connection: socket.socket, listener: socket.socket, *wake: int
    ) -> None:
        """Runs in the child and never returns."""
        status = 1
        try:
            _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
            if os.getppid() != parent:  # the zygote died before the line above took effect
                os._exit(1)
            signal.set_wakeup_fd(-1)
            for number in (signal.SIGCHLD, signal.SIGTERM, signal.SIGINT):
                signal.signal(number, signal.SIG_DFL)
            listener.close()
            for descriptor in wake:
                os.close(descriptor)
            for other in self._workers.values():
                other.close()  # a copy left open here would hide that caller's hang-up
            self._serve(connection)
            status = 0
        except (BrokenPipeError, ConnectionResetError):
            status = 0  # the caller left while an answer was on its way
        except BaseException:
            log.exception("worker failed")
        finally:
            sys.stderr.flush()
            os._exit(status)

    def _hung_up(self, descriptor: int) -> None:
        for pid, connection in self._workers.items():
            if connection.fileno() == descriptor:
                self._poll.unregister(descriptor)
                self._end(pid)
                return

    def _end(self, pid: int) -> None:
        self._ended_by_us.add(pid)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _reap(self) -> None:
        while self._workers:
            pid, status = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                return
            self._forget(pid, status)

    def _forget(self, pid: int, status: int) -> None:
        connection = self._workers.pop(pid)
        ended_by_us = pid in self._ended_by_us
        self._ended_by_us.discard(pid)
        if not ended_by_us:
            self._poll.unregister(connection)
            if os.WIFSIGNALED(status):
                log.error("worker %d was killed by signal %d", pid, os.WTERMSIG(status))
        # Closing our copy is what tells a waiting caller that its worker is gone.
        connection.close()

    def _end_all(self) -> None:
        for pid in list(self._workers):
            self._end(pid)
        for pid in list(self._workers):
            _, status = os.waitpid(pid, 0)
            self._forget(pid, status)


def _listen(path: Path) -> socket.socket:
    """Bind the socket, readable and writable by this user only."""
    if path.is_socket():
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()  # left behind by a server that was killed
            else:
                raise RuntimeError(f"another server is already listening on {path}")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    previous = os.umask(0o177)
    try:
        listener.bind(str(path))
    finally:
        os.umask(previous)
    listener.listen(128)
    listener.setblocking(False)
    return listener


def _drain(descriptor: int) -> None:
    try:
        while os.read(descriptor, 4096):
            pass
    except BlockingIOError:
        pass
