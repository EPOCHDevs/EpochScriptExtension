"""Serve the contract as HTTP/1.1 on one accepted connection."""

from __future__ import annotations

import json
import logging
import socket
from http.server import BaseHTTPRequestHandler
from typing import Any

from .errors import BadRequest, ExecutionFailed, ModelError
from .service import Service

log = logging.getLogger("epochscript_extension")

MAX_BODY_BYTES = 16 * 1024 * 1024  # requests carry options and paths, never data


def serve_connection(
    connection: socket.socket, service: Service, no_execute: str | None = None
) -> None:
    """Answer requests until the caller closes the connection.

    `no_execute` is the reason this worker must not compute, when there is one.
    """

    class Handler(_Handler):
        pass

    Handler.service = service
    Handler.no_execute = no_execute
    Handler(connection, ("local", 0), None)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keeps the connection open between calls
    service: Service
    no_execute: str | None

    def do_GET(self) -> None:
        if self.path == "/v1/metadata":
            self._answer(self.service.metadata)
        else:
            self._send(404, _error("not_found", f"no such call: GET {self.path}"))

    def do_POST(self) -> None:
        calls = {"/v1/check": self.service.check, "/v1/execute": self._execute}
        call = calls.get(self.path)
        try:
            body = self._body()
        except BadRequest as error:
            self.close_connection = True  # the rest of the body was not read
            self._send(error.status, _error(error.code, str(error)))
            return
        if call is None:
            self._send(404, _error("not_found", f"no such call: POST {self.path}"))
            return
        self._answer(lambda: call(_json(body)))

    def _execute(self, request: Any) -> dict[str, Any]:
        if self.no_execute is not None:
            raise ExecutionFailed(self.no_execute)
        return self.service.execute(request)

    def _answer(self, call: Any) -> None:
        try:
            status, body = 200, call()
        except ModelError as error:
            status, body = error.status, _error(error.code, str(error))
            if status == 500:
                log.error("%s", error, exc_info=error.__cause__ or error)
        except Exception as error:
            log.exception("unexpected failure in %s", self.path)
            status = 500
            body = _error("execution_failed", f"{type(error).__name__}: {error}")
        self._send(status, body)

    def _body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise BadRequest("the request needs a Content-Length header") from None
        if not 0 <= length <= MAX_BODY_BYTES:
            raise BadRequest(f"the request body must be at most {MAX_BODY_BYTES} bytes")
        return self.rfile.read(length)

    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        log.debug(format, *args)


def _json(body: bytes) -> Any:
    try:
        return json.loads(body)
    except ValueError as error:
        raise BadRequest(f"the request body is not JSON: {error}") from None


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}
