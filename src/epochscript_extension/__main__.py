"""Start the model server with `epochscript-extension serve`, or print what it would serve with `metadata`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
from collections.abc import Sequence
from pathlib import Path


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="epochscript-extension", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="answer the engine on a Unix domain socket")
    serve.add_argument("--socket", type=Path, required=True, help="where to listen")
    serve.add_argument(
        "--exchange-dir", type=Path, required=True, help="the only place tables are read or written"
    )
    serve.add_argument(
        "--threads", type=int, default=1, help="compute threads for each worker (default 1)"
    )
    metadata = commands.add_parser("metadata", help="print the answer to GET /v1/metadata, without a server")
    for command in (serve, metadata):
        command.add_argument(
            "--models",
            action="append",
            default=[],
            metavar="PACKAGE",
            help="serve this package's models as well as the built-in ones; repeatable",
        )
    serve.add_argument(
        "--study-groups",
        type=Path,
        metavar="DIR",
        help="the control group folder that holds one group for each study; a worker joins its "
        "caller's group, and a caller outside every group cannot execute",
    )
    options = parser.parse_args(arguments)
    if options.command == "metadata":
        from .registry import BUILT_IN, Registry
        from .service import describe

        print(json.dumps(describe(Registry((BUILT_IN, *options.models))), allow_nan=False), end="")
        return 0

    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s[%(process)d] %(message)s"
    )
    # The numeric libraries read these once, while they load.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(options.threads)

    import pyarrow

    from .http import serve_connection
    from .registry import BUILT_IN, Registry
    from .service import Service
    from .study_groups import join_callers_group
    from .zygote import Zygote

    pyarrow.set_cpu_count(options.threads)
    options.exchange_dir.mkdir(parents=True, exist_ok=True)
    service = Service(Registry((BUILT_IN, *options.models)), options.exchange_dir)
    service.metadata()  # fails here, not on the first study, when a library is missing
    groups = options.study_groups
    if groups is not None and not (groups / "cgroup.procs").exists():
        parser.error(f"--study-groups is not a control group folder: {groups}")

    def serve_worker(connection: socket.socket) -> None:
        refusal = None if groups is None else join_callers_group(connection, groups)
        serve_connection(connection, service, refusal)

    Zygote(options.socket, serve_worker).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
