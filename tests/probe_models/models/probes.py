"""Models that misbehave on purpose. Loaded by the tests only, with `--models probe_models`."""

import os
import signal
from pathlib import Path

import numpy as np

from epochscript_extension.model import Inputs, Model, Options, Outputs, Rows


class Spin(Model):
    """Never finishes. Writes its process id next to the input, so a test can watch it."""

    id = "probe_spin"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        Path(os.environ["PROBE_PID_FILE"]).write_text(str(os.getpid()))
        while True:
            np.linalg.svd(np.ones((40, 40)))


class Die(Model):
    """Killed the way the kernel kills a process that runs out of memory."""

    id = "probe_die"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        os.kill(os.getpid(), signal.SIGKILL)
        raise AssertionError("unreachable")


class WrongRows(Model):
    id = "probe_wrong_rows"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        return Outputs(Rows.INPUT, {"result": np.zeros(inputs.num_rows + 1)})


class Raise(Model):
    id = "probe_raise"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        raise ZeroDivisionError("on purpose")


class Fill(Model):
    """Takes memory until something stops it."""

    id = "probe_fill"

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        blocks = []
        while True:
            blocks.append(np.ones(2_000_000))
