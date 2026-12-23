"""The errors a caller can receive. `code` and `status` are part of the contract."""

from __future__ import annotations


class ModelError(Exception):
    code = "execution_failed"
    status = 500


class BadRequest(ModelError):
    """The engine sent something the contract does not allow. A bug, not an author's mistake."""

    code = "bad_request"
    status = 400


class UnknownTransform(ModelError):
    code = "unknown_transform"
    status = 404


class OptionsRefused(ModelError):
    """The author's options cannot be used. The message is shown to the author."""

    code = "options_refused"
    status = 422


class ModelRefused(ModelError):
    """The saved model cannot be used by this transform. The message is shown to the author."""

    code = "model_refused"
    status = 422


class ExecutionFailed(ModelError):
    """The model could not be computed, or it broke its own declared outputs."""
