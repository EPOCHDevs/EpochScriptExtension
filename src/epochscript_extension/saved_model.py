"""The file that carries a fitted model from one study to another.

It is JSON, so reading one never runs code, and it names its own format, so a model saved by
another implementation is refused instead of misread. The engine stores the file, seals it with
the facts of the study that made it, and hands the same bytes back. It never looks inside.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .errors import ExecutionFailed, ModelRefused


def write(path: Path, metadata: Mapping[str, Any], state: Mapping[str, Any], versions: Mapping[str, str]) -> None:
    document = {"format": _format(metadata), "versions": dict(versions), "state": dict(state)}
    try:
        text = json.dumps(document, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise ExecutionFailed(f"{metadata['id']}: the fitted model cannot be saved: {error}") from error
    path.write_text(text, encoding="utf-8")


def read(path: Path, metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    expected = _format(metadata)
    try:
        document = json.loads(path.read_bytes())
        found, state = document["format"], document["state"]
    except (ValueError, KeyError, TypeError):
        found, state = "an unknown format", None
    if found != expected or not isinstance(state, dict):
        raise ModelRefused(
            f"{metadata['id']}: reads models saved as {expected}, and this one is saved as {found}. "
            "Fit the model again"
        )
    return state


def _format(metadata: Mapping[str, Any]) -> str:
    return metadata["modelArtifact"]["payloadFormat"]
