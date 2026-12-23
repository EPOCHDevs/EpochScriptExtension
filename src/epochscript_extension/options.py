"""Validate a transform's options against its own metadata entry."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .errors import BadRequest, OptionsRefused


def normalise(metadata: Mapping[str, Any], sent: Mapping[str, Any]) -> dict[str, Any]:
    """Return the options with their declared types, or refuse them.

    The engine sends every option, defaults included, so a missing or an unknown one means
    the engine and this package disagree about the metadata. That is never filled in here.
    """
    declared = {option["id"]: option for option in metadata.get("options", [])}
    missing = sorted(declared.keys() - sent.keys())
    unknown = sorted(sent.keys() - declared.keys())
    if missing or unknown:
        raise BadRequest(
            f"{metadata['id']}: the options do not match the metadata "
            f"(missing: {missing or 'none'}; unknown: {unknown or 'none'})"
        )
    return {name: _value(metadata["id"], declared[name], value) for name, value in sent.items()}


def _value(transform: str, option: Mapping[str, Any], value: Any) -> Any:
    name = option["id"]
    kind = "Select" if "select" in option else option.get("type")

    if kind in ("Integer", "Decimal"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BadRequest(f"{transform}: option '{name}' must be a number, got {value!r}")
        if not math.isfinite(value):
            raise OptionsRefused(f"{transform}: {name} must be a finite number")
        if kind == "Integer":
            if value != int(value):
                raise OptionsRefused(f"{transform}: {name} must be a whole number, got {value}")
            value = int(value)
        low, high = option.get("min"), option.get("max")
        if low is not None and value < low:
            raise OptionsRefused(f"{transform}: {name} must be at least {low}, got {value}")
        if high is not None and value > high:
            raise OptionsRefused(f"{transform}: {name} must be at most {high}, got {value}")
        return value

    if kind == "Boolean":
        if not isinstance(value, bool):
            raise BadRequest(f"{transform}: option '{name}' must be true or false, got {value!r}")
        return value

    if kind in ("Select", "String"):
        if not isinstance(value, str):
            raise BadRequest(f"{transform}: option '{name}' must be text, got {value!r}")
        return value

    raise BadRequest(f"{transform}: option '{name}' has a type this package cannot read: {kind}")
