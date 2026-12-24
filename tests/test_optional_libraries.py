"""The `portfolio` extra is optional. A server without it serves everything else."""

import sys

import pytest
from allocators import ALLOCATORS

from epochscript_extension.errors import UnknownTransform
from epochscript_extension.registry import Registry


def without(monkeypatch, library):
    """As in an environment where `library` is not installed."""
    for name in list(sys.modules):
        if name.startswith(("epochscript_extension.models", "epochscript_extension.portfolio", f"{library}.")):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, library, None)
    return Registry()


def test_transforms_that_need_an_absent_library_are_not_served(monkeypatch):
    everything = {entry["id"] for entry in Registry().metadata()}
    registry = without(monkeypatch, "riskfolio")
    assert {entry["id"] for entry in registry.metadata()} == everything - set(ALLOCATORS)
    with pytest.raises(UnknownTransform, match=r"'hrp' needs .* \['riskfolio'\]. The package's `portfolio` extra"):
        registry.get("hrp")


def test_any_other_absent_library_is_a_broken_installation(monkeypatch):
    with pytest.raises(ModuleNotFoundError, match="hmmlearn"):
        without(monkeypatch, "hmmlearn")


def test_vectorbt_is_not_installed():
    """Its licence is why the extra has `portfolio-overrides.txt`."""
    with pytest.raises(ModuleNotFoundError):
        import vectorbt  # noqa: F401
