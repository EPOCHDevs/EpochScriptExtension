"""Find the models in a package and pair each one with its metadata entry."""

from __future__ import annotations

import dataclasses
import importlib
import json
import pkgutil
from collections.abc import Iterable, Mapping
from importlib import resources
from typing import Any

from .errors import UnknownTransform
from .model import Model

BUILT_IN = "epochscript_extension"


@dataclasses.dataclass(frozen=True)
class Entry:
    model: Model
    metadata: Mapping[str, Any]


class Registry:
    """Every served transform. A model without metadata, or metadata without a model, is an error."""

    def __init__(self, packages: Iterable[str] = (BUILT_IN,)) -> None:
        self._entries: dict[str, Entry] = {}
        for package in packages:
            self._load(package)

    def _load(self, package: str) -> None:
        metadata = {entry["id"]: entry for entry in _metadata_files(package)}
        models = {model.id: model for model in _models(package)}
        if metadata.keys() != models.keys():
            raise RuntimeError(
                f"{package}: metadata without a model: {sorted(metadata.keys() - models.keys())}; "
                f"models without metadata: {sorted(models.keys() - metadata.keys())}"
            )
        repeated = sorted(models.keys() & self._entries.keys())
        if repeated:
            raise RuntimeError(f"{package}: already served by another package: {repeated}")
        for name, model in models.items():
            self._entries[name] = Entry(model, metadata[name])

    def get(self, transform: str) -> Entry:
        try:
            return self._entries[transform]
        except KeyError:
            raise UnknownTransform(
                f"'{transform}' is not served by this model package; it serves {sorted(self._entries)}"
            ) from None

    def metadata(self) -> list[Mapping[str, Any]]:
        return [self._entries[name].metadata for name in sorted(self._entries)]


def _metadata_files(package: str) -> Iterable[Mapping[str, Any]]:
    pending = [resources.files(package) / "metadata"]
    while pending:
        for item in pending.pop().iterdir():
            if item.is_dir():
                pending.append(item)
            elif item.name.endswith(".json"):
                yield json.loads(item.read_text(encoding="utf-8"))


def _models(package: str) -> Iterable[Model]:
    root = importlib.import_module(f"{package}.models")
    for info in pkgutil.walk_packages(root.__path__, prefix=f"{root.__name__}."):
        module = importlib.import_module(info.name)
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, Model) and value.__module__ == info.name:
                yield value()
