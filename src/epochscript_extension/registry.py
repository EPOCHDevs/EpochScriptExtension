"""Find the models in a package and pair each one with its metadata entry."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import inspect
import json
import pkgutil
import re
from collections.abc import Iterable, Mapping
from importlib import resources
from typing import Any

from .errors import UnknownTransform
from .model import Model
from .skills import skill_files

BUILT_IN = "epochscript_extension"

# An installed package that has models names itself under this entry point group in its pyproject.toml.
GROUP = "epochscript_extension.models"

# The libraries of the `portfolio` extra. A server without them does not serve the models that use them.
OPTIONAL = {"cvxpy", "pypfopt", "riskfolio"}


def installed_packages() -> tuple[str, ...]:
    """The built-in package, then every other installed package that has models.

    What is installed decides alone, so every server of one installation serves the same transforms.
    """
    added = {entry.value for entry in importlib.metadata.entry_points(group=GROUP)}
    return BUILT_IN, *sorted(added)


@dataclasses.dataclass(frozen=True)
class Entry:
    model: Model
    metadata: Mapping[str, Any]


class Registry:
    """Every served transform. A model without metadata, or metadata without a model, is an error.

    `versions` has the version of each package that was added to the built-in one, and `skills` the texts
    about the served transforms.
    """

    def __init__(self, packages: Iterable[str] = (BUILT_IN,)) -> None:
        self._entries: dict[str, Entry] = {}
        self._left_out: dict[str, set[str]] = {}
        self.versions: dict[str, str] = {}
        self.skills: list[Mapping[str, Any]] = []
        for package in packages:
            self._load(package)

    def _load(self, package: str) -> None:
        metadata = {entry["id"]: entry for entry in _metadata_files(package)}
        models, left_out = _models(package)
        if left_out:
            self._left_out |= {name: left_out for name in metadata.keys() - models.keys()}
            metadata = {name: metadata[name] for name in metadata.keys() & models.keys()}
        if metadata.keys() != models.keys():
            raise RuntimeError(
                f"{package}: metadata without a model: {sorted(metadata.keys() - models.keys())}; "
                f"models without metadata: {sorted(models.keys() - metadata.keys())}"
            )
        repeated = sorted(models.keys() & self._entries.keys())
        if repeated:
            raise RuntimeError(f"{package}: already served by another package: {repeated}")
        if package != BUILT_IN:
            self._name(package, models.keys())
        for name, model in models.items():
            self._entries[name] = Entry(model, metadata[name])
        self._add_skills(package)

    def _add_skills(self, package: str) -> None:
        """A text about a transform this server had to leave out stays out too."""
        for skill in skill_files(package):
            if any((skill["package"], skill["id"]) == (other["package"], other["id"]) for other in self.skills):
                raise RuntimeError(f"{package}: another package has the skill {skill['package']}/{skill['id']}")
            if not self._left_out.keys() & set(skill["transforms"]):
                self.skills.append(skill)

    def _name(self, package: str, added: Iterable[str]) -> None:
        """An added package says which prefix its transforms have, so that no id can pass for one of ours."""
        module = importlib.import_module(package)
        prefix, version = getattr(module, "PREFIX", None), getattr(module, "VERSION", None)
        if not (isinstance(prefix, str) and re.fullmatch(r"[a-z][a-z0-9]*_", prefix)):
            raise RuntimeError(f"{package}: PREFIX must be small letters or digits and then '_', got {prefix!r}")
        if not (isinstance(version, str) and version):
            raise RuntimeError(f"{package}: VERSION must be the version of the package, got {version!r}")
        without = sorted(name for name in added if not name.startswith(prefix))
        if without:
            raise RuntimeError(f"{package}: transforms without the prefix {prefix!r}: {without}")
        taken = sorted(name for name in self._entries.keys() | self._left_out.keys() if name.startswith(prefix))
        if taken:
            raise RuntimeError(f"{package}: another package has transforms with the prefix {prefix!r}: {taken}")
        self.versions[package] = version

    def get(self, transform: str) -> Entry:
        try:
            return self._entries[transform]
        except KeyError:
            if transform in self._left_out:
                raise UnknownTransform(
                    f"'{transform}' needs libraries this server does not have: "
                    f"{sorted(self._left_out[transform])}. The package's `portfolio` extra has them"
                ) from None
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


def _models(package: str) -> tuple[dict[str, Model], set[str]]:
    """The models by id, and the optional libraries that some modules could not find."""
    models, absent = {}, set()
    root = importlib.import_module(f"{package}.models")
    for info in pkgutil.walk_packages(root.__path__, prefix=f"{root.__name__}."):
        try:
            module = importlib.import_module(info.name)
        except ModuleNotFoundError as error:
            if error.name not in OPTIONAL:
                raise
            absent.add(error.name)
            continue
        for value in vars(module).values():
            own = isinstance(value, type) and issubclass(value, Model) and value.__module__ == info.name
            if own and not inspect.isabstract(value):
                models[value.id] = value()
    return models, absent
