"""The texts that tell an agent, or a person, when and how to use a transform."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from importlib import resources
from typing import Any

NAME = re.compile(r"[a-z][a-z0-9_]*")
FILE = re.compile(r"Related transforms: (\[.*\])\nTags: (\[.*\])\n\n(\S.*)", re.DOTALL)
FENCED = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)


def skill_files(package: str) -> Iterable[Mapping[str, Any]]:
    """One section per file: `skills/<engine package>/<section>.md`."""
    root = resources.files(package) / "skills"
    if not root.is_dir():
        return
    for folder in sorted(root.iterdir(), key=lambda item: item.name):
        for file in sorted(folder.iterdir(), key=lambda item: item.name) if folder.is_dir() else ():
            if file.name.endswith(".md"):
                yield _read(folder.name, file.name.removesuffix(".md"), file.read_text(encoding="utf-8"))


def _read(package: str, name: str, content: str) -> Mapping[str, Any]:
    where = f"skills/{package}/{name}.md"
    if not (NAME.fullmatch(package) and NAME.fullmatch(name)):
        raise RuntimeError(f"{where}: use small letters, digits and '_' in both names")
    parts = FILE.fullmatch(content)
    if not parts:
        raise RuntimeError(f"{where}: must start with 'Related transforms: [...]' and 'Tags: [...]', then a blank line")
    transforms, tags = _names(where, parts[1]), _names(where, parts[2])
    if not transforms:
        raise RuntimeError(f"{where}: name at least one related transform")
    text = parts[3].strip()
    if re.search(r"^#{1,2}\s", FENCED.sub("", text), re.MULTILINE):
        raise RuntimeError(f"{where}: is one section, so its own headings start at ###")
    return {"package": package, "id": name, "transforms": sorted(transforms), "tags": tags, "text": text}


def _names(where: str, written: str) -> list[str]:
    try:
        names = json.loads(written)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{where}: {written} is not a JSON list: {error}") from None
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise RuntimeError(f"{where}: {written} must hold only names")
    if len({name.casefold() for name in names}) != len(names):
        raise RuntimeError(f"{where}: {written} has a name twice")
    return names
