"""A company can serve its own package next to the built-in models."""

import json
import sys

import pytest

from epochscript_extension.registry import BUILT_IN, Registry

MODEL = """
from epochscript_extension.model import Model

class Added(Model):
    id = "{id}"

    def execute(self, inputs, options):
        raise NotImplementedError
"""


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Writes a package with one transform and says how to load it."""

    def write(name, transform, settings):
        folder = tmp_path / name
        (folder / "models").mkdir(parents=True)
        (folder / "metadata").mkdir()
        (folder / "__init__.py").write_text(settings)
        (folder / "models" / "__init__.py").write_text("")
        (folder / "models" / "added.py").write_text(MODEL.format(id=transform))
        (folder / "metadata" / f"{transform}.json").write_text(json.dumps({"id": transform}))
        return name

    monkeypatch.syspath_prepend(tmp_path)
    yield write
    for name in [name for name in sys.modules if name.split(".")[0] in {"acme", "other"}]:
        del sys.modules[name]


ACME = 'PREFIX = "acme_"\nVERSION = "2.1"\n'


def test_an_added_package_is_served_with_its_version(package):
    registry = Registry((BUILT_IN, package("acme", "acme_signal", ACME)))
    assert registry.get("acme_signal").metadata == {"id": "acme_signal"}
    assert registry.get("adf")
    assert registry.versions == {"acme": "2.1"}


@pytest.mark.parametrize(
    ("transform", "settings", "message"),
    [
        ("acme_signal", "", "PREFIX must be"),
        ("acme_signal", 'PREFIX = "acme"\nVERSION = "1"', "PREFIX must be"),
        ("acme_signal", 'PREFIX = "acme_"', "VERSION must be"),
        ("signal", ACME, r"without the prefix 'acme_': \['signal'\]"),
        ("adf", 'PREFIX = "adf_"\nVERSION = "1"', r"already served by another package: \['adf'\]"),
        ("ml_signal", 'PREFIX = "ml_"\nVERSION = "1"', "another package has transforms with the prefix 'ml_'"),
    ],
)
def test_a_package_that_could_be_mistaken_for_ours_is_refused(package, transform, settings, message):
    with pytest.raises(RuntimeError, match=message):
        Registry((BUILT_IN, package("acme", transform, settings)))


def test_two_added_packages_cannot_share_a_prefix(package):
    packages = package("acme", "acme_signal", ACME), package("other", "acme_trend", ACME)
    with pytest.raises(RuntimeError, match="other: another package has transforms with the prefix 'acme_'"):
        Registry((BUILT_IN, *packages))
