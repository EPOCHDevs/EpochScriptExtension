"""The texts for agents: which files are accepted, and what the server says about them."""

import json
import sys

import pytest

from epochscript_extension.__main__ import main
from epochscript_extension.registry import BUILT_IN, Registry
from epochscript_extension.service import Service
from epochscript_extension.skills import skill_files

GOOD = 'Related transforms: ["b","a"]\nTags: ["One tag"]\n\nWhat it is for.\n\n```epochscript\n# a comment\n```\n'


@pytest.fixture
def texts(tmp_path, monkeypatch):
    def write(content, folder="cards", name="section"):
        path = tmp_path / "acme" / "skills" / folder
        path.mkdir(parents=True)
        (tmp_path / "acme" / "__init__.py").write_text("")
        (path / f"{name}.md").write_text(content)
        return list(skill_files("acme"))

    monkeypatch.syspath_prepend(tmp_path)
    yield write
    sys.modules.pop("acme", None)


def test_a_text_is_one_section(texts):
    assert texts(GOOD) == [
        {
            "package": "cards",
            "id": "section",
            "transforms": ["a", "b"],
            "tags": ["One tag"],
            "text": "What it is for.\n\n```epochscript\n# a comment\n```",
        }
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("What it is for.", "must start with"),
        (GOOD.replace("\n\nWhat", "\nWhat"), "must start with"),
        (GOOD.replace('["b","a"]', "[b]"), "is not a JSON list"),
        (GOOD.replace('["b","a"]', "[]"), "at least one related transform"),
        (GOOD.replace('["b","a"]', '["a",""]'), "must hold only names"),
        (GOOD.replace('"One tag"', '"One tag","one TAG"'), "has a name twice"),
        (GOOD + "\n## Another\n", "its own headings start at ###"),
    ],
)
def test_a_text_an_engine_could_not_place_is_refused(texts, content, message):
    with pytest.raises(RuntimeError, match=message):
        texts(content)


def test_names_an_engine_could_not_use_are_refused(texts):
    with pytest.raises(RuntimeError, match="use small letters"):
        texts(GOOD, name="Two words")


def test_the_server_sends_the_texts_of_the_transforms_it_serves(tmp_path):
    registry = Registry()
    served = {entry["id"] for entry in registry.metadata()}
    sent = Service(registry, tmp_path).metadata()["skills"]
    assert {"asymmetric_garch", "forecast_several_series_together", "kpss_with_adf"} <= {s["id"] for s in sent}
    for skill in sent:
        assert set(skill["transforms"]) <= served, skill["id"]


def test_each_text_keeps_its_prose_in_one_tagged_block_before_the_example():
    sent = list(skill_files("epochscript_extension"))
    assert sent
    for skill in sent:
        lines = skill["text"].splitlines()
        assert lines[0] == "<text>", skill["id"]
        end = lines.index("</text>")
        assert [lines.count(tag) for tag in ("<text>", "</text>")] == [1, 1], skill["id"]
        assert any(line.strip() for line in lines[1:end]), skill["id"]
        assert not any(line.startswith("```") for line in lines[1:end]), skill["id"]
        after = [line for line in lines[end + 1 :] if line.strip()]
        assert after[0] == "```epochscript", skill["id"]
        assert after[-1] == "```", skill["id"]


def test_each_text_opens_with_a_goal_and_terms_that_fit_the_list_the_agent_chooses_from():
    # The agent's list shows a text's name beside its goal, and its tags. It chooses what to read by them.
    for skill in skill_files("epochscript_extension"):
        _, goal, gap = skill["text"].splitlines()[:3]
        assert goal.strip() and not gap.strip() and len(goal) <= 90, skill["id"]
        assert skill["tags"] and all(len(tag) <= 40 for tag in skill["tags"]), skill["id"]


def test_the_metadata_command_prints_what_the_server_answers(capsys, tmp_path):
    assert main(["metadata"]) == 0
    assert json.loads(capsys.readouterr().out) == Service(Registry(), tmp_path).metadata()


def test_two_packages_cannot_have_the_same_text(monkeypatch):
    import epochscript_extension.registry as module

    kept = module.skill_files
    monkeypatch.setattr(module, "skill_files", lambda package: [*kept(package), *kept(package)])
    with pytest.raises(RuntimeError, match="another package has the skill cointegration_tests/kpss_with_adf"):
        Registry((BUILT_IN,))
