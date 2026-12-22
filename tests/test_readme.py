"""The examples in the documents work, and their links lead somewhere."""

import re
import tomllib
from pathlib import Path

import pytest

from partnerai.app import Config
from partnerai.core.contracts import CharacterCue, ObservationPlan, TaskRequest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
WALKTHROUGHS = (ROOT / "docs/diagrams/flows.mjs").read_text(encoding="utf-8")


def blocks(language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.+?)\n```", README, re.DOTALL)


def test_the_messages_are_valid():
    kinds = (TaskRequest, ObservationPlan, CharacterCue)
    for kind, example in zip(kinds, blocks("json"), strict=True):
        assert kind.model_validate_json(example).type == kind.__name__


def test_the_settings_are_valid():
    (example,) = blocks("toml")
    config = Config.model_validate(tomllib.loads(example))
    assert config.port == Config().port, "the comment tells the user to enter it on the Mac"


@pytest.mark.parametrize("name", ["README.md", "docs/modules.md"])
def test_every_link_leads_somewhere(name):
    page = ROOT / name
    text = page.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith("https://"):
            continue
        path, _, place = target.partition("#")
        found = (page.parent / path).resolve() if path else page
        assert found.exists() and found.is_relative_to(ROOT), target
        if place and found.suffix == ".md":
            assert re.search(rf"(?m)^#+ {re.escape(place)}$", found.read_text("utf-8")), target
        elif place and found.suffix == ".html":
            assert f"\n  {place}: [" in WALKTHROUGHS, target
