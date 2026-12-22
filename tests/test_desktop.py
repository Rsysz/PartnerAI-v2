"""The whole program as it runs on the PC: Electron, Python and the real character. Only the
language model is a stand-in. desktop/tests/scenarios.cjs says what happens."""

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from partnerai.spine.build import digest, read, write
from partnerai.spine.library import Library
from partnerai.spine.review import review
from tests import character
from tests.fake_llama import command

pytestmark = [pytest.mark.integration, character.needed]
ROOT = Path(__file__).parent.parent
RUNS = {
    "look": ["look"],
    "crash": ["crash"],
    "question": ["question"],
    "mouse": ["mouse", "next"],
    "publish": ["publish"],
    "talk": ["talk"],
}
"""What happens one after the other on the same data. The longest runs begin first."""
AT_ONCE = 3


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("desktop")


@pytest.fixture(scope="module")
def library(folder):
    """The character in use, a newer version that a person accepted, and a broken one."""
    library = Library(folder / "library")
    old, newer = library.add(character.SOURCE), library.add(character.SOURCE, ["wave"])
    changed = []
    for version in (old, newer):
        changed.append(review(library, version))
        library.decide(version, approved=True, note="", now=datetime.now(UTC))
        if version == old:
            library.publish(old)
    write(folder / "changed.json", {"old": changed[0], "newer": changed[1]})
    write(folder / "versions.json", {"old": old, "newer": newer, "broken": broken(library, old)})
    return library


def broken(library: Library, version: str) -> str:
    """Every hash is right, but the player cannot read the body."""
    copy = library.folder / "copy"
    shutil.copytree(library.folder / version, copy)
    skeleton, manifest = read(copy / "skeleton.json"), read(copy / "manifest.json")
    skeleton["skins"][0]["attachments"]["topwear"]["topwear"]["vertices"] = [99, 1]
    write(copy / "skeleton.json", skeleton)
    manifest["files"]["skeleton.json"] = digest(copy / "skeleton.json")
    write(copy / "manifest.json", manifest)
    name = digest(copy / "manifest.json")
    copy.rename(library.folder / name)
    return name


@pytest.fixture(scope="module")
def runs(folder, library):
    def run(name):
        data = folder / name
        data.mkdir()
        shutil.copytree(library.folder, data / "library")
        shutil.copyfile(folder / "versions.json", data / "versions.json")
        (data / "model.gguf").write_bytes(b"")
        program, model = command(data).as_posix(), (data / "model.gguf").as_posix()
        settings = {"llama_server": program, "chat_model": model, "vision_projector": model}
        if name == "question":  # without MUSE there is nobody to share a record with
            remote = data / "remote.git"
            subprocess.run(["git", "init", "--quiet", "--bare", remote], check=True)
            settings["relay"] = remote.as_posix()
        lines = [f"{key} = {json.dumps(value)}\n" for key, value in settings.items()]
        (data / "config.toml").write_text("".join(lines), encoding="utf-8")
        return [_drive(scenario, data) for scenario in RUNS[name]]

    with ThreadPoolExecutor(AT_ONCE) as pool:
        yield {name: pool.submit(run, name) for name in RUNS}


def _drive(scenario: str, data: Path) -> tuple[int, str]:
    package = ROOT / "node_modules/electron"
    electron = package / "dist" / (package / "path.txt").read_text(encoding="utf-8").strip()
    env = {k: v for k, v in os.environ.items() if k != "ELECTRON_RUN_AS_NODE"}
    script = ROOT / "desktop/tests/drive.cjs"
    done = subprocess.run([electron, script, scenario, data], env=env, capture_output=True)
    log = data / "logs/desktop.log"
    text = log.read_text(encoding="utf-8") if log.exists() else ""
    return done.returncode, done.stderr.decode("utf-8", "replace") + text


@pytest.mark.parametrize("name", RUNS)
def test_the_real_program(runs, name):
    for code, text in runs[name].result():
        assert code == 0, text
        assert "page:" not in text and "unreadable" not in text, text


def test_the_review_finds_the_one_gesture_that_changed(folder, library):
    changed = read(folder / "changed.json")
    assert changed["old"] == {}
    assert changed["newer"].keys() == {"wave", "wave+accessories+coat"}


def test_nothing_is_left_running(folder, runs):
    for run in runs.values():
        run.result()
    query = "Get-CimInstance Win32_Process | ForEach-Object CommandLine"
    done = subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True)
    left = [line for line in done.stdout.decode("mbcs").splitlines() if folder.name in line]
    assert left == []
