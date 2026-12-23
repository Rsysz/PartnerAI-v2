"""The whole program as it runs on the PC: Electron, Python and the real character. Only the
models are stand-ins. desktop/tests/scenarios.cjs says what happens."""

import json
import math
import os
import shutil
import subprocess
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from partnerai.spine.build import digest, read, write
from partnerai.spine.library import Library
from partnerai.spine.review import review
from tests import character, fake_llama, fake_speech

pytestmark = [pytest.mark.integration, character.needed]
ROOT = Path(__file__).parent.parent
RUNS = {
    "look": ["look"],
    "crash": ["crash"],
    "question": ["question"],
    "mouse": ["mouse", "next"],
    "voice": ["voice"],
    "picture": ["picture", "album"],
    "publish": ["publish"],
    "talk": ["talk"],
    "walk": ["walk"],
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
def runs(request, folder, library):
    """Only those that somebody asks for."""
    chosen = [
        i.callspec.params.get("name") for i in request.session.items if hasattr(i, "callspec")
    ]

    def run(name):
        data = folder / name
        data.mkdir()
        shutil.copytree(library.folder, data / "library")
        shutil.copyfile(folder / "versions.json", data / "versions.json")
        (data / "model.gguf").write_bytes(b"")
        (data / "voice").mkdir()
        (data / "voice/her.voice.gguf").write_bytes(b"")
        words(data / "said.wav")
        model = (data / "model.gguf").as_posix()
        settings = {
            "llama_server": fake_llama.command(data).as_posix(),
            "chat_model": model,
            "vision_projector": model,
            "speech": fake_speech.command(data).as_posix(),
        }
        write(data / "desktop.json", {"speakAloud": name == "voice"})
        if name == "question":  # without MUSE there is nobody to share a record with
            remote = data / "remote.git"
            subprocess.run(["git", "init", "--quiet", "--bare", remote], check=True)
            settings["relay"] = remote.as_posix()
        lines = [f"{key} = {json.dumps(value)}\n" for key, value in settings.items()]
        (data / "config.toml").write_text("".join(lines), encoding="utf-8")
        return [_drive(scenario, data) for scenario in RUNS[name]]

    with ThreadPoolExecutor(AT_ONCE) as pool:
        yield {name: pool.submit(run, name) for name in RUNS if name in chosen}


def words(file: Path) -> None:
    """Something like a voice, with a pause before and after it."""
    rate = 16_000
    sound = array("h", bytes(2 * rate * 5))
    for i in range(rate // 2, 2 * rate):
        syllable = max(0.0, math.sin(math.tau * 4 * i / rate))
        tone = sum(math.sin(math.tau * 150 * k * i / rate) / k for k in range(1, 12))
        sound[i] = round(9000 * syllable * tone)
    with wave.open(str(file), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(sound.tobytes())


def _electron(script: str, *words: str | Path) -> subprocess.CompletedProcess[bytes]:
    package = ROOT / "node_modules/electron"
    electron = package / "dist" / (package / "path.txt").read_text(encoding="utf-8").strip()
    env = {k: v for k, v in os.environ.items() if k != "ELECTRON_RUN_AS_NODE"}
    command = [electron, ROOT / "desktop/tests" / script, *words]
    return subprocess.run(command, env=env, capture_output=True)


def _drive(scenario: str, data: Path) -> tuple[int, str]:
    done = _electron("drive.cjs", scenario, data)
    log = data / "logs/desktop.log"
    text = log.read_text(encoding="utf-8") if log.exists() else ""
    return done.returncode, done.stderr.decode("utf-8", "replace") + text


@pytest.mark.parametrize("name", RUNS)
def test_the_real_program(runs, name):
    for code, text in runs[name].result():
        assert code == 0, text
        assert "page:" not in text and "unreadable" not in text, text


def test_every_gesture_can_be_tried_by_hand(folder, library):
    names = {"animations": {"wave": "揮手"}, "emotions": {}, "outfits": {}}
    own = folder / "trial"
    own.mkdir()
    done = _electron("trial.cjs", library.folder, library.versions()[0], own, json.dumps(names))
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")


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
