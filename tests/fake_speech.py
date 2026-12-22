"""A speech worker without models. It hums what she says and reads heard.txt for what he says.

!crash stops mid-request, !hang waits for a cancel and acknowledges it one request late,
!error quotes the text, !cancelled stops on its own, !broken writes garbage, !array writes [],
!empty gives no sound and !cut stops in the middle of a word with every seed below 3. For
hearing, put the word in heard.txt.

start.txt can ask for fatal, exit, old, broken or wait instead of a normal start,
24000 for another sample rate or stay to ignore the closing of the pipe.
expect.json, when present, checks the request apart from its id.
"""

import base64
import json
import math
import os
import re
import sys
import time
from array import array
from pathlib import Path

VOICE = "irodori-tts-v5-mf"
EARS = "qwen3-asr-0.6b"
RATE = 48000


def command(folder: Path) -> Path:
    """A program that takes the arguments of speech.exe."""
    for name in (f"{VOICE}-q8_0", f"{VOICE}-f16", f"{EARS}-f16"):
        (folder / f"{name}.gguf").touch()
    file = folder / "speech.cmd"
    file.write_text(f'@"{sys.executable}" -m tests.fake_speech "%~dp0." %*\n', encoding="mbcs")
    return file


def models(folder: Path) -> dict:
    def model(name, task):
        files = []
        for kind in ("f16", "q8_0"):
            path = folder / f"{name}-{kind}.gguf"
            files.append(
                {
                    "type": kind,
                    "file": path.name,
                    "path": str(path),
                    "fetched": path.is_file(),
                    "partial": 0,
                }
            )
        return {"name": name, "task": task, "type": "q8_0", "files": files}

    return {
        "version": "0.18.1",
        "directory": str(folder),
        "old": [],
        "models": [
            model(VOICE, "synthesis"),
            model(EARS, "recognition"),
            model("away", "synthesis"),
        ],
    }


def send(**message):
    sys.stdout.buffer.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
    sys.stdout.buffer.flush()


def fatal(option):
    send(type="fatal", error={"code": "invalid_argument", "option": option, "message": __file__})
    sys.exit(2)


def tone(text, seed, rate):
    letters = re.sub(r"\[[^]]*]", "", text)
    samples = round(rate * max(0.4, 0.12 * len(letters)))
    step = math.tau * 440 / rate
    cycle = array("h", (round(1600 * math.sin(step * i)) for i in range(rate // 40)))
    sound = (cycle * (samples // len(cycle) + 1))[:samples]
    if "!cut" not in text or seed >= 3:
        end = rate // 10
        sound[-end:] = array("h", bytes(2 * end))
    return sound


def speak(key, text, seed, rate):
    sound = tone(text, seed, rate)
    size = len(sound) // 3
    for seq, start in enumerate(range(0, len(sound), size)):
        pcm = base64.b64encode(sound[start : start + size]).decode("ascii")
        send(type="chunk", id=key, seq=seq, pcm=pcm)
        if "!crash" in text:
            sys.exit(3)
    send(type="end", id=key, seed=seed, samples=len(sound), stop="complete")


def check(model: Path, folder: Path, options: list[str]) -> bool:
    if not model.is_absolute() or model.parent != folder or not model.is_file():
        fatal("model")
    voice = model.name.startswith(VOICE)
    if voice:
        if len(options) != 2 or options[0] != "--add-voice" or not options[1].startswith("her="):
            fatal("voice")
        if not Path(options[1][4:]).is_file() or os.getenv("GGML_VK_DISABLE_COOPMAT2") != "1":
            fatal("voice")
    elif not model.name.startswith(EARS) or options != ["--device", "cpu"]:
        fatal("device")
    return voice


def worker(folder: Path, model: Path, options: list[str]) -> None:
    voice = check(model, folder, options)
    start = folder / "start.txt"
    mode = start.read_text(encoding="utf-8") if start.exists() else ""
    rate = 24000 if mode == "24000" else RATE
    if mode == "fatal":
        fatal("model")
    if mode == "exit":
        sys.exit(1)
    if mode == "broken":
        print("not JSON", flush=True)
    elif mode == "wait":
        (folder / "starting").touch()
    else:
        send(
            type="ready",
            protocol=3 if mode == "old" else 4,
            version="0.18.1",
            defaults={},
            model={"sample_rate": rate if voice else 16000, "file": model.name},
        )

    heard, expected = folder / "heard.txt", folder / "expect.json"
    chunks: dict[str, list[bytes]] = {}
    waiting = late = None
    for line in sys.stdin.buffer:
        request = json.loads(line)
        key = request.pop("id")
        assert isinstance(key, str) and key
        kind = request["type"]
        if kind == "cancel":
            chunks.pop(key, None)
            if key == waiting:
                waiting, late = None, key
            continue
        if kind == "chunk":
            parts = chunks.setdefault(key, [])
            assert not voice and request["seq"] == len(parts)
            pcm = base64.b64decode(request["pcm"], validate=True)
            assert 0 < len(pcm) <= 5 * 16000 * 2 and len(pcm) % 2 == 0
            parts.append(pcm)
            continue
        if late:
            assert late != key
            send(type="cancelled", id=late)
            late = None
        assert waiting is None
        if voice:
            assert kind == "synthesize" and request["voice"] == "her"
            assert isinstance(request["seed"], int) and request.get("instructions") != ""
            text = request["text"]
        else:
            assert kind == "transcribe" and request["sample_rate"] == 16000
            assert request["language"] == "zh" and request.get("prompt") != ""
            audio = b"".join(chunks.pop(key))
            text = heard.read_text(encoding="utf-8") if heard.exists() else "嗨，wave"
        if expected.exists():
            wanted = json.loads(expected.read_bytes())
            if not voice:
                assert audio == base64.b64decode(wanted.pop("pcm"))
            assert request == wanted

        if "!hang" in text:
            waiting = key
            (folder / "waiting").touch()
        elif "!error" in text:
            print(text, file=sys.stderr, flush=True)
            error = {"code": "out_of_range", "option": "text", "message": text}
            send(type="error", id=key, error=error)
        elif "!cancelled" in text:
            send(type="cancelled", id=key)
        elif "!broken" in text:
            print("not JSON", flush=True)
        elif "!array" in text:
            print("[]", flush=True)
        elif "!empty" in text:
            send(type="end", id=key, seed=0, samples=0, stop="complete")
        elif voice:
            speak(key, text, request["seed"], rate)
        else:
            send(type="progress", id=key, done=0.5)
            if "!crash" in text:
                sys.exit(3)
            send(type="end", id=key, text=text, stop="complete", languages=["zh"])
    if mode == "stay":
        time.sleep(5)
    (folder / "closed").touch()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    match sys.argv[2:]:
        case ["models", "--json"]:
            send(**models(folder))
        case ["worker", file, *options]:
            worker(folder, Path(file), options)
        case _:
            fatal("type")
