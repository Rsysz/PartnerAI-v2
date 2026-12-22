"""One speech worker per model, speaking JSON Lines over its pipes."""

import asyncio
import base64
import json
import logging
import math
import os
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from ..core.speech import HEAR, SAMPLE, SPEAK, Sound
from .process import HIDDEN, run
from .windows import end_all, end_with_us

log = logging.getLogger(__name__)

TRIES = 3

Message = dict[str, Any]


@dataclass(frozen=True)
class Limits:
    """Seconds to start, between answers and to leave."""

    start: float = 120
    answer: float = 60
    stop: float = 3


def _object(line: bytes) -> Message:
    try:
        message = json.loads(line)
    except ValueError:
        raise OSError("speech did not write JSON") from None
    if not isinstance(message, dict):
        raise OSError("speech did not write a JSON object")
    return message


def _file(models: Message, name: str) -> Path:
    """A name on the worker's command line could start a download."""
    for model in models["models"]:
        if model["name"] == name:
            files = sorted(model["files"], key=lambda f: f["type"] != model["type"])
            for file in files:
                path = Path(file["path"])
                if file["fetched"] and path.is_file():
                    return path.absolute()
            raise FileNotFoundError(f"no local file for {Path(name).name}")
    raise FileNotFoundError(f"unknown speech model {Path(name).name}")


def _problem(message: Message) -> OSError:
    """The worker's explanation may quote the sentence."""
    error = message.get("error") or {}
    parts = ("speech", message["type"], error.get("code"), error.get("option"))
    return OSError(" ".join(part for part in parts if part))


def _chunks(sound: Sound) -> Iterator[Message]:
    size = 5 * sound.rate * SAMPLE
    for seq, start in enumerate(range(0, len(sound.pcm), size)):
        pcm = base64.b64encode(sound.pcm[start : start + size]).decode("ascii")
        yield {"type": "chunk", "seq": seq, "pcm": pcm}


@dataclass
class _Answer:
    """All the lines for one id. Even a progress report buys another minute."""

    lines: asyncio.Queue[Message | None] = field(default_factory=asyncio.Queue)
    pcm: bytearray = field(default_factory=bytearray)

    async def wait(self, limit: float) -> Message:
        while True:
            async with asyncio.timeout(limit):
                reply = await self.lines.get()
            if reply is None:
                raise OSError("speech worker ended")
            match reply["type"]:
                case "chunk":
                    self.pcm.extend(base64.b64decode(reply["pcm"], validate=True))
                case "end":
                    return reply
                case "error" | "cancelled":
                    raise _problem(reply)


class _Worker:
    name: str
    slots = 1
    keep = timedelta(minutes=10)
    _voice: Path | None = None

    def __init__(self, program: Path, model: str, *, limits: Limits = Limits()) -> None:
        self._program = program
        self._model = model
        self._limits = limits
        self._process: asyncio.subprocess.Process | None = None
        self._job: object = None
        self._reader: asyncio.Task[None] | None = None
        self._waiting: dict[str, _Answer] = {}
        self._number = 0
        self._rate = 0

    @property
    def alive(self) -> bool:
        return (
            self._process is not None
            and self._process.returncode is None
            and self._reader is not None
            and not self._reader.done()
        )

    async def load(self) -> None:
        clock = asyncio.get_running_loop().time
        began = clock()
        try:
            async with asyncio.timeout(self._limits.start):
                await self.unload()  # the last worker may have crashed
                await self._start()
        except TimeoutError:
            self._end()
            await self.unload()
            raise TimeoutError("speech timed out before ready") from None
        except BaseException:
            await self.unload()
            raise
        log.info("%s model ready after %.1f s", self.name, clock() - began)

    async def _start(self) -> None:
        for file in (self._program, self._voice):
            if file is not None and not file.is_file():
                raise FileNotFoundError(file.name)
        listing = await run([str(self._program), "models", "--json"], limit=self._limits.start)
        if listing.code:
            raise OSError(f"speech models ended with {listing.code}")
        model = _file(_object(listing.out), self._model)
        options = ("--device", "cpu")
        env = os.environ.copy()
        if self._voice:
            options = ("--add-voice", f"her={self._voice}")
            env["GGML_VK_DISABLE_COOPMAT2"] = "1"  # saves GPU memory
        self._process = await asyncio.create_subprocess_exec(
            str(self._program), "worker", str(model), *options,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=32 * 1024 * 1024,  # a whole sentence can arrive on one line
            creationflags=HIDDEN,
        )  # fmt: skip
        if os.name == "nt":
            self._job = end_with_us(self._process.pid)
        output = self._process.stdout
        assert output is not None
        line = await output.readline()
        if not line:
            raise OSError("speech worker ended before ready")
        ready = _object(line)
        if ready.get("type") == "fatal":
            raise _problem(ready)
        if ready.get("type") != "ready":
            raise OSError("speech worker did not start with ready")
        if ready.get("protocol") != 4:
            raise OSError(f"speech protocol {ready.get('protocol')}, expected 4")
        if self._voice:
            rate = (ready.get("model") or {}).get("sample_rate")
            if not isinstance(rate, int) or rate <= 0:
                raise OSError("speech worker gave no sample rate")
            self._rate = rate
        self._reader = asyncio.create_task(self._read(output))

    async def unload(self) -> None:
        process = self._process
        if process is None:
            return
        assert process.stdin is not None
        process.stdin.close()
        with suppress(TimeoutError):
            async with asyncio.timeout(self._limits.stop):
                await process.wait()
        self._end()
        await process.wait()
        if self._reader:
            await self._reader
        self._process = self._reader = None

    def _end(self) -> None:
        if self._process and self._process.returncode is None:
            with suppress(ProcessLookupError):
                self._process.kill()
        end_all(self._job)
        self._job = None

    async def _read(self, output: asyncio.StreamReader) -> None:
        try:
            while line := await output.readline():
                message = _object(line)
                key = message.get("id")
                if isinstance(key, str) and key in self._waiting:
                    self._waiting[key].lines.put_nowait(message)
        except (OSError, ValueError):
            self._end()
        finally:
            for answer in self._waiting.values():
                answer.lines.put_nowait(None)

    async def _request(self, request: Message, sound: Sound | None = None) -> tuple[Message, bytes]:
        if not self.alive:
            raise OSError("speech worker is gone")
        assert self._process and self._process.stdin
        writer = self._process.stdin
        self._number += 1
        key = str(self._number)
        answer = self._waiting[key] = _Answer()

        def send(message: Message) -> None:
            line = json.dumps({"id": key, **message}, ensure_ascii=False)
            writer.write(line.encode() + b"\n")

        clock = asyncio.get_running_loop().time
        began = clock()
        try:
            async with asyncio.timeout(self._limits.answer):
                if sound:
                    for chunk in _chunks(sound):
                        send(chunk)
                        await writer.drain()
                send(request)
                await writer.drain()
            end = await answer.wait(self._limits.answer)
            return end, bytes(answer.pcm)
        except asyncio.CancelledError:
            with suppress(OSError):
                send({"type": "cancel"})
            raise
        except TimeoutError:
            self._end()
            await self.unload()
            raise TimeoutError("speech worker stopped answering") from None
        except (KeyError, TypeError, ValueError):
            raise OSError("invalid speech reply") from None
        finally:
            del self._waiting[key]
            seconds = sound.seconds if sound else len(answer.pcm) / SAMPLE / self._rate
            log.info("%s model: %.2f s, %.2f s of sound", self.name, clock() - began, seconds)


def _whole(sound: Sound) -> bool:
    """The model sometimes stops in the middle of a word. Then the last 50 ms are nearly as loud
    as the loudest, less than 35 dB below them (v1)."""
    samples, step = memoryview(sound.pcm).cast("h"), sound.rate // 20
    parts = [samples[end - step : end] for end in range(len(samples), step - 1, -step)]
    powers = [math.sumprod(part, part) for part in parts]
    return sound.seconds > 0.3 and powers[0] < max(powers) * 10**-3.5


class Voice(_Worker):
    name = "voice"
    abilities = frozenset({SPEAK.name})

    def __init__(
        self, program: Path, model: str, voice: Path, *, memory: int, limits: Limits = Limits()
    ) -> None:
        super().__init__(program, model, limits=limits)
        self.memory = memory
        self._voice = voice

    async def say(self, text: str, style: str, seed: int) -> Sound:
        request: Message = {"type": "synthesize", "text": text, "voice": "her"}
        if style:
            request["instructions"] = style
        for again in range(TRIES):
            _, pcm = await self._request({**request, "seed": seed + again})
            if len(pcm) % SAMPLE:
                break
            if _whole(sound := Sound(pcm, self._rate)):
                return sound
        raise OSError("speech worker gave no usable sound")


class Hearing(_Worker):
    name = "ears"
    abilities = frozenset({HEAR.name})
    memory = 0

    async def hear(self, sound: Sound, names: Sequence[str]) -> str:
        request = {"type": "transcribe", "sample_rate": sound.rate, "language": "zh"}
        if names:
            request["prompt"] = "、".join(names)
        reply, _ = await self._request(request, sound)
        text = reply.get("text")
        if not isinstance(text, str):
            raise OSError("speech worker gave no transcript")
        return text.strip()
