"""One llama-server process with one model. The settings are those that v1 measured on this PC."""

import asyncio
import json
import logging
import os
import secrets
import socket
import time
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

from ..core.models import Ability
from .process import HIDDEN
from .windows import end_with_us

log = logging.getLogger(__name__)

CONTEXT = 12288
START_LIMIT = 120
FIRST_WORD_LIMIT = 180
# Without DRY the model repeats its own earlier sentences (measured in v1 on 16 December 2026).
DRY = {
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 3,
    "dry_penalty_last_n": CONTEXT,
}
# Saves about 200 MB, which decides whether pictures and speech fit together (v1).
LEAN = ("-ub", "256", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on")

Message = dict[str, Any]


def form(**fields: Any) -> dict[str, Any]:
    """The schema of one object. The model writes the fields in this order."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": fields,
        "required": list(fields),
    }


class LlamaServer:
    def __init__(
        self,
        program: Path,
        model: Path,
        *,
        projector: Path | None = None,
        memory: int,
        keep: timedelta = timedelta(minutes=10),
    ) -> None:
        """`projector` adds the ability to read pictures. `memory` is what it takes in MiB."""
        self.name = "vision" if projector else "chat"
        self.abilities = frozenset({"chat", "vision"} if projector else {"chat"})
        self.memory = memory
        self.slots = 2 if projector else 3
        self.keep = keep
        self._program = program
        self._model = model
        self._projector = projector
        self._process: asyncio.subprocess.Process | None = None
        self._job: object = None
        self._port = 0
        self._key = secrets.token_hex(16)

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def load(self) -> None:
        for file in filter(None, (self._program, self._model, self._projector)):
            if not file.exists():
                raise FileNotFoundError(file)
        with socket.socket() as probe:  # a fresh port never meets a server that is still closing
            probe.bind(("127.0.0.1", 0))
            self._port = probe.getsockname()[1]
        began = time.monotonic()
        self._process = await asyncio.create_subprocess_exec(
            str(self._program), "-m", str(self._model),
            "--host", "127.0.0.1", "--port", str(self._port),
            "-ngl", "99", "-c", str(CONTEXT), "-np", str(self.slots), "-kvu", "--jinja",
            *self._eyes(),
            env={**os.environ, "LLAMA_API_KEY": self._key},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=HIDDEN,
        )  # fmt: skip
        if os.name == "nt":
            self._job = end_with_us(self._process.pid)
        async with asyncio.timeout(START_LIMIT):
            while not await self._healthy():
                if not self.alive:
                    raise RuntimeError(f"llama-server ended with {self._process.returncode}")
                await asyncio.sleep(0.2)
        log.info("%s model ready after %.1f s", self.name, time.monotonic() - began)

    async def unload(self) -> None:
        if self._process:
            if self.alive:
                self._process.kill()
            await self._process.wait()
            self._process = None

    async def write(
        self,
        messages: Sequence[Message],
        *,
        schema: dict[str, Any] | None = None,
        on_text: Callable[[str], None] = lambda text: None,
        **options: Any,
    ) -> str:
        """The whole answer. `on_text` gets everything so far while it grows."""
        body: dict[str, Any] = {
            "messages": list(messages),
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
            **options,
        }
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        began, text, done = time.monotonic(), "", False
        timings: dict[str, Any] = {}
        async for line in self._post("/v1/chat/completions", body):
            if line == b"data: [DONE]":
                done = True
            elif line.startswith(b"data:"):
                part = json.loads(line[5:])
                timings = part.get("timings") or timings
                more = "".join(c["delta"].get("content") or "" for c in part.get("choices", []))
                if more:
                    text += more
                    on_text(text)
        if not done:  # half a sentence is not an answer
            raise ConnectionError("the model stopped in the middle")
        log.info(
            "%s model: %.2f s, read %s, cached %s, wrote %s",
            self.name, time.monotonic() - began,
            timings.get("prompt_n"), timings.get("cache_n"), timings.get("predicted_n"),
        )  # fmt: skip
        return text

    # ── HTTP, just enough for a server on this PC ──

    async def _healthy(self) -> bool:
        try:
            async for _ in self._request("GET", "/health", b""):
                pass
        except OSError:
            return False
        return True

    async def _post(self, path: str, body: dict[str, Any]) -> AsyncIterator[bytes]:
        """The answer line by line. Leaving early closes the connection, which stops the model."""
        rest = b""
        async for data in self._request("POST", path, json.dumps(body).encode()):
            *lines, rest = (rest + data).split(b"\n")
            for line in lines:
                if line := line.strip():
                    yield line
        if rest.strip():
            yield rest.strip()

    async def _request(self, method: str, path: str, data: bytes) -> AsyncIterator[bytes]:
        reader, writer = await asyncio.open_connection("127.0.0.1", self._port)
        try:
            writer.write(
                f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                f"Authorization: Bearer {self._key}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(data)}\r\n\r\n".encode()
                + data
            )
            async with asyncio.timeout(FIRST_WORD_LIMIT):
                await writer.drain()
                status = (await reader.readline()).split()
                headers = {}
                while (line := (await reader.readline()).strip()) != b"":
                    name, _, value = line.decode("latin-1").partition(":")
                    headers[name.lower()] = value.strip().lower()
            chunks = _body(reader, headers.get("transfer-encoding") == "chunked")
            if len(status) < 2 or status[1] != b"200":
                # The server can repeat part of the request in its explanation.
                if b"data:image/jpeg;base64," in data:
                    raise ConnectionError(f"the model rejected the picture: {status[1:2]}")
                problem = b"".join([part async for part in chunks])[:300]
                raise ConnectionError(f"{status[1:2]} {problem.decode('utf-8', 'replace')}")
            async for part in chunks:
                yield part
        except (asyncio.IncompleteReadError, ValueError) as err:
            raise ConnectionError(f"the connection broke: {err}") from err
        finally:
            writer.close()

    def _eyes(self) -> tuple[str, ...]:
        if self._projector is None:
            return ()
        return ("--mmproj", str(self._projector), "--image-max-tokens", "2048", *LEAN)


async def _body(reader: asyncio.StreamReader, chunked: bool) -> AsyncIterator[bytes]:
    if not chunked:
        while data := await reader.read(65536):
            yield data
        return
    while size := int((await reader.readline()).split(b";")[0], 16):
        yield await reader.readexactly(size)
        await reader.readline()


CHAT: Ability[LlamaServer] = Ability("chat")
VISION: Ability[LlamaServer] = Ability("vision")
