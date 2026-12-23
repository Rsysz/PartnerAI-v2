"""Run the character queue in its own process, with its own standard streams."""

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from pathlib import Path

from ..core.tasks import Refused
from ..skills.making import Made, MakeOutput
from .process import HIDDEN
from .windows import end_all, end_with_us

BUSY_EXIT = 3


class Workshop:
    def __init__(self, project: Path, folder: Path) -> None:
        self._project, self._folder = project, folder.resolve()

    async def make(self, batch: str, tell: Callable[[str], None]) -> list[Made]:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "partnerai.spine", "--data", str(self._folder), "run", "--report",
            cwd=self._project,
            creationflags=HIDDEN | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PARTNERAI_BATCH": batch},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # fmt: skip
        assert child.stdin and child.stdout and child.stderr
        try:
            job = end_with_us(child.pid)
        except OSError:
            with suppress(ProcessLookupError):
                child.kill()
            await child.communicate()
            raise
        errors = asyncio.create_task(_tail(child.stderr))
        try:
            made = None
            async for line in _lines(child.stdout):
                message = json.loads(line)
                if "note" in message:
                    tell(message["note"])
                else:
                    made = MakeOutput.model_validate(message).made
                    child.stdin.close()  # release its listener before Python shuts down
            code = await child.wait()
            if code == BUSY_EXIT:
                raise Refused("already_making")
            if made is None or code:
                raise RuntimeError(f"character maker exited with {code}: {await errors}")
            return made
        finally:
            child.stdin.close()
            try:
                with suppress(TimeoutError):
                    async with asyncio.timeout(3):
                        await child.wait()
            finally:
                end_all(job)
                await child.stdout.read()
                await child.wait()
                await errors


async def _lines(stream: asyncio.StreamReader) -> AsyncIterator[bytes]:
    """The list of finished jobs may be longer than StreamReader's line limit."""
    pending = bytearray()
    while chunk := await stream.read(65536):
        parts = chunk.split(b"\n")
        for part in parts[:-1]:
            pending.extend(part)
            yield bytes(pending)
            pending.clear()
        pending.extend(parts[-1])


async def _tail(stream: asyncio.StreamReader) -> str:
    last = b""
    while chunk := await stream.read(65536):
        last = (last + chunk)[-8192:]
    return "\n".join(last.decode("utf-8", "replace").splitlines()[-8:])
