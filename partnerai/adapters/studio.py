"""B5 · The door between her and the program that makes characters, and what stands behind it.

A named pipe that exists while she runs. The program asks one word per line and gets one back. If
there is no pipe, nobody else needs the graphics card.
"""

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from io import FileIO
from pathlib import Path

from ..core.card import Loan
from ..core.models import Models
from .comfy import Comfy

log = logging.getLogger(__name__)

ASK = 0.5
WANT, FREE = b"want", b"free"


def door(folder: Path) -> str:
    """Every folder of data has a name of its own, so a test never meets the real one."""
    digest = hashlib.sha256(str(folder.resolve()).lower().encode()).hexdigest()
    return rf"\\.\pipe\partnerai-{digest[:16]}"


# ── Her side ──


async def lend(models: Models, name: str) -> None:
    """Until it is cancelled."""
    loop = asyncio.get_running_loop()
    assert isinstance(loop, asyncio.ProactorEventLoop)
    talks: set[asyncio.Task[None]] = set()

    def meet(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        talk = asyncio.create_task(serve(Loan(models), reader, writer))
        talks.add(talk)
        talk.add_done_callback(talks.discard)

    def protocol() -> asyncio.StreamReaderProtocol:
        return asyncio.StreamReaderProtocol(asyncio.StreamReader(), meet)

    [server] = await loop.start_serving_pipe(protocol, name)
    try:
        await asyncio.Event().wait()
    finally:
        server.close()
        for talk in talks:
            talk.cancel()
        await asyncio.gather(*talks, return_exceptions=True)


async def serve(loan: Loan, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while line := await reader.readline():
            if line.strip() == WANT:
                answer: str = await loan.want()
            else:
                await loan.free()
                answer = "ok"
            writer.write(f"{answer}\n".encode())
            await writer.drain()
    except OSError:
        log.info("the program that makes characters is gone")
    finally:
        writer.close()
        await loan.free()
        with suppress(OSError):
            await writer.wait_closed()


# ── The other side ──


class Borrowed:
    """The graphics card for the program outside. She may start or end at any moment."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._line: FileIO | None = None
        self._mine = False

    def take(self, go_on: Callable[[], None]) -> None:
        """Wait for it. `go_on` raises when the waiting shall end."""
        while (answer := self._ask()) != "go":
            if answer == "give":  # granted and called back between two questions
                self.give()
            go_on()
            time.sleep(ASK)
        self._mine = True

    def wanted(self) -> bool:
        """She needs it now. Only what holds the card can be in her way."""
        return self._mine and self._ask() != "go"

    def give(self) -> None:
        self._mine = False
        line, self._line = self._line, None
        if line:
            with suppress(OSError), line:
                line.write(FREE + b"\n")
                line.readline()

    def _ask(self) -> str:
        for _ in range(2):  # the old line may be broken because she has started again
            try:
                if self._line is None:
                    self._line = FileIO(self._name, "r+")
                self._line.write(WANT + b"\n")
                if answer := self._line.readline():
                    return answer.decode().strip()
            except FileNotFoundError:
                return "go"
            except OSError:  # she just closed it, or somebody else stands in the door
                time.sleep(0.05)
            if self._line:
                self._line.close()
                self._line = None
        return "wait"


class Studio:
    """The card together with ComfyUI, which only runs while the card is ours: ending it is the
    only way to stop See-through at once, and nothing of it stays on the card."""

    def __init__(self, card: Borrowed, comfy: Comfy) -> None:
        self._card = card
        self._comfy = comfy
        self.wanted = card.wanted

    @contextmanager
    def open(self, go_on: Callable[[], None]) -> Iterator[None]:
        try:
            self._card.take(go_on)
            with self._comfy:
                yield
        finally:
            self._card.give()
