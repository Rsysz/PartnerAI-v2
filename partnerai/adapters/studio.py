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

ASK_EVERY_S = 0.5
WANT, FREE = b"want", b"free"


def door(folder: Path) -> str:
    digest = hashlib.sha256(str(folder.resolve()).lower().encode()).hexdigest()
    return rf"\\.\pipe\partnerai-{digest[:16]}"


async def lend(models: Models, name: str) -> None:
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


class Borrowed:
    def __init__(self, name: str) -> None:
        self._name = name
        self._line: FileIO | None = None
        self._mine = False

    def take(self, go_on: Callable[[], None]) -> None:
        while (answer := self._ask()) != "go":
            if answer == "give":
                self.give()
            go_on()
            time.sleep(ASK_EVERY_S)
        self._mine = True

    def wanted(self) -> bool:
        return self._mine and self._ask() != "go"

    def give(self) -> None:
        self._mine = False
        line, self._line = self._line, None
        if line:
            with suppress(OSError), line:
                line.write(FREE + b"\n")
                line.readline()

    def _ask(self) -> str:
        for _ in range(2):
            try:
                if self._line is None:
                    self._line = FileIO(self._name, "r+")
                self._line.write(WANT + b"\n")
                if answer := self._line.readline():
                    return answer.decode().strip()
            except FileNotFoundError:
                return "go"
            except OSError:
                time.sleep(0.05)
            if self._line:
                self._line.close()
                self._line = None
        return "wait"


class Studio:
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
