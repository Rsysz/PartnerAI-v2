"""The line to the desktop program: one JSON message per line on standard input and output."""

import asyncio
import logging
import queue
import threading
from collections.abc import AsyncIterator
from typing import BinaryIO

from pydantic import ValidationError

from ..core.contracts import FromDesktop, ToDesktop, complaint, dump, from_desktop, load

log = logging.getLogger(__name__)


class Desktop:
    """Threads do the blocking reads and writes, so a slow desktop never stops the agent."""

    def __init__(self, source: BinaryIO, sink: BinaryIO) -> None:
        self._loop = asyncio.get_running_loop()
        self._lines: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._out: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._reader = threading.Thread(target=self._read, args=(source,), daemon=True)
        self._writer = threading.Thread(target=self._write, args=(sink,), daemon=True)
        self._reader.start()
        self._writer.start()

    def send(self, message: ToDesktop) -> None:
        self._out.put(dump(message).encode() + b"\n")

    async def messages(self) -> AsyncIterator[FromDesktop]:
        """Ends when the desktop is gone. An unreadable line is reported and skipped."""
        while (line := await self._lines.get()) is not None:
            if not line.strip():
                continue
            try:
                message, line = load(from_desktop, line), b""  # it may hold a picture
                yield message
                del message
            except (ValidationError, ValueError) as err:
                log.error("unreadable message from the desktop: %s", complaint(err))

    def close(self) -> None:
        """Write what is left."""
        self._out.put(None)
        self._writer.join(timeout=5)

    def _read(self, source: BinaryIO) -> None:
        try:
            for line in source:
                self._loop.call_soon_threadsafe(self._lines.put_nowait, line)
                del line  # The next one may be hours away.
            self._loop.call_soon_threadsafe(self._lines.put_nowait, None)
        except (OSError, ValueError, RuntimeError):  # the pipe or the loop is already closed
            pass

    def _write(self, sink: BinaryIO) -> None:
        try:
            while (line := self._out.get()) is not None:
                sink.write(line)
                sink.flush()
        except (OSError, ValueError):
            log.info("the desktop does not listen any more")
