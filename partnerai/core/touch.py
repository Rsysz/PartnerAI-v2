import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .contracts import Emotion
from .models import Priority, Unavailable
from .speech import Sound, Style, Voice

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Quip:
    shown: str
    said: str
    emotion: Emotion
    style: Style


class Shelf(Protocol):
    def get(self, quip: Quip) -> Sound | None: ...

    def put(self, quip: Quip, sound: Sound) -> None: ...

    def __contains__(self, quip: Quip) -> bool: ...


class Quips:
    def __init__(
        self,
        lines: Mapping[str, Sequence[Quip]],
        shelf: Shelf,
        voice: Voice,
        *,
        choose: Callable[[Sequence[Quip]], Quip],
    ) -> None:
        self._lines = lines
        self._shelf = shelf
        self._voice = voice
        self._choose = choose
        self._last: Quip | None = None
        self._news = asyncio.Event()

    def pick(self, gesture: str | None) -> tuple[Quip, Sound | None] | None:
        fresh = [quip for quip in self._lines.get(gesture or "", ()) if quip != self._last]
        if not fresh:
            return None
        self._last = quip = self._choose(fresh)
        return quip, self._shelf.get(quip) if self._voice.aloud() else None

    def poke(self) -> None:
        self._news.set()

    async def run(self) -> None:
        while True:
            await self._news.wait()
            self._news.clear()
            for quip in (quip for lines in self._lines.values() for quip in lines):
                if quip in self._shelf:
                    continue
                try:
                    self._shelf.put(quip, await self._make(quip))
                except Unavailable:
                    break
                except OSError as problem:
                    log.warning("a line was not made: %s %s", type(problem).__name__, problem)

    async def _make(self, quip: Quip) -> Sound:
        text, seed = quip.style.direct(quip.said, first=True), self._voice.new_seed()
        return await self._voice.say(text, quip.style.acting, seed, Priority.BACKGROUND, load=False)
