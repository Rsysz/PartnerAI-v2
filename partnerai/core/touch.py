"""B3 · What she says when he clicks on her.

The lines are few and always the same, so each sound is made once and then kept. She answers at
once this way, also when no model is loaded.
"""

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
    """The same in Japanese."""
    emotion: Emotion
    style: Style


class Shelf(Protocol):
    """Keeps the sounds."""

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
        """`lines` belong to the gesture that answers the click."""
        self._lines = lines
        self._shelf = shelf
        self._voice = voice
        self._choose = choose
        self._last: Quip | None = None
        self._news = asyncio.Event()

    def pick(self, gesture: str | None) -> tuple[Quip, Sound | None] | None:
        """Never the same twice in a row. The sound is missing if he does not want to hear her."""
        fresh = [quip for quip in self._lines.get(gesture or "", ()) if quip != self._last]
        if not fresh:
            return None
        self._last = quip = self._choose(fresh)
        return quip, self._shelf.get(quip) if self._voice.aloud() else None

    def poke(self) -> None:
        """She has just spoken, so her voice may be loaded now."""
        self._news.set()

    async def run(self) -> None:
        """Make what is missing, but only while her voice is loaded anyway."""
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
