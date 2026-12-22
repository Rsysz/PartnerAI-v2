"""B3 · Her voice."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .models import Ability

SAMPLE = 2  # bytes


@dataclass(frozen=True)
class Sound:
    """16-bit mono samples."""

    pcm: bytes
    rate: int

    @property
    def seconds(self) -> float:
        return len(self.pcm) / SAMPLE / self.rate


class Mouth(Protocol):
    """An engine that speaks Japanese in her voice."""

    async def say(self, text: str, style: str, seed: int) -> Sound:
        """`text` may begin with tags such as `[sigh][calm]`. `style` describes the acting.
        Raises OSError when nothing usable came out."""


class Ears(Protocol):
    """An engine that writes down what the user says."""

    async def hear(self, sound: Sound, names: Sequence[str]) -> str:
        """`names` helps with words that it would not spell right. Raises OSError on failure."""


SPEAK: Ability[Mouth] = Ability("speak")
HEAR: Ability[Ears] = Ability("hear")
