"""C1 and C2 · One job while it is being made: its folder, its settings and the outside programs."""

import shutil
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

from ..build import read, write
from ..validation import Document
from . import restore, rigc
from .jobs import load, save
from .judging import Score
from .layers import single
from .painting import Box, Mask
from .stops import Blocked, Stopped

Run = Callable[[Sequence[str], float], str]
"""Runs a command in the folder of the job, within so many seconds, and returns what it says."""
MADE = "made.json"


class Artist(Protocol):
    def person(self, costume: str, seed: int) -> bytes: ...
    def finish(self, draft: Image.Image, costume: str, seed: int) -> Image.Image: ...
    def portrait(
        self, head: Image.Image, mask: Image.Image, costume: str, seed: int
    ) -> Image.Image: ...
    def face(
        self, painting: Path, mask: Image.Image, box: Box, costume: str, words: str, seed: int
    ) -> bytes: ...
    def accessories(
        self, painting: Path, mask: Mask, box: Box, costume: str, words: str, avoid: str, seed: int
    ) -> bytes: ...
    def hand(
        self,
        base: Image.Image,
        mask: Image.Image,
        words: str,
        avoid: str,
        seed: int,
        *,
        strength: float,
    ) -> Image.Image: ...
    def garment(
        self,
        painting: Path,
        sketch: Path,
        mask: Mask,
        part: str,
        costume: str,
        avoid: str,
        seed: int,
    ) -> bytes: ...
    def depth(self, head: Image.Image) -> bytes: ...
    def normals(self, head: Image.Image) -> bytes: ...
    def rest(self) -> None: ...


class Studio(Protocol):
    """The graphics card with ComfyUI. The desktop companion has the card first."""

    def open(self, go_on: Callable[[], None]) -> AbstractContextManager[None]:
        """Wait until it is free. `go_on` raises when the waiting shall end."""

    def wanted(self) -> bool:
        """Somebody needs the card back now."""


@dataclass(frozen=True)
class Tools:
    """Everything outside this project. The tests replace each of them."""

    studio: Studio
    artist: Artist
    judge: Callable[[Sequence[Path]], Sequence[Score]]
    run: Run
    rigc: Path
    """The folder of rig-c/parts."""
    comfy: str
    """Address of ComfyUI, which also runs See-through."""
    correct: Callable[..., None] = restore.correct
    bun: str = "bun"


class Work:
    def __init__(
        self,
        where: Path,
        tools: Tools,
        stop: Callable[[], bool] = lambda: False,
        tell: Callable[[str], None] = lambda text: None,
    ) -> None:
        """`stop` is what the user decides, and `tell` what he may want to know meanwhile."""
        self.where = where
        self.tools = tools
        self.stop = stop
        self.tell = tell
        self.job = load(where)
        self._known = self.job.model_copy(deep=True)
        self.place = where.name
        """Which job and which step, for him."""

    def changed(self) -> bool:
        return load(self.where) != self._known

    def save(self) -> bool:
        """A different order needs fresh tools, including its own drawing description."""
        if not save(self.where, self.job, self._known):
            return False
        self._known = self.job.model_copy(deep=True)
        return True

    def go_on(self) -> None:
        """Between two pictures it can stop without losing anything."""
        if self.stop() or self.tools.studio.wanted():
            raise Stopped

    def waits(self) -> None:
        """Until the graphics card is free."""
        self.tell(f"{self.place}，等顯示卡空出來")
        if self.stop() or self.changed():
            raise Stopped

    # ── rig-c ──

    def rig(self, *words: object) -> str:
        """One command of rig-c/parts."""
        return self._bun(rigc.cli(self.tools.rigc), words, 7200)

    def pack(self, *words: object) -> str:
        """One command of the core of rig-c, which packs the texture."""
        return self._bun(rigc.core(self.tools.rigc), words, 600)

    def _bun(self, program: Path, words: Sequence[object], limit: float) -> str:
        return self.tools.run([self.tools.bun, "run", str(program), *map(str, words)], limit)

    # ── Files ──

    def read(self, name: str) -> Document:
        return read(self.where / name)

    def write(self, name: str, document: Document) -> None:
        """rig-c takes the order of its slots from the order in its settings."""
        write(self.where / name, document, sort=False)

    @property
    def config(self) -> Document:
        """The settings with both runs of See-through, so that any step can be done again."""
        return self.read("config.json")

    @config.setter
    def config(self, document: Document) -> None:
        self.write("config.json", document)

    def corrected(self) -> None:
        """Write the settings for rig-c, which only knows the corrected layers: a single run."""
        self.write(MADE, single(self.where, self.config))

    def fresh(self, folder: str) -> None:
        """See-through renames its result at the end. If the old folder is still there, ten
        minutes of work are lost, so this has to be certain before it starts."""
        target = self.where / folder
        for _ in range(5):
            shutil.rmtree(target, ignore_errors=True)
            if not target.exists():
                return
            time.sleep(1)
        raise Blocked(f"{folder} 清不掉，可能被別的程式占用，先關掉那個程式再執行")

    def keep(self, path: Path, picture: bytes) -> None:
        """A picture that exists is a whole one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(picture)
        part.replace(path)
