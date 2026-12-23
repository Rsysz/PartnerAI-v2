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
from .layers import single_run
from .painting import Box, Mask
from .stops import Blocked, Stopped

Run = Callable[[Sequence[str], float], str]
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
    def side_hair(
        self, turned: Image.Image, mask: Image.Image, costume: str, seed: int
    ) -> Image.Image: ...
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
    def foot(
        self, sketch: Image.Image, mask: Image.Image, words: str, seed: int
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
    def open(self, go_on: Callable[[], None]) -> AbstractContextManager[None]: ...
    def wanted(self) -> bool: ...


@dataclass(frozen=True)
class Tools:
    studio: Studio
    artist: Artist
    judge: Callable[[Sequence[Path]], Sequence[Score]]
    run: Run
    rigc: Path
    comfy: str
    correct: Callable[..., None] = restore.write_corrected_run
    bun: str = "bun"


class Work:
    def __init__(
        self,
        where: Path,
        tools: Tools,
        stop: Callable[[], bool] = lambda: False,
        tell: Callable[[str], None] = lambda text: None,
    ) -> None:
        self.where = where
        self.tools = tools
        self.stop = stop
        self.tell = tell
        self.job = load(where)
        self._known = self.job.model_copy(deep=True)
        self.place = where.name

    def changed(self) -> bool:
        return load(self.where) != self._known

    def save(self) -> bool:
        if not save(self.where, self.job, self._known):
            return False
        self._known = self.job.model_copy(deep=True)
        return True

    def go_on(self) -> None:
        if self.stop() or self.tools.studio.wanted():
            raise Stopped

    def wait_for_the_card(self) -> None:
        self.tell(f"{self.place}，等顯示卡空出來")
        if self.stop() or self.changed():
            raise Stopped

    def rig(self, *words: object) -> str:
        return self._bun(rigc.cli(self.tools.rigc), words, 7200)

    def pack(self, *words: object) -> str:
        return self._bun(rigc.core(self.tools.rigc), words, 600)

    def _bun(self, program: Path, words: Sequence[object], limit: float) -> str:
        return self.tools.run([self.tools.bun, "run", str(program), *map(str, words)], limit)

    def read(self, name: str) -> Document:
        return read(self.where / name)

    def write(self, name: str, document: Document) -> None:
        write(self.where / name, document, sort=False)

    @property
    def config(self) -> Document:
        return self.read("config.json")

    @config.setter
    def config(self, document: Document) -> None:
        self.write("config.json", document)

    def corrected(self) -> None:
        self.write(MADE, single_run(self.where, self.config))

    def fresh(self, folder: str) -> None:
        target = self.where / folder
        for _ in range(5):
            shutil.rmtree(target, ignore_errors=True)
            if not target.exists():
                return
            time.sleep(1)
        raise Blocked(f"{folder} 清不掉，可能被別的程式占用，先關掉那個程式再執行")

    def keep(self, path: Path, picture: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(picture)
        part.replace(path)
