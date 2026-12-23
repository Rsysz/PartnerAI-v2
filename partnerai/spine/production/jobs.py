"""C1 · The queue: what is being made, how far it is, and what the user still has to choose.

    characters/<name>/job.json   beside everything that was made for it

A step counts as finished once job.json says so. Work can stop at any moment and then goes on
with the same step.
"""

import msvcrt
import re
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..build import read, write
from . import accessories, dressing, hands, portrait
from .painting import Drawing
from .stops import Blocked

PERSON = (
    "paint", "finish", "full", "head_box", "head", "measure", "plan", "faces", "touchup",
    "assemble", "propose", "build", "pack",
)  # fmt: skip
GARMENT = ("paint", "full", "wear")
ACCESSORIES = ("paint", "head", "wear")
OTHERS = {"accessories": ACCESSORIES, "face": ACCESSORIES, "hand": ("paint", "wear")}
TRIES = 3
"""How often a person is painted again with other seeds when no rig can be made from a painting."""
CANDIDATES = 4
"""Paintings to choose from. One takes about 20 seconds."""
HEAD = "head.png"
"""Her head as large as See-through splits it. Persons made before 2026-12-23 have none."""
BUSY = "已經有人在做了，它會把排好的都做完"
NAME = re.compile(r"\w[\w ,-]{0,69}")


class Busy(ValueError):
    """Another maker holds the queue."""


class Garment(BaseModel):
    """Painted over a finished person: clothes to put on and take off, a face or a hand."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    of: str
    part: str
    avoid: str = ""
    alias: str | None = None
    hem: str | None = None
    tint: str | None = None

    def is_another_try_of(self, other: "Garment | None") -> bool:
        return other is not None and (self.of, self.part) == (other.of, other.part)


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")

    costume: str
    seed: int
    """Of the first painting in this round."""
    drawing: Drawing
    """A copy. Changing `character/drawing.json` later must not mix two people."""
    garment: Garment | None = None
    step: str = "paint"
    done: bool = False
    tries: int = 0
    error: str = ""
    failed: str = ""
    """The next try paints again from the start. `retry` goes on from this step instead."""
    choose: bool = False
    """The user has to pick one of the paintings first."""
    check: Literal["", "pass", "review"] = ""
    """`review`: the compiler found a gap so small that a person has to judge it."""
    checked: str = ""
    """Her own body when it was last measured. Faces and clothes do not change it."""
    batch: str = ""
    """One task may outlive several runs. Its report includes earlier results too."""
    version: str = ""

    @property
    def steps(self) -> tuple[str, ...]:
        if not self.garment:
            return PERSON
        return OTHERS.get(self.garment.part, GARMENT)

    def go_to(self, step: str) -> None:
        self.step, self.done, self.tries, self.error, self.failed = step, False, 0, "", ""
        self.batch = self.version = ""


def load(where: Path) -> Job:
    return Job.model_validate(read(where / "job.json"))


def save(where: Path, job: Job, expected: Job | None = None) -> bool:
    """An order and a finished step can arrive together. Only the step may be superseded."""
    with (where / ".order").open("wb") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        if expected is not None and load(where) != expected:
            return False
        write(where / "job.json", job.model_dump(mode="json"), sort=False)
        return True


class Queue:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    @contextmanager
    def alone(self) -> Iterator[None]:
        """Two programs would spoil each other's files. The lock also ends with the program."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / ".making").open("wb") as file:
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise Busy(BUSY) from None
            yield

    def where(self, name: str) -> Path:
        """The folder of a job that exists."""
        if not NAME.fullmatch(name) or not (self.folder / name / "job.json").is_file():
            raise ValueError(f"找不到「{name}」")
        return self.folder / name

    def _create(self, name: str) -> Path:
        if not NAME.fullmatch(name):
            raise ValueError("名稱只能用文字、數字、空格、逗號和減號，最長 70 個字")
        where = self.folder / name
        if where.exists():
            raise ValueError(f"已經有「{name}」了，請換一個名稱")
        where.mkdir(parents=True)
        return where

    def new(self, name: str, costume: str, drawing: Drawing, seed: int | None = None) -> Path:
        where = self._create(name)
        seed = int(time.time()) % 100000 if seed is None else seed
        save(where, Job(costume=costume, seed=seed, drawing=drawing))
        return where

    def dress(
        self,
        person: str,
        name: str,
        part: str,
        costume: str,
        avoid: str = "",
        alias: str | None = None,
        hem: str | None = None,
        tint: str | None = None,
    ) -> Path:
        """Paint clothes for a finished person. The same name again gives four more paintings."""
        if part not in dressing.PARTS:
            raise ValueError(f"只能選 {' 或 '.join(dressing.PARTS)}")
        dressing.check_length(part, hem, tint)
        if alias is not None:
            if len(alias) > 20 or not NAME.fullmatch(alias):
                raise ValueError("穿搭名稱只能用文字、數字、空格、逗號和減號，最長 20 個字")
            dressing.check_name(alias)
        garment = Garment(of=person, part=part, avoid=avoid, alias=alias, hem=hem, tint=tint)
        return self._over(name, costume, garment)

    def face(self, person: str, feeling: str, words: str = "") -> Path:
        """Four more faces for one feeling. She keeps the old one until he has picked."""
        words = words or load(self.where(person)).drawing.faces.get(feeling, "")
        if not words:
            raise ValueError(f"「{person}」還沒有「{feeling}」，請用英文寫出那是什麼表情")
        garment = Garment(of=person, part="face", alias=feeling)
        return self._over(f"{person} {feeling}", words, garment)

    def hand(self, person: str, shape: str, words: str = "") -> Path:
        """Four pictures of her hand in another shape."""
        hands.view(self.where(person))
        words = words or hands.SHAPES[shape].words
        garment = Garment(of=person, part="hand", alias=shape)
        return self._over(f"{person} {shape}", words, garment)

    def hands(self, person: str, other: str) -> list[str]:
        """The hand shapes of another finished body, without painting any."""
        where, giver = self.where(person), self.where(other)
        self._finished(person)
        shapes = hands.borrow(where, giver)
        job = load(where)
        job.go_to("pack")
        save(where, job)
        return shapes

    def _finished(self, person: str) -> Job:
        base = load(self.where(person))
        if base.garment or not base.done:
            raise ValueError(f"「{person}」不是做好的角色")
        return base

    def _over(self, name: str, costume: str, garment: Garment) -> Path:
        base = self._finished(garment.of)
        if (self.folder / name).exists():
            where = self.where(name)
            job = load(where)
            if not garment.is_another_try_of(job.garment):
                raise ValueError(f"「{name}」已經有別的工作")
            job.costume, job.seed, job.choose = costume, job.seed + CANDIDATES, False
            (where / "choices.png").unlink(missing_ok=True)
        else:
            # A maker already running must never see a half-written order as a person.
            where = self._create(name)
            job = Job(costume=costume, seed=int(time.time()) % 100000, drawing=base.drawing)
        job.garment = garment
        job.go_to("paint")
        save(where, job)
        return where

    def pick(self, name: str, number: int) -> None:
        where = self.where(name)
        job = load(where)
        if not job.choose:
            raise ValueError(f"「{name}」沒有等你挑圖")
        if not 1 <= number <= CANDIDATES:
            raise ValueError(f"請選 1 到 {CANDIDATES} 的編號")
        choose(where, job.seed + number - 1, job.garment)
        job.choose = False
        job.go_to(job.steps[1])
        save(where, job)

    def redo(self, name: str, step: str, drawing: Drawing | None = None) -> None:
        """`drawing` replaces the description, for example to add a feeling."""
        where = self.where(name)
        job = load(where)
        if step not in job.steps:
            raise ValueError(f"「{name}」只能重做 {'、'.join(job.steps)}")
        if job.choose and step != "paint":
            raise ValueError(f"「{name}」要先用 pick 挑圖")
        job.drawing, job.choose = drawing or job.drawing, False
        if step != "faces":  # he may want another result from the same layers
            job.checked = ""
        job.go_to(step)
        save(where, job)

    def retry(self) -> list[str]:
        """Everything that failed too often goes on from the step that failed."""
        names = []
        for where in self.jobs():
            job = load(where)
            if not job.done and job.tries >= TRIES:
                job.go_to(job.failed)
                save(where, job)
                names.append(where.name)
        return names

    def jobs(self) -> list[Path]:
        return sorted(path.parent for path in self.folder.glob("*/job.json"))

    def waiting(self) -> list[Path]:
        """Garments first, because a finished one sends its person back into the queue."""
        found = [(load(where), where) for where in self.jobs()]
        ready = [(job, w) for job, w in found if not (job.done or job.choose or job.tries >= TRIES)]
        return [where for _, where in sorted(ready, key=lambda pair: pair[0].garment is None)]


def choose(where: Path, seed: int, order: Garment | None = None) -> None:
    """This painting is the one that gets split. Of a face there is only the large head."""
    chosen, config = where / f"paint/{seed}.png", read(where / "config.json")
    if order and order.part == "face" and (where.parent / order.of / HEAD).exists():
        shutil.copyfile(chosen, where / HEAD)
        (where / "painting.png").write_bytes(
            portrait.small(where.parent / order.of, chosen, config)
        )
    else:
        shutil.copyfile(chosen, where / "painting.png")
    config["generation"]["seed"] = seed
    write(where / "config.json", config, sort=False)


def wear(
    person: Path, garment: Path, alias: str, parts: list[str] | None = None, *, part: str = ""
) -> None:
    """Only clothes that replace parts of the body need the layers corrected again."""
    job = load(person)
    # Another pick may already have put her back in the queue.
    if part and not job.done and (job.error or job.step not in ("faces", "touchup", "pack")):
        raise Blocked(f"「{person.name}」還沒做完")
    if part in ("accessories", "hand"):
        (hands if part == "hand" else accessories).wear(person, garment, alias)
        if job.done:
            job.go_to("pack")
    elif part == "face":
        _feel(person, garment, alias)
        feelings = job.drawing.faces | {alias: load(garment).costume}
        job.drawing = job.drawing.model_copy(update={"faces": feelings})
        job.go_to("faces")
    else:
        dressing.wear(person, garment, alias, parts, part=part)
        job.go_to("faces" if job.step == "faces" and not job.done else "touchup")
    save(person, job)


def _feel(person: Path, order: Path, feeling: str) -> None:
    """The step `faces` takes a face that is painted and split as it is."""
    face = person / "alt" / feeling
    (face / "split").unlink(missing_ok=True)
    face.mkdir(parents=True, exist_ok=True)
    for name in ("painting.png", HEAD):
        if (order / name).exists():
            shutil.copyfile(order / name, face / name)
    shutil.rmtree(face / "layers/head", ignore_errors=True)
    shutil.copytree(order / "layers/head", face / "layers/head")
    (face / "split").touch()


def state(job: Job) -> str:
    if job.choose:
        return "等你挑圖：choices.png"
    if job.done:
        return "做好了，接縫要請你看過" if job.check == "review" else "做好了"
    if job.tries >= TRIES:
        return f"卡在 {job.failed}，retry 會從那一步接著做"
    return f"下一步 {job.step}"
