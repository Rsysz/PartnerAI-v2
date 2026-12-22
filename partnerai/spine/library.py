"""D1 and D2 · The versions of the character, what a person decided, and which one is in use.

    <version>/           the files and manifest.json, never changed again
    reviews/<version>/   pictures and decision.json
    current.json         the version in use and the one before it

The SHA-256 of the manifest is the version, and the manifest holds the SHA-256 of each file. So a
decision about one version can never count for a rebuilt one.
"""

import re
import tempfile
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict

from ..core.contracts import Emotion
from .build import FILES, digest, read, rebuild, source, write
from .validation import Document

VERSION = re.compile(r"[0-9a-f]{64}")
SHEET = "sheet.png"
"""All poses of a version in one picture. Without it nobody can decide."""


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Manifest(Record):
    format: Literal[2] = 2
    spine: str
    animations: tuple[str, ...]
    expressions: tuple[str, ...]
    outfits: tuple[str, ...]
    checks: dict[str, Any]
    source: dict[str, Any]
    files: dict[str, str]


class Decision(Record):
    """Kept beside the version, because a change to the manifest would make it another one."""

    version: str
    approved: bool
    note: str
    decided_at: AwareDatetime
    pictures: dict[str, str]
    """What the person saw, with the SHA-256 of each file."""


class Pointer(Record):
    version: str
    previous: str | None = None


def _playable(skeleton: Document) -> tuple[str, ...]:
    """The sliders that turn her head and body are animations too, but nobody plays them."""
    sliders = {it.get("animation") for it in skeleton.get("constraints", [])}
    return tuple(sorted(skeleton["animations"].keys() - sliders))


class Library:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    # ── C2 and D1 · Candidates ──

    def add(self, project: Path, gestures: Sequence[str] = ()) -> str:
        """Build a candidate. The same sources always give the same version."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.folder, prefix=".building-") as temporary:
            stage = Path(temporary) / "files"
            stage.mkdir()
            built = rebuild(project, stage, gestures)
            faces = set(get_args(Emotion))
            manifest = Manifest(
                spine=built.skeleton["skeleton"]["spine"],
                animations=_playable(built.skeleton),
                expressions=tuple(sorted(built.sets["sets"].keys() & faces)),
                outfits=tuple(sorted(built.sets["sets"].keys() - faces)),
                checks=built.checks,
                source=source(project),
                files={name: digest(stage / name) for name in FILES},
            )
            write(stage / "manifest.json", manifest.model_dump(mode="json"))
            version = digest(stage / "manifest.json")
            if not (self.folder / version).exists():
                stage.rename(self.folder / version)
        self.check(version)
        return version

    def check(self, version: str) -> Manifest:
        """Raises ValueError when anything changed since the version was built."""
        folder = self.folder / version
        if not VERSION.fullmatch(version) or not (folder / "manifest.json").is_file():
            raise ValueError(f"沒有這個版本：{version}")
        if digest(folder / "manifest.json") != version:
            raise ValueError("版本清單在建好之後被改過")
        manifest = Manifest.model_validate(read(folder / "manifest.json"))
        for name in FILES:
            if not (folder / name).is_file() or digest(folder / name) != manifest.files.get(name):
                raise ValueError(f"{name} 在建好之後被改過")
        return manifest

    def versions(self) -> list[str]:
        """Oldest first."""
        if not self.folder.exists():
            return []
        found = [p for p in self.folder.iterdir() if VERSION.fullmatch(p.name)]
        return [p.name for p in sorted(found, key=lambda p: (p.stat().st_mtime, p.name))]

    def find(self, start: str) -> str:
        """The one version that begins with these characters."""
        found = [version for version in self.versions() if version.startswith(start)]
        if len(found) != 1 or len(start) < 6:
            raise ValueError(f"找不到唯一的版本：{start}（至少要六個字）")
        return found[0]

    # ── C3 · Decisions ──

    def pictures(self, version: str) -> Path:
        return self.folder / "reviews" / version

    def decision(self, version: str) -> Decision | None:
        file = self.pictures(version) / "decision.json"
        return Decision.model_validate(read(file)) if file.exists() else None

    def decide(self, version: str, *, approved: bool, note: str, now: datetime) -> Decision:
        """A person decides, after the pictures of exactly this version were made."""
        self.check(version)
        folder = self.pictures(version)
        if not (folder / SHEET).exists():
            raise ValueError("這個版本還沒有畫面可以看，要先執行 review")
        seen = {p.name: digest(p) for p in sorted(folder.glob("*.png"))}
        decision = Decision(
            version=version, approved=approved, note=note, decided_at=now, pictures=seen
        )
        write(folder / "decision.json", decision.model_dump(mode="json"))
        return decision

    # ── D2 · Publishing ──

    @property
    def current(self) -> Pointer | None:
        file = self.folder / "current.json"
        return Pointer.model_validate(read(file)) if file.exists() else None

    def publish(self, version: str) -> None:
        """Only this changes which character is in use."""
        self.check(version)
        decision = self.decision(version)
        if decision is None or decision.version != version:
            raise ValueError("這個版本還沒有人看過並核准")
        if not decision.approved:
            raise ValueError(f"這個版本被退回了：{decision.note or '沒有寫原因'}")
        current = self.current
        if current is None or current.version != version:
            self._switch(version, current.version if current else None)

    def roll_back(self) -> str:
        """Back to the version before. Doing it twice returns to the newer one."""
        current = self.current
        if current is None or current.previous is None:
            raise ValueError("沒有上一版可以回去")
        self.publish(current.previous)
        return current.previous

    def _switch(self, version: str, previous: str | None) -> None:
        """The desktop reads either the old file or the new one, never a part of it."""
        pointer = Pointer(version=version, previous=previous)
        write(self.folder / "current.json", pointer.model_dump(mode="json"))
