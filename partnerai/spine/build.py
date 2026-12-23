"""C2 · Rebuilds a character from a compiled rig-c project. The project itself never changes.

The gestures that were made by hand and the measured chest live beside the compiled files, because
the compiler would lose them.
"""

import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from . import closeup, extras
from .gestures import enliven, finer
from .motion import fit
from .validation import Document, regions, validate
from .weights import soften

FILES = ("skeleton.json", "skeleton.atlas", "skeleton.png", "sets.json")
COMPILED = Path("out/check/build")
PACKED = Path("out/packed")
COMPILER = COMPILED / "run.json"
CLOTHES = Path("out/rig/sets.json")
BY_HAND = Path("motion-overrides.json")
CHEST = Path("bust_measure.json")
SOURCES = (Path("painting.png"), Path("config.json"), BY_HAND, CHEST, CLOTHES)


@dataclass(frozen=True)
class Built:
    """What the manifest tells about a build besides the files themselves."""

    skeleton: Document
    sets: Document
    checks: dict[str, Any]


def read(path: Path, *, otherwise: Document | None = None) -> Document:
    if otherwise is not None and not path.exists():
        return otherwise
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path.name} 的內容不是物件")
    return document


def write(path: Path, document: Document, *, sort: bool = True) -> None:
    """Whole or not at all. Sorted, the same content always gives the same bytes."""
    text = json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=sort)
    waiting = path.with_name(path.name + ".new")
    waiting.write_text(text, encoding="utf-8", newline="\n")
    waiting.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rig_folder(project: Path) -> Path:
    """The skeleton, atlas and texture always come from the same folder."""
    packed = project / PACKED
    return packed if (packed / "skeleton.json").is_file() else project / COMPILED


def _sources(project: Path) -> tuple[Path, ...]:
    folder = rig_folder(project).relative_to(project)
    return (*SOURCES, *(folder / name for name in FILES[:3]), *closeup.files(project),
            *extras.files(project))  # fmt: skip


def rebuild(project: Path, stage: Path, gestures: Sequence[str] = ()) -> Built:
    """Writes FILES into the empty folder `stage`. `gestures` are calculated anew."""
    compiled = rig_folder(project)
    skeleton, sets = read(compiled / "skeleton.json"), read(project / CLOTHES, otherwise={})
    clips = skeleton.setdefault("animations", {})
    clips.update(read(project / BY_HAND, otherwise={}))
    bones = {bone["name"] for bone in skeleton.get("bones", [])}
    scales = {}
    for name in gestures:
        clips[name], scales[name] = fit(name, bones)
    sets.setdefault("sets", {})
    if (project / CHEST).exists():
        sets["bust"] = read(project / CHEST)

    for name in ("skeleton.atlas", "skeleton.png"):
        shutil.copyfile(compiled / name, stage / name)
    closeup.add(project, skeleton, stage)
    atlas = extras.add(project, skeleton, sets, stage)
    validate(skeleton, sets, regions(atlas))
    softened = soften(skeleton)
    sets["gestures"] = enliven(
        skeleton, atlas, stage / "skeleton.png", sets.get("bust"), sets["sets"]
    )
    finer(skeleton.get("animations", {}))
    # The mouth may have added a picture.
    pictures = regions((stage / "skeleton.atlas").read_text(encoding="utf-8"))
    with Image.open(stage / "skeleton.png", formats=["PNG"]) as image:
        size = image.size
        image.verify()
    validate(skeleton, sets, pictures)
    write(stage / "skeleton.json", skeleton)
    write(stage / "sets.json", sets)
    checks = {
        "bones": len(bones),
        "slots": len(skeleton.get("slots", [])),
        "pictures": len(pictures),
        "texture": list(size),
        "follow_the_chest": softened,
        "calculated_gestures": scales,
    }
    return Built(skeleton, sets, checks)


def source(project: Path) -> Document:
    """Everything that is needed to make the same character again."""
    generation = read(project / "config.json", otherwise={}).get("generation", {})
    compiler = read(project / COMPILER, otherwise={}).get("package", {})
    return {
        "project": project.resolve().name,
        "costume": generation.get("costume"),
        "seed": generation.get("seed"),
        "checkpoint": generation.get("checkpoint"),
        "compiler": " ".join(filter(None, (compiler.get("name"), compiler.get("version")))) or None,
        "files": {
            path.as_posix(): digest(project / path)
            for path in _sources(project)
            if (project / path).exists()
        },
    }
