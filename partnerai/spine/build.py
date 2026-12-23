import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from . import closeup, extras
from .covering import cover_thighs_with_long_skirts
from .gestures import enliven, split_long_curves
from .validation import Document, regions, validate
from .weights import move_with_chest

FILES = ("skeleton.json", "skeleton.atlas", "skeleton.png", "sets.json")
COMPILED = Path("out/check/build")
PACKED = Path("out/packed")
COMPILER = COMPILED / "run.json"
CLOTHES = Path("out/rig/sets.json")
MEASURED_CHEST = Path("bust_measure.json")
SOURCES = (Path("painting.png"), Path("config.json"), MEASURED_CHEST, CLOTHES)


@dataclass(frozen=True)
class Built:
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
    text = json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=sort)
    waiting = path.with_name(path.name + ".new")
    waiting.write_text(text, encoding="utf-8", newline="\n")
    waiting.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rig_folder(project: Path) -> Path:
    packed = project / PACKED
    return packed if (packed / "skeleton.json").is_file() else project / COMPILED


def sources(project: Path) -> tuple[Path, ...]:
    folder = rig_folder(project).relative_to(project)
    return (
        *SOURCES,
        *(folder / name for name in FILES[:3]),
        *closeup.files(project),
        *extras.files(project),
    )


def rebuild(project: Path, stage: Path) -> Built:
    compiled = rig_folder(project)
    skeleton, sets = read(compiled / "skeleton.json"), read(project / CLOTHES, otherwise={})
    sets.setdefault("sets", {})
    if (project / MEASURED_CHEST).exists():
        sets["bust"] = read(project / MEASURED_CHEST)

    for name in ("skeleton.atlas", "skeleton.png"):
        shutil.copyfile(compiled / name, stage / name)
    closeup.add(project, skeleton, stage)
    atlas = extras.add(project, skeleton, sets, stage)
    cover_thighs_with_long_skirts(skeleton, sets["sets"])
    validate(skeleton, sets, regions(atlas))
    softened = move_with_chest(skeleton)
    sets["gestures"] = enliven(
        skeleton, atlas, stage / "skeleton.png", sets.get("bust"), sets["sets"]
    )
    split_long_curves(skeleton.setdefault("animations", {}))
    pictures = regions((stage / "skeleton.atlas").read_text(encoding="utf-8"))
    with Image.open(stage / "skeleton.png", formats=["PNG"]) as image:
        size = image.size
        image.verify()
    validate(skeleton, sets, pictures)
    write(stage / "skeleton.json", skeleton)
    write(stage / "sets.json", sets)
    checks = {
        "bones": len(skeleton["bones"]),
        "slots": len(skeleton.get("slots", [])),
        "pictures": len(pictures),
        "texture": list(size),
        "follow_the_chest": softened,
    }
    return Built(skeleton, sets, checks)


def source(project: Path) -> Document:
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
            for path in sources(project)
            if (project / path).exists()
        },
    }
