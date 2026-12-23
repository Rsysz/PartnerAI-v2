"""C2 · Adds pictures that rig-c knows nothing of: other hand shapes and things to wear.

    extras/extras.json      what they are and where they belong
    extras/<name>.png       each picture, cut out

`canvas` is the size of the painting. Each piece has its middle `at` in pixels of the painting, a
`turn` counterclockwise in degrees, and either the `shape` and `side` of a hand, or a `slot` of its
own with the `bone` that carries it, what it lies `over` and the `set` that puts it on.
`costumes` names sets that are put on together.
"""

from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict

from .texture import bleed, hang, pack
from .weights import Document, _place

EXTRAS = Path("extras/extras.json")


class Piece(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    at: tuple[float, float]
    turn: float = 0
    shape: str = ""
    side: Literal["r", "l", ""] = ""
    slot: str = ""
    bone: str = ""
    over: str = ""
    set: str = ""


class Extras(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canvas: tuple[int, int]
    pieces: list[Piece]
    costumes: dict[str, list[str]] = {}


def files(project: Path) -> list[Path]:
    """All that is used, relative to the project."""
    if not (project / EXTRAS).is_file():
        return []
    return [EXTRAS, *(EXTRAS.with_name(f"{piece.name}.png") for piece in _read(project).pieces)]


def add(project: Path, skeleton: Document, sets: Document, stage: Path) -> str:
    """Changes the skeleton, the sets and the texture in `stage`, and returns the new atlas."""
    if not (project / EXTRAS).is_file():
        return pack({}, stage)
    extras = _read(project)
    pictures = {}
    for piece in extras.pieces:
        with Image.open(project / EXTRAS.with_name(f"{piece.name}.png")) as image:
            pictures[piece.name] = bleed(image.convert("RGBA"))
        _attach(piece, extras.canvas, pictures[piece.name].size, skeleton, sets)
    for name, some in extras.costumes.items():
        sets["sets"][name] = {"pieces": some}
    return pack(pictures, stage)


def _read(project: Path) -> Extras:
    return Extras.model_validate_json((project / EXTRAS).read_text(encoding="utf-8"))


def _attach(
    piece: Piece, canvas: tuple[int, int], size: tuple[int, int], skeleton: Document, sets: Document
) -> None:
    bones = {bone["name"]: place for bone, place in
             zip(skeleton["bones"], _place(skeleton["bones"]), strict=True)}  # fmt: skip
    slots = skeleton["slots"]
    names = [slot["name"] for slot in slots]
    if piece.shape:
        # Its own slot, so that a sleeve he chose for the hand stays below it.
        slot, over = f"hand_{piece.side}_shape", f"hand_{piece.side}"
        bone, label = f"sleeve_{piece.side}2", f"{piece.shape}_hand_{piece.side}"
    else:
        slot, over, bone, label = piece.slot, piece.over, piece.bone, piece.name
        sets["sets"].setdefault(piece.set, {}).setdefault("slots", {})[slot] = label
    if missing := [name for name, known in ((over, names), (bone, bones)) if name not in known]:
        raise ValueError(f"{piece.name}：這個骨架沒有 {'、'.join(missing)}")
    if slot not in names:
        slots.insert(names.index(over) + 1, {"name": slot, "bone": bone})
    skin = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    item = hang(bones[bone], canvas, piece.at, piece.turn, size)
    skin.setdefault(slot, {})[label] = {"path": piece.name, **item}
