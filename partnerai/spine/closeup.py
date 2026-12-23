"""C2 · Shows the head at the size it was painted in.

rig-c knows her head only as the small copy in the figure. Its parts hang on the bones as plain
pictures, so each one is replaced by the large one from `close/` at the same place.
"""

from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict

from .texture import hang, pack
from .weights import Document, _place

FOLDER = Path("close")
INDEX = FOLDER / "close.json"
CLOSE = 1280
"""Pixels of the square around the head."""


class Piece(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    slot: str
    left: int
    top: int


class Closeup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    side: int
    box: tuple[int, int, int, int]
    """The square in the painting."""
    pieces: list[Piece]
    """From back to front."""


def files(project: Path) -> list[Path]:
    """All that is used, relative to the project."""
    if not (project / INDEX).is_file():
        return []
    return [INDEX, *(FOLDER / f"{piece.name}.png" for piece in _read(project).pieces)]


def add(project: Path, skeleton: Document, stage: Path) -> None:
    """Changes the skeleton and the texture in `stage`."""
    if not (project / INDEX).is_file():
        return
    close = _read(project)
    with Image.open(project / "painting.png") as painting:
        canvas = painting.size
    scale = (close.box[2] - close.box[0]) / close.side
    places = _place(skeleton["bones"])
    bones = {bone["name"]: place for bone, place in zip(skeleton["bones"], places, strict=True)}
    slots = skeleton["slots"]
    skin = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    pictures, last = {}, -1
    for piece in close.pieces:
        names = [slot["name"] for slot in slots]
        if piece.slot not in names:
            # rig-c leaves out what is tiny in the figure, like a brow behind the fringe.
            slots.insert(last + 1, {"name": piece.slot, "bone": "head", "attachment": piece.name})
            names.insert(last + 1, piece.slot)
        last = names.index(piece.slot)
        with Image.open(project / FOLDER / f"{piece.name}.png") as image:
            art = pictures[piece.name] = image.convert("RGBA")
        middle = tuple(
            corner + scale * (start + size / 2)
            for corner, start, size in zip(
                close.box[:2], (piece.left, piece.top), art.size, strict=True
            )
        )
        place = bones[slots[last]["bone"]]
        item = hang(place, canvas, (middle[0], middle[1]), 0, art.size, scale)
        skin.setdefault(piece.slot, {})[piece.name] = {"path": piece.name, **item}
    pack(pictures, stage)


def _read(project: Path) -> Closeup:
    return Closeup.model_validate_json((project / INDEX).read_text(encoding="utf-8"))
