"""C2 · Adds pictures that rig-c knows nothing of: other hand shapes and things to wear.

    extras/extras.json      what they are and where they belong
    extras/<name>.png       each picture, cut out

`canvas` is the size of the painting. Each piece has its middle `at` in pixels of the painting, a
`turn` counterclockwise in degrees, and either the `shape` and `side` of a hand, or a `slot` of its
own with the `bone` that carries it, what it lies `over` and the `set` that puts it on.
`costumes` names sets that are put on together.
"""

import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict

from .weights import Document, _place

EXTRAS = Path("extras/extras.json")
GAP = 8
"""Pixels between two pictures of the texture, as rig-c leaves them."""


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
    atlas = (stage / "skeleton.atlas").read_text(encoding="utf-8")
    if not (project / EXTRAS).is_file():
        return atlas
    extras = _read(project)
    pictures = {}
    for piece in extras.pieces:
        with Image.open(project / EXTRAS.with_name(f"{piece.name}.png")) as image:
            pictures[piece.name] = _bleed(image.convert("RGBA"))
        _attach(piece, extras.canvas, pictures[piece.name].size, skeleton, sets)
    for name, some in extras.costumes.items():
        sets["sets"][name] = {"pieces": some}
    atlas = _pack(pictures, atlas, stage / "skeleton.png")
    (stage / "skeleton.atlas").write_text(atlas, encoding="utf-8", newline="\n")
    return atlas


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
    width, height = canvas
    x, y = bones[bone].inside(piece.at[0] - width / 2, height - piece.at[1])
    turn = math.remainder(piece.turn - bones[bone].degrees, 360)
    skin = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    skin.setdefault(slot, {})[label] = {
        "path": piece.name, "x": round(x, 3), "y": round(y, 3), "rotation": round(turn, 3),
        "width": size[0], "height": size[1],
    }  # fmt: skip


def _bleed(image: Image.Image) -> Image.Image:
    """Colour under the transparent rim, or filtering would draw a pale line around the piece."""
    pixels = np.asarray(image)
    colour, alpha = pixels[..., :3], pixels[..., 3]
    known = (alpha > 200).astype(np.uint8)
    _, label = cv2.distanceTransformWithLabels(
        1 - known, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(known)
    order = np.zeros(int(label.max()) + 1, np.int64)
    order[label[ys, xs]] = np.arange(len(ys))
    near = order[label]
    full = np.where((alpha > 200)[..., None], colour, colour[ys[near], xs[near]])
    return Image.fromarray(np.dstack([full.astype(np.uint8), alpha]))


def _pack(pictures: dict[str, Image.Image], atlas: str, texture: Path) -> str:
    """In rows below what is there. Nothing that rig-c packed moves."""
    with Image.open(texture) as image:
        page = image.convert("RGBA")
    width = page.width
    x, y, row = GAP, page.height + GAP, 0
    places: dict[str, tuple[int, int]] = {}
    for name, picture in sorted(pictures.items(), key=lambda item: -item[1].height):
        w, h = picture.size
        if x + w + GAP > width:
            x, y, row = GAP, y + row + GAP, 0
        places[name] = x, y
        x, row = x + w + GAP, max(row, h)
    grown = Image.new("RGBA", (width, y + row + GAP))
    grown.paste(page, (0, 0))
    lines = atlas.rstrip().splitlines()
    for name, place in places.items():
        w, h = pictures[name].size
        grown.paste(pictures[name], place)
        lines += [name, f"bounds: {place[0]}, {place[1]}, {w}, {h}", f"offsets: 0, 0, {w}, {h}",
                  "rotate: 0"]  # fmt: skip
    size = next(i for i, line in enumerate(lines) if line.replace(" ", "").startswith("size:"))
    lines[size] = f"size: {grown.width}, {grown.height}"
    grown.save(texture)
    return "\n".join(lines) + "\n"
