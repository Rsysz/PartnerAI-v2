"""C2 · Puts more pictures on the texture that rig-c packed, and hangs them on bones."""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .weights import Document, Placed

GAP = 8
"""Pixels between two pictures of the texture, as rig-c leaves them."""
WIDE = 4096
"""Every graphics card takes a texture of this size."""


def hang(
    bone: Placed, canvas: tuple[int, int], at: tuple[float, float], turn: float,
    size: tuple[int, int], scale: float = 1,
) -> Document:  # fmt: skip
    """A picture with its middle `at` in pixels of the painting, as an attachment of the bone.
    `turn` is counterclockwise, and `scale` says how large one of its pixels is there."""
    x, y = bone.inside(at[0] - canvas[0] / 2, canvas[1] - at[1])
    return {
        "x": round(x, 3), "y": round(y, 3),
        "rotation": round(math.remainder(turn - bone.degrees, 360), 3),
        "width": round(size[0] * scale, 3), "height": round(size[1] * scale, 3),
    }  # fmt: skip


def bleed(image: Image.Image) -> Image.Image:
    """Colour under the transparent rim, or filtering would draw a pale line around the piece."""
    pixels = np.asarray(image)
    colour, alpha = pixels[..., :3], pixels[..., 3]
    known = (alpha > 200).astype(np.uint8)
    if not known.any():
        return image
    _, label = cv2.distanceTransformWithLabels(
        1 - known, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(known)
    order = np.zeros(int(label.max()) + 1, np.int64)
    order[label[ys, xs]] = np.arange(len(ys))
    near = order[label]
    full = np.where((alpha > 200)[..., None], colour, colour[ys[near], xs[near]])
    return Image.fromarray(np.dstack([full.astype(np.uint8), alpha]))


def pack(pictures: dict[str, Image.Image], stage: Path) -> str:
    """In rows beside and below what is there. Nothing that rig-c packed moves. A picture with a
    known name takes the place of the old one. Returns the new atlas."""
    path, texture = stage / "skeleton.atlas", stage / "skeleton.png"
    atlas = path.read_text(encoding="utf-8")
    if not pictures:
        return atlas
    with Image.open(texture) as image:
        page = image.convert("RGBA")
    widest = max(WIDE, page.width)
    left = page.width + GAP if widest - page.width > 2 * GAP else GAP
    x, y, row = left, GAP if left > GAP else page.height + GAP, 0
    places: dict[str, tuple[int, int]] = {}
    for name, picture in sorted(pictures.items(), key=lambda item: (-item[1].height, item[0])):
        w, h = picture.size
        if x + w + GAP > widest:
            x, y, row = left, y + row + GAP, 0
        if left > GAP and (y + h + GAP > page.height or left + w + GAP > widest):
            left = x = GAP  # from here on below
            y, row = max(page.height, y + row) + GAP, 0
        places[name] = x, y
        x, row = x + w + GAP, max(row, h)
    ends = [(px + pictures[n].width + GAP, py + pictures[n].height + GAP)
            for n, (px, py) in places.items()]  # fmt: skip
    grown = Image.new(
        "RGBA", (max(page.width, *(e[0] for e in ends)), max(page.height, *(e[1] for e in ends)))
    )
    grown.paste(page, (0, 0))
    lines = _without(atlas.rstrip().splitlines(), set(places))
    for name, place in places.items():
        w, h = pictures[name].size
        grown.paste(pictures[name], place)
        lines += [name, f"bounds: {place[0]}, {place[1]}, {w}, {h}", f"offsets: 0, 0, {w}, {h}",
                  "rotate: 0"]  # fmt: skip
    size = next(i for i, line in enumerate(lines) if line.replace(" ", "").startswith("size:"))
    lines[size] = f"size: {grown.width}, {grown.height}"
    grown.save(texture)
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return text


def _without(lines: list[str], names: set[str]) -> list[str]:
    """The atlas without these pictures. The first line is the name of the page."""
    kept, skips = lines[:1], False
    for line in lines[1:]:
        if ":" not in line:
            skips = line.strip() in names
        if not skips:
            kept.append(line)
    return kept
