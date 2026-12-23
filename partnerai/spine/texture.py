import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .weights import Document, Placed

BETWEEN_PICTURES = 8
TEXTURE_SIDE = 4096


def attachment_on(
    bone: Placed, canvas: tuple[int, int], at: tuple[float, float], turn: float,
    size: tuple[int, int], scale: float = 1,
) -> Document:  # fmt: skip
    x, y = bone.inside(at[0] - canvas[0] / 2, canvas[1] - at[1])
    return {
        "x": round(x, 3), "y": round(y, 3),
        "rotation": round(math.remainder(turn - bone.degrees, 360), 3),
        "width": round(size[0] * scale, 3), "height": round(size[1] * scale, 3),
    }  # fmt: skip


def colour_under_rim(image: Image.Image) -> Image.Image:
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


def add_pictures(pictures: dict[str, Image.Image], stage: Path) -> str:
    path, texture = stage / "skeleton.atlas", stage / "skeleton.png"
    atlas = path.read_text(encoding="utf-8")
    if not pictures:
        return atlas
    with Image.open(texture) as image:
        page = image.convert("RGBA")
    widest = max(TEXTURE_SIDE, page.width)
    left = (
        page.width + BETWEEN_PICTURES
        if widest - page.width > 2 * BETWEEN_PICTURES
        else BETWEEN_PICTURES
    )
    x, y, row = (
        left,
        BETWEEN_PICTURES if left > BETWEEN_PICTURES else page.height + BETWEEN_PICTURES,
        0,
    )
    places: dict[str, tuple[int, int]] = {}
    for name, picture in sorted(pictures.items(), key=lambda item: (-item[1].height, item[0])):
        w, h = picture.size
        if x + w + BETWEEN_PICTURES > widest:
            x, y, row = left, y + row + BETWEEN_PICTURES, 0
        if left > BETWEEN_PICTURES and (
            y + h + BETWEEN_PICTURES > page.height or left + w + BETWEEN_PICTURES > widest
        ):
            left = x = BETWEEN_PICTURES
            y, row = max(page.height, y + row) + BETWEEN_PICTURES, 0
        places[name] = x, y
        x, row = x + w + BETWEEN_PICTURES, max(row, h)
    ends = [(px + pictures[n].width + BETWEEN_PICTURES, py + pictures[n].height + BETWEEN_PICTURES)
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
    kept, skips = lines[:1], False
    for line in lines[1:]:
        if ":" not in line:
            skips = line.strip() in names
        if not skips:
            kept.append(line)
    return kept
