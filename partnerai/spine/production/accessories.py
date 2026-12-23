"""C1 and C2 · Paint around the head and give the pieces to the finished rig."""

import hashlib
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..build import read, write
from ..extras import EXTRAS, Extras, Piece
from . import restore
from .painting import Box, Mask, png


def crop(head: Box, size: restore.Size) -> tuple[int, int, int, int]:
    """Leave a little more room above the head than below it."""
    x, y, right, bottom = head
    side = min(*size, round(1.74 * max(right - x, bottom - y)))
    left = max(0, min((x + right - side) // 2, size[0] - side))
    top = max(0, min(y - round(0.45 * (bottom - y)), size[1] - side))
    return left, top, left + side, top + side


def mask(head: Box, right_ear: Mask, left_ear: Mask) -> Mask:
    height, width = right_ear.shape
    top = crop(head, (width, height))[1]
    x, y, right, bottom = head
    w, h = right - x, bottom - y
    area = Image.new("L", (width, height))
    pen = ImageDraw.Draw(area)
    margin = round(0.2 * w)
    pen.rectangle((x - margin, top + round(0.02 * h), right + margin, y + round(0.26 * h)), 255)
    for ear in (right_ear, left_ear):
        ys, xs = np.nonzero(ear)
        if not xs.size:
            continue
        cx = (xs.min() + xs.max()) / 2
        start, tall = ys.min(), ys.max() - ys.min() + 1
        pen.ellipse(
            (cx - 0.5 * tall, start + 0.7 * tall, cx + 0.5 * tall, start + 2.2 * tall),
            fill=255,
        )
    return np.asarray(area) > 0


def _clean(alpha: restore.Field, width: int) -> None:
    """Keep the soft rim of each solid patch, measured at See-through's resolution."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 40).astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] > max(4, 60 * (width / 1280) ** 2)
    keep[0] = False
    rim = cv2.dilate(keep[labels].astype(np.uint8), np.ones((5, 5), np.uint8))
    alpha[(rim == 0) | (alpha < 12)] = 0


def _pieces(
    folder: Path, box: Box, middle: float
) -> Iterator[tuple[str, Image.Image, tuple[float, float]]]:
    """Remove specks before shrinking. Her right ear is on the left of the picture."""
    meta = read(folder / "layers.json")
    width = meta["width"]
    layers = restore.read_run(folder, (width, meta["height"]))
    scale = (box[2] - box[0]) / width
    divide = round((middle - box[0]) / scale)
    for slot, tag, start, end in (
        ("headwear", "headwear", 0, width),
        ("earwear_r", "earwear", 0, divide),
        ("earwear_l", "earwear", divide, width),
    ):
        if tag not in layers:
            continue
        (rows, cols), colour, alpha = layers[tag]
        xs = np.arange(cols.start, cols.stop)
        opacity = np.where((xs >= start) & (xs < end), alpha, 0)
        _clean(opacity, width)
        rgba = np.dstack((colour[..., ::-1], opacity))
        image = Image.fromarray(np.rint(rgba).astype(np.uint8))
        bounds = image.getbbox()
        if not bounds:
            continue
        x, y, right, bottom = bounds
        at = (
            round(box[0] + (cols.start + (x + right) / 2) * scale, 2),
            round(box[1] + (rows.start + (y + bottom) / 2) * scale, 2),
        )
        cut = image.crop((x - 4, y - 4, right + 4, bottom + 4))
        size = max(1, round(cut.width * scale)), max(1, round(cut.height * scale))
        picture = cut.resize(size, Image.Resampling.LANCZOS)
        if np.asarray(picture)[..., 3].max() > 200:  # the atlas needs colour under the rim
            yield slot, picture, at


def wear(person: Path, order: Path, alias: str) -> None:
    with Image.open(person / "painting.png") as painting:
        size = painting.size
    head = read(person / "config.json")["seethrough"]["head_box"]
    box = read(order / "config.json")["seethrough"]["head_box"]
    pieces = list(_pieces(order / "layers/head", box, (head[0] + head[2]) / 2))
    if not pieces:
        raise ValueError("See-through 沒拆出頭飾或耳環，請用 dress 再畫一次")

    path = person / EXTRAS
    path.parent.mkdir(exist_ok=True)
    extras = Extras.model_validate(read(path, otherwise={"canvas": size, "pieces": []}))
    old = {p.name for p in extras.pieces}
    kept = [p for p in extras.pieces if p.shape or p.set != alias]
    # Until the new file takes its place, the old one still needs all its pictures.
    with ExitStack() as undo:
        for slot, picture, at in pieces:
            data = png(picture)
            key = hashlib.sha256(alias.encode() + data).hexdigest()[:16]
            name = f"{slot}_{key}"
            if name not in old:
                target = path.with_name(f"{name}.png")
                undo.callback(target.unlink, missing_ok=True)
                target.write_bytes(data)
            piece = Piece(name=name, at=at, slot=slot, bone="head", over="hair_front", set=alias)
            kept.append(piece)
        updated = extras.model_copy(update={"pieces": kept})
        write(path, updated.model_dump(mode="json", exclude_unset=True), sort=False)
        undo.pop_all()
    for name in old - {p.name for p in kept}:
        path.with_name(f"{name}.png").unlink(missing_ok=True)
