from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from ..validation import Document
from .painting import picture, png

HEAD_PIXELS = 1280
SEAM_FADES_OVER = 10
Pixels = NDArray[np.uint8]


@dataclass(frozen=True)
class Head:
    middle: int
    eyes: int
    line: int
    box: tuple[int, int, int, int]

    @property
    def tall(self) -> int:
        return self.line - self.eyes

    def across(self, share: float) -> slice:
        half = round(share * self.tall)
        return slice(self.middle - half, self.middle + half)

    @property
    def under_chin(self) -> tuple[slice, slice]:
        return slice(self.eyes + round(0.755 * self.tall), self.line), self.across(0.33)


def find_head(figure: Image.Image, pose: Document) -> Head:
    art = np.asarray(figure.convert("RGB"))
    scale, points = art.shape[1] / pose["width"], pose["points"]
    eyes, line = (round(points[name][1] * scale) for name in ("r_eye", "neck"))
    tall = line - eyes
    band = art[eyes - round(0.1 * tall) : eyes + round(0.75 * tall)].astype(np.float32).mean(2)
    half, nose = round(0.46 * tall), round(points["nose"][0] * scale)

    def differs(x: int) -> float:
        return float(np.abs(band[:, x - half : x] - band[:, x : x + half][:, ::-1]).mean())

    reach = round(0.25 * tall)
    middle = min(range(nose - reach, nose + reach), key=differs)
    top = int(np.flatnonzero((art[: eyes + 1].min(2) < 200).sum(1) > 2)[0])
    top, bottom = max(0, top - round(0.13 * tall)), line + round(0.47 * tall)
    left = middle - (bottom - top) // 2
    return Head(middle, eyes, line, (left, top, left + bottom - top, bottom))


def mirror_better_half(figure: Image.Image, head: Head) -> Image.Image:
    art = np.asarray(figure.convert("RGB")).copy()
    wide = (head.box[2] - head.box[0]) // 2
    left, right = slice(head.middle - wide, head.middle), slice(head.middle, head.middle + wide)

    def mirrored(rows: slice, from_right: bool) -> Pixels:
        source = art[rows, right if from_right else left]
        return np.concatenate(
            [source[:, ::-1], source] if from_right else [source, source[:, ::-1]], axis=1
        )

    rows, cols = head.under_chin
    ears = slice(head.eyes, head.eyes + round(0.5 * head.tall))
    skin = _skin(art[ears])
    beside = round(0.46 * head.tall), round(0.85 * head.tall)
    shows_left = skin[:, head.middle - beside[1] : head.middle - beside[0]].sum()
    shows_right = skin[:, head.middle + beside[0] : head.middle + beside[1]].sum()
    light = art[rows].astype(np.float32).mean(2)
    lit_right = light[:, head.middle : cols.stop].mean() > light[:, cols.start : head.middle].mean()
    neck = mirrored(rows, bool(lit_right))
    upper, whole = slice(head.box[1], head.line), slice(left.start, right.stop)
    both = mirrored(upper, bool(shows_right < shows_left))
    fade = np.ones(both.shape[0], np.float32)
    fade[-SEAM_FADES_OVER:] = np.linspace(1, 0, SEAM_FADES_OVER + 1)[1:]
    share = np.repeat(fade[:, None], both.shape[1], axis=1)
    away = np.abs(np.arange(both.shape[1]) + 0.5 - wide) / head.tall
    crown = head.eyes - round(0.3 * head.tall) - upper.start
    share[:crown] *= np.clip((away - 0.08) / 0.2, 0, 1)
    art[upper, whole] = _mix(art[upper, whole], both, share)
    inner = slice(cols.start - left.start, cols.stop - left.start)
    down = np.clip(np.arange(neck.shape[0]) / SEAM_FADES_OVER, 0, 1) * fade[-neck.shape[0] :]
    width = cols.stop - cols.start
    aside = np.clip(
        (width / 2 - np.abs(np.arange(width) + 0.5 - width / 2)) / SEAM_FADES_OVER, 0, 1
    )
    art[rows, cols] = _mix(art[rows, cols], neck[:, inner], down[:, None] * aside)
    return Image.fromarray(art)


def _mix(below: Pixels, above: Pixels, share: NDArray[np.floating[Any]]) -> Pixels:
    mixed = below + (above.astype(np.float32) - below) * share[..., None]
    return np.rint(mixed).astype(np.uint8)


def _skin(art: Pixels) -> NDArray[np.bool_]:
    red, green, blue = (art[..., i].astype(np.int16) for i in range(3))
    found: NDArray[np.bool_] = (red > 170) & (red - blue > 18) & (red >= green) & (blue < 235)
    return found


def repaint_area(head: Head) -> Image.Image:
    left, top, right, _ = head.box
    scale = HEAD_PIXELS / (right - left)
    mask = np.zeros((HEAD_PIXELS, HEAD_PIXELS), np.uint8)
    mask[: round((head.line - top) * scale)] = 255
    rows, cols = head.under_chin
    mask[
        round((rows.start - top) * scale) :,
        round((cols.start - left) * scale) : round((cols.stop - left) * scale),
    ] = 0
    return Image.fromarray(cv2.GaussianBlur(mask, (0, 0), 8))


def with_small_copy(
    figure: Image.Image, close: Image.Image, box: tuple[int, int, int, int]
) -> Image.Image:
    side = box[2] - box[0]
    edge = Image.new("L", (side, side))
    edge.paste(255, (6, 6, side - 6, side - 12))
    whole = figure.convert("RGB")
    small = close.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
    whole.paste(small, box[:2], edge.filter(ImageFilter.GaussianBlur(4)))
    return whole


def figure_with_head(person: Path, head: Path, settings: Document) -> bytes:
    figure, box = picture(person / "painting.png"), settings["seethrough"]["head_box"]
    return png(with_small_copy(figure, picture(head), box))


def draw_mole(image: Image.Image, eye: tuple[float, float], side: str, size: float) -> Image.Image:
    out = 1 if side == "left" else -1
    x, y, r = eye[0] + out * 0.026 * size, eye[1] + 0.046 * size, 0.0035 * size
    fine = 8
    near = round(x) - 16, round(y) - 16
    dot = Image.new("L", (32 * fine, 32 * fine))
    ImageDraw.Draw(dot).ellipse(
        [((v - n) * fine) for v, n in zip((x - r, y - r, x + r, y + r), near * 2, strict=True)],
        fill=225,
    )
    dot = dot.resize((32, 32), Image.Resampling.LANCZOS)
    alpha = image.getchannel("A") if image.mode == "RGBA" else None
    made = image.convert("RGB")
    made.paste((58, 34, 44), (near[0], near[1], near[0] + 32, near[1] + 32), dot)
    if alpha:
        made.putalpha(alpha)
    return made
