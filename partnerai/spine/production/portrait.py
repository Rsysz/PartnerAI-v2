"""C1 · Her head, painted once more on its own.

In the whole figure a head is about 330 px high, too few for clean lashes and hair. So the square
around it is enlarged and repainted at `CLOSE`. See-through splits that picture, the skeleton
shows its layers, and the figure only gets a small copy.

Before that, the half where the hair covers the ear is mirrored. A head that is the same on both
sides turns equally well to both sides, and no ear has to be invented while it turns.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from ..validation import Document
from .painting import picture, png

CLOSE = 1280
"""Pixels of the square that See-through works on."""
FADE = 10
Pixels = NDArray[np.uint8]


@dataclass(frozen=True)
class Head:
    """Rows and columns of the figure. `tall` goes from the eyes to the shoulder line, and all
    other lengths follow from it."""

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
        """The neck or a collar."""
        return slice(self.eyes + round(0.755 * self.tall), self.line), self.across(0.33)


def find(figure: Image.Image, pose: Document) -> Head:
    """Where the head is. The pose is known, and the hair may be higher or wider."""
    art = np.asarray(figure.convert("RGB"))
    scale, points = art.shape[1] / pose["width"], pose["points"]
    eyes, line = (round(points[name][1] * scale) for name in ("r_eye", "neck"))
    tall = line - eyes
    # The axis of the face is where the picture agrees best with its own mirror image.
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


def even(figure: Image.Image, head: Head) -> Image.Image:
    """The figure with one half of the head on both sides. The neck or the collar comes from the
    half without the shadow of the hair, and below the shoulder line nothing changes."""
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
    # The seams fade over a few rows, or a line stays across the shoulders and the collar.
    fade = np.ones(both.shape[0], np.float32)
    fade[-FADE:] = np.linspace(1, 0, FADE + 1)[1:]
    share = np.repeat(fade[:, None], both.shape[1], axis=1)
    # A shine exactly on the axis would turn into a jewel. There the hair stays as it is.
    away = np.abs(np.arange(both.shape[1]) + 0.5 - wide) / head.tall
    crown = head.eyes - round(0.3 * head.tall) - upper.start
    share[:crown] *= np.clip((away - 0.08) / 0.2, 0, 1)
    art[upper, whole] = _mix(art[upper, whole], both, share)
    inner = slice(cols.start - left.start, cols.stop - left.start)
    down = np.clip(np.arange(neck.shape[0]) / FADE, 0, 1) * fade[-neck.shape[0] :]
    width = cols.stop - cols.start
    aside = np.clip((width / 2 - np.abs(np.arange(width) + 0.5 - width / 2)) / FADE, 0, 1)
    art[rows, cols] = _mix(art[rows, cols], neck[:, inner], down[:, None] * aside)
    return Image.fromarray(art)


def _mix(below: Pixels, above: Pixels, share: NDArray[np.floating[Any]]) -> Pixels:
    mixed = below + (above.astype(np.float32) - below) * share[..., None]
    return np.rint(mixed).astype(np.uint8)


def _skin(art: Pixels) -> NDArray[np.bool_]:
    red, green, blue = (art[..., i].astype(np.int16) for i in range(3))
    found: NDArray[np.bool_] = (red > 170) & (red - blue > 18) & (red >= green) & (blue < 235)
    return found


def area(head: Head) -> Image.Image:
    """What to repaint, on the enlarged square: all above the shoulders. The collar keeps its
    cloth, or its colour would drift away from the rest of the garment."""
    left, top, right, _ = head.box
    scale = CLOSE / (right - left)
    mask = np.zeros((CLOSE, CLOSE), np.uint8)
    mask[: round((head.line - top) * scale)] = 255
    rows, cols = head.under_chin
    mask[
        round((rows.start - top) * scale) :,
        round((cols.start - left) * scale) : round((cols.stop - left) * scale),
    ] = 0
    return Image.fromarray(cv2.GaussianBlur(mask, (0, 0), 8))


def into(figure: Image.Image, close: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """The figure with a small copy of the repainted head."""
    side = box[2] - box[0]
    edge = Image.new("L", (side, side))
    edge.paste(255, (6, 6, side - 6, side - 12))
    whole = figure.convert("RGB")
    small = close.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
    whole.paste(small, box[:2], edge.filter(ImageFilter.GaussianBlur(4)))
    return whole


def small(person: Path, head: Path, settings: Document) -> bytes:
    """Her figure with this head, for rig-c, which knows nothing of the large one."""
    figure, box = picture(person / "painting.png"), settings["seethrough"]["head_box"]
    return png(into(figure, picture(head), box))


def mole(image: Image.Image, eye: tuple[float, float], side: str, size: float) -> Image.Image:
    """A mole under the outer corner of her `left` or `right` eye. `eye` is the middle of the
    iris, and `size` the side of the square around her head. The image model would put a mole on
    either cheek or on both."""
    out = 1 if side == "left" else -1  # her left is on the right of the picture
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
