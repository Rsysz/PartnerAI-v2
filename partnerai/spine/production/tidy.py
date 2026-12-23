"""C1 · Keeps only the clothes from a painting that was made for them.

The model paints more than it was asked for: another skirt below the hem, a scrap beside the
shoulder, white fur without an outline on a white ground. Later steps take every visible colour
from the painting, so all of that would become part of the clothes. What See-through did not
recognize as the clothes goes back to how she looks without them.
"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from .layers import visible
from .restore import SOLID, Layer, Mask, Pixels, Size, read, read_run, whole

SCRAP = 0.02
"""Smaller than this share of its part, a piece on its own is a scrap."""
PALE = 48
"""A ground with less ink than this is only tinted."""
LIGHT = 90
"""An edge with less ink than this needs a line, or it is lost on the white ground."""
LINE = (104, 84, 96)
"""Blue, green, red. A dark mauve like the other outlines, but softer on fur."""
WIDTH = 1.6
RIM = 13


def only_clothes(
    person: Path, painting: Path, run: Path, plan: Sequence[Sequence[str]], parts: Collection[str]
) -> bytes:
    """The painting of the person with these parts of another one, and nothing else of it."""
    base = cast(Pixels, read(person / "painting.png"))[..., :3]
    size = base.shape[1], base.shape[0]
    found, hers = read_run(run, size), visible(person, size, plan)
    names = [part for part, _, _ in plan]
    clothes = {part: found[tag] for part, _, tag in plan if part in parts and tag in found}
    picture = tidy(
        cast(Pixels, read(painting))[..., :3],
        base,
        clothes,
        np.any([hers(part) for part in names if part in parts], axis=0),
        np.any([hers(part) for part in names if part not in parts], axis=0),
    )
    return cv2.imencode(".png", picture)[1].tobytes()


def tidy(
    painting: Pixels, base: Pixels, layers: Mapping[str, Layer], gone: Mask, stays: Mask
) -> Pixels:
    """`layers` are the clothes that See-through found. In `base`, her painting without them,
    `gone` is what they replace and `stays` is everything else of her."""
    size = painting.shape[1], painting.shape[0]
    worn = _worn(layers, size)
    share = (worn / 255)[..., None].astype(np.float32)
    # Below the old clothes the base knows nothing, so there the new painting has to do.
    # The soft rim of the old clothes goes with them.
    gone = cv2.dilate(gone.astype(np.uint8), np.ones((RIM, RIM), np.uint8)) > 0
    gone &= ~stays
    ink = (255 - painting.astype(np.int16)).max(-1)
    rest = base.copy()
    rest[gone] = painting[gone]
    rest[gone & _outside(ink <= PALE)] = 255
    mixed = painting * share + rest * (1 - share)
    return _outline(np.clip(np.round(mixed), 0, 255).astype(np.uint8), worn, rest)


def _worn(layers: Mapping[str, Layer], size: Size) -> Pixels:
    worn = np.zeros(size[::-1], np.uint8)
    for layer in layers.values():
        alpha = whole(layer, size)
        _, label, stats, _ = cv2.connectedComponentsWithStats((alpha > 40).astype(np.uint8))
        area = stats[:, cv2.CC_STAT_AREA]
        keep = area >= SCRAP * area[1:].sum()
        keep[0] = False
        worn = np.maximum(worn, np.where(keep[label], alpha, 0).astype(np.uint8))
    return worn


def _outside(white: Mask) -> Mask:
    """White that reaches the border of the painting."""
    _, label = cv2.connectedComponents(white.astype(np.uint8), connectivity=4)
    border = np.unique(np.r_[label[0], label[-1], label[:, 0], label[:, -1]])
    return np.isin(label, border[border > 0]) & white


def _outline(picture: Pixels, worn: Pixels, rest: Pixels) -> Pixels:
    """Close the edge of light clothes against the ground with a thin line."""
    solid = worn > SOLID
    # A smooth edge first: See-through works at half the size and leaves steps.
    soft = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 2)
    inner = cv2.distanceTransform((soft > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    ground = _outside((255 - rest.astype(np.int16)).max(-1) <= PALE) & ~solid
    near = cv2.dilate(ground.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # The lightest ink within the width of a line: is there already one?
    ink = (255 - picture.astype(np.int16)).max(-1).astype(np.uint8)
    dark = cv2.dilate(np.where(solid, ink, 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    # Only the clothes themselves count. Beyond their edge everything is light.
    light, cloth = (
        cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
        for mask in (solid & (dark < LIGHT), solid)
    )
    bare = np.clip(2 * light / np.maximum(cloth, 1e-3) - 0.5, 0, 1)
    line = np.clip(WIDTH + 0.5 - np.abs(inner - WIDTH), 0, 1) * near * bare
    line = (line * (soft > 0.5))[..., None]
    drawn = picture * (1 - line) + np.array(LINE, np.float32) * line
    return np.clip(np.round(drawn), 0, 255).astype(np.uint8)
