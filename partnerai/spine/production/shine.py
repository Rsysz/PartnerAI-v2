from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .depth import Art, Field
from .restore import spread

SHINE_TOP, SHINE_LOW = -363, -228
SHINE_HALF_WIDTH = 290
STRAND_SIZE = (3, 61)
BRIGHTER_THAN_STRAND = 16
STRANDS_FROM_ABOVE, STRANDS_FROM_BELOW = 52, 60
IRIS_COLOUR, IRIS_DARKNESS = 38, 150
WHITE_TINTED_WITHIN = 9


def off_the_hair(hair: Art, middle: tuple[float, float], unit: float) -> tuple[Art, Art]:
    colour, alpha = hair
    y, x = np.mgrid[: alpha.shape[0], : alpha.shape[1]].astype(np.float32)
    x, y = (x - middle[0]) / unit, (y - middle[1]) / unit
    solid = alpha > 0.78

    band = ((y > SHINE_TOP) & (y < SHINE_LOW)).astype(np.float32)
    band = _blur(band, 12 * unit) * (np.abs(x) < SHINE_HALF_WIDTH)
    light = colour.max(2)
    strand = tuple(max(1, round(some * unit)) for some in STRAND_SIZE)
    dull = cv2.morphologyEx(
        light, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, strand)
    )
    hot = ((light - dull > BRIGHTER_THAN_STRAND) & (band > 0.25) & solid).astype(np.uint8)
    hot = cv2.dilate(hot, np.ones((7, 5), np.uint8))
    smooth = cv2.inpaint(np.clip(colour, 0, 255).astype(np.uint8), hot, 5, cv2.INPAINT_TELEA)
    down = np.clip((y - SHINE_TOP - 30) / 70, 0, 1)[..., None]
    above = np.roll(colour, round(STRANDS_FROM_ABOVE * unit), 0)
    below = np.roll(colour, -round(STRANDS_FROM_BELOW * unit), 0)
    strands = smooth * 0.35 + (above * (1 - down) + below * down) * 0.65
    share = _blur(hot.astype(np.float32), 3)[..., None]
    plain = (colour + (strands - colour) * share).astype(np.float32)
    added = np.clip(colour - plain, 0, 255) * alpha[..., None]
    strength = added.max(2)
    shine = added / np.maximum(strength, 1)[..., None] * 255

    return (_without_slow_shade(plain, solid, x, y, unit), alpha), (
        shine.astype(np.float32), (strength / 255).astype(np.float32)
    )  # fmt: skip


def _without_slow_shade(
    colour: Field, solid: NDArray[np.bool_], x: Field, y: Field, unit: float
) -> Field:
    known, light = solid.astype(np.float32), colour.mean(2) + 1

    def mean(wide: float, high: float) -> Field:
        def soft(some: Field) -> Field:
            made = cv2.GaussianBlur(some, (0, 0), wide * unit, sigmaY=high * unit)
            return np.asarray(made, np.float32)

        return cast(Field, soft(light * known) / np.maximum(soft(known), 1e-3))

    gain = np.clip(mean(90, 95) / np.maximum(mean(16, 9), 1), 0.55, 1.35)
    inside = (np.clip((y + 468) / 50, 0, 1) * np.clip((-148 - y) / 60, 0, 1)
              * np.clip((330 - np.abs(x)) / 60, 0, 1))[..., None]  # fmt: skip
    even = colour * (1 + (gain[..., None] - 1) * inside * 0.9)
    grey = even.mean(2, keepdims=True)
    usual = grey + _blur((even - grey).astype(np.float32), 40 * unit)
    return np.clip(even + (usual - even) * inside * 0.6, 0, 255).astype(np.float32)


def clear_eye(white: Art, iris: Art) -> tuple[Art, Art]:
    colour, alpha = iris
    drawn = (np.ptp(colour, axis=2) > IRIS_COLOUR) | (colour.max(2) < IRIS_DARKNESS)
    drawn &= alpha > 0.47
    own = cv2.morphologyEx(drawn.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    points = np.argwhere(own)[:, ::-1]
    if len(points) < 3:
        return white, iris
    outline = np.zeros(alpha.shape, np.uint8)
    cv2.fillPoly(outline, [cv2.convexHull(points.astype(np.int32))], 255)
    outline = cv2.dilate(outline, np.ones((3, 3), np.uint8)).astype(np.uint8)
    inside = _blur((outline / 255).astype(np.float32), 0.9)

    plain, solid = white
    hidden = cv2.dilate(outline, np.ones((2 * WHITE_TINTED_WITHIN + 1,) * 2, np.uint8)) > 0
    known = (solid > 0.78) & ~hidden & (plain.min(2) > 170)
    if known.any():
        tone = _blur(spread(plain, known), 8)
        share = _blur(hidden.astype(np.float32), 4)[..., None]
        plain = (plain + (tone - plain) * share).astype(np.float32)
    return (plain, solid), (colour, np.minimum(alpha, inside).astype(np.float32))


def _blur(some: Field, sigma: float) -> Field:
    return np.asarray(cv2.GaussianBlur(some, (0, 0), sigma), np.float32)
