from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from .layers import visible_parts
from .restore import COVERED_ABOVE, Layer, Mask, Pixels, Size, on_whole_canvas, read, read_run

SCRAP_SHARE = 0.02
TINTED_GROUND = 48
NEEDS_A_LINE = 90
LINE_BGR = (104, 84, 96)
LINE_WIDTH = 1.6
SOFT_RIM = 13


def only_clothes(
    person: Path, painting: Path, run: Path, plan: Sequence[Sequence[str]], parts: Collection[str]
) -> bytes:
    base = cast(Pixels, read(person / "painting.png"))[..., :3]
    size = base.shape[1], base.shape[0]
    found, hers = read_run(run, size), visible_parts(person, size, plan)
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
    size = painting.shape[1], painting.shape[0]
    worn = _worn(layers, size)
    share = (worn / 255)[..., None].astype(np.float32)
    gone = cv2.dilate(gone.astype(np.uint8), np.ones((SOFT_RIM, SOFT_RIM), np.uint8)) > 0
    gone &= ~stays
    ink = (255 - painting.astype(np.int16)).max(-1)
    rest = base.copy()
    rest[gone] = painting[gone]
    rest[gone & _white_around(ink <= TINTED_GROUND)] = 255
    mixed = painting * share + rest * (1 - share)
    return _outline(np.clip(np.round(mixed), 0, 255).astype(np.uint8), worn, rest)


def _worn(layers: Mapping[str, Layer], size: Size) -> Pixels:
    worn = np.zeros(size[::-1], np.uint8)
    for layer in layers.values():
        alpha = on_whole_canvas(layer, size)
        _, label, stats, _ = cv2.connectedComponentsWithStats((alpha > 40).astype(np.uint8))
        area = stats[:, cv2.CC_STAT_AREA]
        keep = area >= SCRAP_SHARE * area[1:].sum()
        keep[0] = False
        worn = np.maximum(worn, np.where(keep[label], alpha, 0).astype(np.uint8))
    return worn


def _white_around(white: Mask) -> Mask:
    _, label = cv2.connectedComponents(white.astype(np.uint8), connectivity=4)
    border = np.unique(np.r_[label[0], label[-1], label[:, 0], label[:, -1]])
    return np.isin(label, border[border > 0]) & white


def _outline(picture: Pixels, worn: Pixels, rest: Pixels) -> Pixels:
    solid = worn > COVERED_ABOVE
    soft = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 2)
    inner = cv2.distanceTransform((soft > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    ground = _white_around((255 - rest.astype(np.int16)).max(-1) <= TINTED_GROUND) & ~solid
    near = cv2.dilate(ground.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ink = (255 - picture.astype(np.int16)).max(-1).astype(np.uint8)
    dark = cv2.dilate(np.where(solid, ink, 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    light, cloth = (
        cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
        for mask in (solid & (dark < NEEDS_A_LINE), solid)
    )
    bare = np.clip(2 * light / np.maximum(cloth, 1e-3) - 0.5, 0, 1)
    line = np.clip(LINE_WIDTH + 0.5 - np.abs(inner - LINE_WIDTH), 0, 1) * near * bare
    line = (line * (soft > 0.5))[..., None]
    drawn = picture * (1 - line) + np.array(LINE_BGR, np.float32) * line
    return np.clip(np.round(drawn), 0, 255).astype(np.uint8)
