from pathlib import Path
from typing import cast

import cv2
import numpy as np

from ..build import read as settings
from .layers import visible_parts
from .restore import COVERED_ABOVE, Field, Mask, Pixels, on_whole_canvas, read, read_run

SAME_CLOTH_WITHIN = 60
FOLDS_IGNORED = 6
SMUDGES_FILLED = 31
SHADE_OF_THE_LAPEL = 14


def show_her_own_sweater_in_the_opening(coat: Path, person: Path) -> None:
    painting, hers = read(coat / "painting.png"), read(person / "painting.png")
    assert painting is not None and hers is not None
    size = painting.shape[1], painting.shape[0]
    drawn = on_whole_canvas(read_run(coat / "layers/full", size)["topwear"], size) > COVERED_ABOVE
    seen = visible_parts(person, size, settings(person / "config.json")["assemble"]["plan"])
    painting[..., :3] = with_her_own_sweater(
        painting[..., :3], hers[..., :3], drawn & seen("topwear")
    )
    cv2.imencode(".png", painting)[1].tofile(str(coat / "painting.png"))


def with_her_own_sweater(painting: Pixels, hers: Pixels, shared: Mask) -> Pixels:
    inside = opening(painting, hers, shared)
    depth = cv2.distanceTransform((inside | ~shared).astype(np.uint8), cv2.DIST_L2, 5)
    share = np.where(inside, np.clip(depth / SHADE_OF_THE_LAPEL, 0, 1), 0)[..., None]
    mixed: Pixels = np.round(hers * share + painting * (1 - share)).astype(np.uint8)
    return mixed


def opening(painting: Pixels, hers: Pixels, shared: Mask) -> Mask:
    differs = np.linalg.norm(_cloth_colour(painting) - _cloth_colour(hers), axis=2)
    same = (shared & (differs < SAME_CLOTH_WITHIN)).astype(np.uint8)
    _, label, stats, _ = cv2.connectedComponentsWithStats(same)
    if len(stats) == 1:
        return np.zeros_like(shared)
    largest = (label == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SMUDGES_FILLED, SMUDGES_FILLED))
    whole = cv2.morphologyEx(largest, cv2.MORPH_CLOSE, disc)
    edges, _ = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled: Mask = cv2.drawContours(np.zeros_like(whole), edges, -1, 1, -1) > 0
    return filled & shared


def _cloth_colour(picture: Pixels) -> Field:
    lab = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB).astype(np.float32)
    return cast(Field, cv2.GaussianBlur(lab, (0, 0), FOLDS_IGNORED))
