import json
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from ..build import read as settings
from ..weights import Document
from .dressing import paintable_region
from .layers import visible_parts
from .restore import COVERED_ABOVE, Field, Mask, Pixels, on_whole_canvas, read, read_run

COLOUR_COUNTS_MORE = 3
ROUNDS = 8
UNUSED_WITH_A_MASK = (0, 0, 1, 1)
NOTCHES_FILLED = 25
EDGE_SOFTNESS = 7
OUTLINE_WIDTH = 5
HER_SKIRT_IS_IN_IT = 0.2


def take_her_skirt_out_of(coat: Path, person: Path) -> bool:
    painting = read(coat / "painting.png")
    assert painting is not None
    size = painting.shape[1], painting.shape[0]
    run = read_run(coat / "layers/full", size)
    if "topwear" not in run:
        return False
    drawn = on_whole_canvas(run["topwear"], size) > COVERED_ABOVE
    seen = visible_parts(person, size, settings(person / "config.json")["assemble"]["plan"])
    skirt, repainted = seen("bottomwear"), paintable_region(person, "coat")
    left_as_it_was = skirt & drawn & ~repainted
    if left_as_it_was.sum() < HER_SKIRT_IS_IN_IT * (skirt & ~repainted).sum():
        return False
    sweater = seen("topwear") | seen("handwear_r") | seen("handwear_l")
    rows, columns = _bounds(drawn)
    coat_only = np.zeros_like(drawn)
    coat_only[rows, columns] = part(
        painting[rows, columns, :3], drawn[rows, columns], sweater[rows, columns],
        left_as_it_was[rows, columns],
    )  # fmt: skip
    give_the_rest_to_the_skirt(coat / "layers/full", coat_only, size)
    return True


def part(painting: Pixels, drawn: Mask, coat: Mask, skirt: Mask) -> Mask:
    colours = cv2.cvtColor(cv2.bilateralFilter(painting, 9, 25, 7), cv2.COLOR_BGR2LAB).astype(float)
    colours[..., 1:] = 128 + (colours[..., 1:] - 128) * COLOUR_COUNTS_MORE
    colours[~drawn] = np.resize(colours[skirt], (int((~drawn).sum()), 3))
    label = np.where(drawn, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
    label[drawn & coat] = cv2.GC_FGD
    label[skirt] = cv2.GC_BGD
    picture = np.clip(colours, 0, 255).astype(np.uint8)
    models = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(picture, label, UNUSED_WITH_A_MASK, *models, ROUNDS, cv2.GC_INIT_WITH_MASK)
    found = _largest((label == cv2.GC_FGD) | (label == cv2.GC_PR_FGD))
    whole = cv2.morphologyEx(found.astype(np.uint8), cv2.MORPH_CLOSE, _disc(NOTCHES_FILLED))
    even = cv2.GaussianBlur(whole.astype(np.float32), (0, 0), EDGE_SOFTNESS) > 0.5
    with_outline: Mask = cv2.dilate(even.astype(np.uint8), _disc(OUTLINE_WIDTH)) > 0
    return with_outline & drawn


def _bounds(mask: Mask) -> tuple[slice, slice]:
    y, x = np.nonzero(mask)
    return slice(int(y.min()), int(y.max()) + 1), slice(int(x.min()), int(x.max()) + 1)


def _disc(width: int) -> Pixels:
    disc: Pixels = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)).astype(np.uint8)
    return disc


def _largest(mask: Mask) -> Mask:
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    largest: Mask = label == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return largest


def give_the_rest_to_the_skirt(run: Path, coat_only: Mask, size: tuple[int, int]) -> None:
    meta = settings(run / "layers.json")
    share = _on_the_canvas_of(meta, coat_only, size)
    coat, skirt = (_whole_layer(run, meta, name) for name in ("topwear", "bottomwear"))
    rest = coat.copy()
    rest[..., 3] = np.round(coat[..., 3] * (1 - share))
    coat[..., 3] = np.round(coat[..., 3] * share)
    in_front = rest[..., 3] > skirt[..., 3]
    skirt[in_front] = rest[in_front]
    for name, art in (("topwear", coat), ("bottomwear", skirt)):
        cv2.imencode(".png", art)[1].tofile(str(run / f"parts/{name}.png"))
        _frame(meta, name).update(left=0, top=0, right=meta["width"], bottom=meta["height"])
    (run / "layers.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def _on_the_canvas_of(meta: Document, mask: Mask, size: tuple[int, int]) -> Field:
    side = max(size)
    square = np.zeros((side, side), np.float32)
    left, top = (side - size[0]) // 2, (side - size[1]) // 2
    square[top : top + size[1], left : left + size[0]] = mask
    small = cv2.resize(square, (meta["width"], meta["height"]), interpolation=cv2.INTER_AREA)
    return cast(Field, small)


def _whole_layer(run: Path, meta: Document, name: str) -> Pixels:
    whole = np.zeros((meta["height"], meta["width"], 4), np.uint8)
    frame, art = _frame(meta, name), read(run / f"parts/{name}.png")
    if art is not None:
        whole[frame["top"] : frame["bottom"], frame["left"] : frame["right"]] = art
    return whole


def _frame(meta: Document, name: str) -> Document:
    return cast(Document, next(one for one in meta["layers"] if one["name"] == name))
