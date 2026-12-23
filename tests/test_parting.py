import json

import cv2
import numpy as np

from partnerai.spine.production.parting import give_the_rest_to_the_skirt, part
from partnerai.spine.production.restore import on_whole_canvas, read_run

NAVY, BLACK, BUTTON = (70, 48, 46), (42, 36, 38), (30, 40, 60)
SIZE = (300, 240)


def box(top, bottom, left, right):
    mask = np.zeros(SIZE, bool)
    mask[top:bottom, left:right] = True
    return mask


BODY, SKIRT = box(20, 120, 60, 180), box(120, 270, 40, 200)
JACKET, OPENING = box(20, 220, 60, 180), box(150, 220, 98, 142)
LEFT_AS_IT_WAS = box(240, 270, 40, 200)


def painted():
    noise = np.random.default_rng(1).normal(0, 3, (*SIZE, 1))
    picture = np.full((*SIZE, 3), 255.0)
    picture[SKIRT] = BLACK
    picture[JACKET & ~OPENING] = NAVY
    picture[box(130, 138, 100, 108)] = BUTTON
    return np.clip(picture + noise, 0, 255).astype(np.uint8)


def test_a_dark_jacket_comes_off_a_dark_skirt():
    found = part(painted(), BODY | JACKET | SKIRT, BODY, LEFT_AS_IT_WAS)
    core = cv2.erode((JACKET & ~OPENING).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    assert found[core].all()
    assert not found[235:].any()
    assert not found[box(180, 230, 112, 128)].any()
    assert found[SKIRT & ~JACKET].mean() < 0.1


def test_every_pixel_keeps_an_owner(tmp_path):
    height, width = SIZE
    together = np.dstack([painted(), np.where(JACKET | SKIRT, 255, 0).astype(np.uint8)])
    square = np.zeros((height, height, 4), np.uint8)
    square[:, (height - width) // 2 : (height + width) // 2] = together
    (tmp_path / "parts").mkdir()
    whole = {"left": 0, "top": 0, "right": height, "bottom": height}
    empty = {"left": 0, "top": 0, "right": 10, "bottom": 10}
    for name, art in (("topwear", square), ("bottomwear", np.zeros((10, 10, 4), np.uint8))):
        cv2.imencode(".png", art)[1].tofile(str(tmp_path / f"parts/{name}.png"))
    layers = [{"name": "topwear", **whole}, {"name": "bottomwear", **empty}]
    meta = {"width": height, "height": height, "layers": layers}
    (tmp_path / "layers.json").write_text(json.dumps(meta), encoding="utf-8")
    coat = JACKET & ~OPENING
    give_the_rest_to_the_skirt(tmp_path, coat, (width, height))
    run = read_run(tmp_path, (width, height))
    top, bottom = (
        on_whole_canvas(run[name], (width, height)) for name in ("topwear", "bottomwear")
    )
    assert np.array_equal(top > 40, coat)
    assert np.array_equal(bottom > 40, (JACKET | SKIRT) & ~coat)
