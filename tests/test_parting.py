import cv2
import numpy as np

from partnerai.spine.production.parting import part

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
