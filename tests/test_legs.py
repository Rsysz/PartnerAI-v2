from typing import Any

import cv2
import numpy as np
import pytest

from partnerai.spine.legs import bend_legs
from partnerai.spine.weights import Document, _place, influences

HIP, KNEE, ANKLE = 900, 560, 200
WIDTH = 120
THIGH, SHIN, FOOT = (540, 940), (194, 580), (0, 260)
TOP_OF_THE_SHOE = 200
Picture = np.ndarray[Any, np.dtype[np.uint8]]


def solid(height: int, left: int = 30, right: int = 90) -> Picture:
    picture = np.zeros((height, WIDTH), np.uint8)
    picture[:, left:right] = 255
    return picture


def shoe_with_a_piece_of_stocking() -> Picture:
    picture = solid(FOOT[1], 10, 110)
    picture[: FOOT[1] - TOP_OF_THE_SHOE] = 0
    cv2.circle(picture, (60, 28), 20, 255, -1)
    picture[40 : FOOT[1] - TOP_OF_THE_SHOE, 58:62] = 255
    return picture


def shin_with_ragged_corners() -> Picture:
    picture = solid(SHIN[1] - SHIN[0])
    picture[-4:, 40:80] = 0
    return picture


def rig() -> Document:
    def region(low: int, high: int, joint: int) -> Document:
        middle = (low + high) / 2 - joint
        return {"width": WIDTH, "height": high - low, "x": -middle, "rotation": 90}

    return {
        "bones": [
            {"name": "root"},
            {"name": "leg_r0", "parent": "root", "y": HIP, "rotation": -90},
            {"name": "leg_r1", "parent": "leg_r0", "x": HIP - KNEE},
            {
                "name": "foot_r",
                "parent": "leg_r1",
                "x": KNEE - ANKLE,
                "inherit": "noRotationOrReflection",
                "rotation": -90,
            },
        ],
        "slots": [
            {"name": "shin_r", "bone": "leg_r1", "attachment": "shin_r"},
            {"name": "foot_r", "bone": "foot_r", "attachment": "foot_r"},
            {"name": "thigh_r", "bone": "leg_r0", "attachment": "thigh_r"},
        ],
        "skins": [
            {
                "name": "default",
                "attachments": {
                    "thigh_r": {"thigh_r": region(*THIGH, HIP)},
                    "shin_r": {"shin_r": region(*SHIN, KNEE)},
                    "foot_r": {"foot_r": region(*FOOT, ANKLE)},
                },
            }
        ],
    }


@pytest.fixture
def bent() -> Document:
    skeleton = rig()
    bend_legs(
        skeleton,
        {
            "thigh_r": solid(THIGH[1] - THIGH[0]),
            "shin_r": shin_with_ragged_corners(),
            "foot_r": shoe_with_a_piece_of_stocking(),
        },
    )
    return skeleton


def drawn_at(skeleton: Document, part: str, knee: float = 0) -> np.ndarray[Any, Any]:
    bones = [b | ({"rotation": knee} if b["name"] == "leg_r1" else {}) for b in skeleton["bones"]]
    places = _place(bones)
    mesh = skeleton["skins"][0]["attachments"][part][part]
    slot = next(slot for slot in skeleton["slots"] if slot["name"] == part)
    bone = [bone["name"] for bone in bones].index(slot["bone"])
    at: Any = np.reshape(mesh["vertices"], (-1, 2)) if influences(mesh) is None else []
    vertices = influences(mesh) or [[(bone, x, y, 1.0)] for x, y in at]
    return np.array(
        [
            np.sum([np.array(places[b].outside(x, y)) * w for b, x, y, w in vertex], axis=0)
            for vertex in vertices
        ]
    )


def edge_at(skeleton: Document, part: str, height: float, knee: float) -> float:
    rest, moved = drawn_at(skeleton, part), drawn_at(skeleton, part, knee)
    left = rest[:, 0] < rest[:, 0].min() + 1
    order = np.argsort(rest[left, 1])
    return float(np.interp(height, rest[left, 1][order], moved[left, 0][order]))


def test_thigh_and_shin_stay_together_when_the_knee_bends(bent: Document) -> None:
    for height in (548, 560, 572):
        thigh, shin = (edge_at(bent, part, height, 30) for part in ("thigh_r", "shin_r"))
        assert thigh == pytest.approx(shin, abs=1.5)


def test_the_shin_reaches_into_the_shoe(bent: Document) -> None:
    top_of_the_shoe = drawn_at(bent, "foot_r")[:, 1].max()
    assert drawn_at(bent, "shin_r")[:, 1].min() < top_of_the_shoe - 25


def test_the_shoe_comes_without_the_piece_of_stocking_that_sticks_to_it(bent: Document) -> None:
    assert drawn_at(bent, "foot_r")[:, 1].max() == pytest.approx(TOP_OF_THE_SHOE, abs=1)


def test_the_ragged_end_of_the_shin_is_not_drawn(bent: Document) -> None:
    uvs = bent["skins"][0]["attachments"]["shin_r"]["shin_r"]["uvs"]
    assert max(uvs[1::2]) * (SHIN[1] - SHIN[0]) < SHIN[1] - SHIN[0] - 4


def test_the_shoe_stays_upright_while_the_shin_leans(bent: Document) -> None:
    rest, moved = (drawn_at(bent, "foot_r", knee) for knee in (0, 30))
    assert moved - moved[0] == pytest.approx(rest - rest[0])
