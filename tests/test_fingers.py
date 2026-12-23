from typing import Any

import cv2
import numpy as np
import pytest

from partnerai.spine.fingers import add_fingers
from partnerai.spine.weights import Document, _place, influences

SIZE = 160
PALM, WRIST = (80, 100), (80, 150)
TIPS = {"thumb": (16, 104), "index": (34, 30), "middle": (80, 12), "little": (126, 30)}


def drawn(*, spread: bool = True) -> np.ndarray[Any, np.dtype[np.uint8]]:
    hand = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(hand, PALM, 30, 255, -1)
    cv2.line(hand, PALM, WRIST, 255, 30)
    for tip in TIPS.values() if spread else ():
        cv2.line(hand, PALM, tip, 255, 11)
    return hand


def rig(*names: str) -> Document:
    items = {n: {"width": SIZE, "height": SIZE, "x": 70, "rotation": -90} for n in names}
    return {
        "bones": [
            {"name": "root"},
            {"name": "sleeve_r2", "parent": "root", "y": -70, "rotation": 90, "length": 60},
        ],
        "slots": [{"name": "hand_r", "bone": "sleeve_r2", "attachment": names[0]}],
        "skins": [{"name": "default", "attachments": {"hand_r": items}}],
    }


def vertices(skeleton: Document, name: str, turned: str = "") -> list[tuple[float, float]]:
    bones = [
        bone | ({"rotation": bone.get("rotation", 0) + 40} if bone["name"] == turned else {})
        for bone in skeleton["bones"]
    ]
    places = _place(bones)
    mesh = skeleton["skins"][0]["attachments"]["hand_r"][name]
    return [
        tuple(np.sum([np.array(places[b].outside(x, y)) * w for b, x, y, w in vertex], axis=0))
        for vertex in influences(mesh)
    ]


def joints(hand: str) -> list[str]:
    return [f"{hand}{i}{joint}" for i in range(4) for joint in ("", "_1", "_2")]


def test_four_fingers_get_bones_and_the_thumb_comes_first() -> None:
    skeleton = rig("hand_r")
    add_fingers(skeleton, {"hand_r": drawn()})
    new = [bone for bone in skeleton["bones"] if bone["name"].startswith("finger")]
    assert [bone["name"] for bone in new] == joints("finger_r")
    assert {bone["parent"] for bone in new[::3]} == {"sleeve_r2"}
    assert [bone["parent"] for bone in new[1:3]] == ["finger_r0", "finger_r0_1"]
    places = _place(skeleton["bones"])[-12:]
    for bone, place, tip in zip(new[2::3], places[2::3], TIPS.values(), strict=True):
        assert place.outside(bone["length"], 0) == pytest.approx(
            (_middle(tip)[0], _middle(tip)[1]), abs=12
        )


def test_bending_one_finger_leaves_the_palm_and_the_others() -> None:
    skeleton = rig("hand_r")
    add_fingers(skeleton, {"hand_r": drawn()})
    rest, bent = (np.array(vertices(skeleton, "hand_r", turned)) for turned in ("", "finger_r3"))
    moved = np.hypot(*(bent - rest).T)
    assert moved.max() > 25
    x, y = rest.T
    assert moved[x < 0].max() < 1e-6, "thumb and index stay"
    assert moved[y < -35].max() < 1e-6, "so does the wrist"


def test_the_last_joint_moves_only_the_finger_tip() -> None:
    skeleton = rig("hand_r")
    add_fingers(skeleton, {"hand_r": drawn()})
    rest, *bent = (
        np.array(vertices(skeleton, "hand_r", turned))
        for turned in ("", "finger_r2", "finger_r2_1", "finger_r2_2")
    )
    moving = [(np.hypot(*(some - rest).T) > 0.5).sum() for some in bent]
    assert moving[0] > moving[1] > moving[2] > 0


def test_a_sleeve_in_front_bends_the_same_and_another_shape_stays_whole() -> None:
    fist = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(fist, PALM, 34, 255, -1)
    cuffed = drawn()
    cv2.line(cuffed, (62, 150), (98, 150), 255, 6)
    skeleton = rig("hand_r", "coat_hand_r", "fist_hand_r")
    add_fingers(skeleton, {"hand_r": drawn(), "coat_hand_r": cuffed, "fist_hand_r": fist})
    items = skeleton["skins"][0]["attachments"]["hand_r"]
    assert items["coat_hand_r"]["type"] == "mesh" and "type" not in items["fist_hand_r"]


def test_a_closed_hand_gets_no_bones() -> None:
    skeleton = rig("hand_r")
    add_fingers(skeleton, {"hand_r": drawn(spread=False)})
    assert len(skeleton["bones"]) == 2


def _middle(pixel: tuple[int, int]) -> tuple[float, float]:
    return pixel[0] - SIZE / 2, SIZE / 2 - pixel[1]


def test_the_back_of_the_hand_has_fingers_of_its_own() -> None:
    skeleton = rig("hand_r")
    back = {"width": SIZE, "height": SIZE, "x": 70, "rotation": -90}
    skeleton["slots"].append({"name": "hand_r_shape", "bone": "sleeve_r2"})
    skins = skeleton["skins"][0]["attachments"]
    skins["hand_r_shape"] = {"back_hand_r": back, "fist_hand_r": dict(back)}
    fist = np.zeros_like(drawn())
    fist[60:140, 60:140] = 255
    art = {"hand_r": drawn(), "back_hand_r": drawn()[:, ::-1], "fist_hand_r": fist}
    add_fingers(skeleton, art)
    names = [bone["name"] for bone in skeleton["bones"][2:]]
    assert names == joints("finger_r") + joints("knuckle_r")
    palm, other = (
        _place(skeleton["bones"])[names.index(n) + 2] for n in ("finger_r0", "knuckle_r0")
    )
    assert palm.x == pytest.approx(-other.x, abs=2)
    assert skins["hand_r_shape"]["back_hand_r"]["type"] == "mesh"
    assert "type" not in skins["hand_r_shape"]["fist_hand_r"]
