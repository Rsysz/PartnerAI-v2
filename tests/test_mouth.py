"""C2 · Read the sliders on a small rig with three painted expressions."""

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from partnerai.spine.build import CLOTHES, COMPILED, Built, rebuild, write
from partnerai.spine.mesh import Array, Mesh, turning
from partnerai.spine.mouth import HIGH
from partnerai.spine.texture import pack
from partnerai.spine.weights import Document, _place

SCALE = 0.37


def painting(smile: bool = False) -> Image.Image:
    """A thin stroke that may have a separate, darker shadow below it."""
    art = np.zeros((48, 144, 4), np.uint8)
    x = np.arange(12, 133)
    y = 13 + (10 if smile else 2) * (1 - ((x - 72) / 60) ** 2)
    cv2.polylines(
        art, [np.c_[x, y.round()].astype(np.int32)], False, (90, 43, 45, 255), 2, cv2.LINE_AA
    )
    if not smile:
        cv2.ellipse(art, (72, 37), (15, 2), 0, 0, 360, (64, 32, 36, 150), -1, cv2.LINE_AA)
    return Image.fromarray(art)


def build(folder: Path) -> Built:
    project, stage = folder / "project", folder / "stage"
    compiled = project / COMPILED
    compiled.mkdir(parents=True)
    (project / CLOTHES).parent.mkdir(parents=True)
    stage.mkdir()
    bones = [
        {"name": "root"}, {"name": "hip", "parent": "root"},
        {"name": "chest", "parent": "hip", "y": 160},
        {"name": "head", "parent": "chest", "y": 220},
        {"name": "eye_r", "parent": "head", "x": -50},
        {"name": "eye_l", "parent": "head", "x": 50},
        {"name": "mouth", "parent": "head", "y": -65, "rotation": 12},
    ]  # fmt: skip
    slots = [
        {"name": part, "attachment": part, "bone": bone}
        for part, bone in (("topwear", "chest"), ("face", "head"), ("mouth", "mouth"))
    ]
    skin = {part: {part: {"width": 240, "height": 260}} for part in ("topwear", "face")}
    closed = {"width": 144 * SCALE, "height": 48 * SCALE, "rotation": -12}
    smile = Mesh({**closed, "path": "smile"}, 6, _place(bones)).json()
    skin["mouth"] = {
        "mouth": closed,
        "happy_mouth": smile,
        "surprised_mouth": {**closed, "height": 88 * SCALE},
    }
    write(
        compiled / "skeleton.json",
        {
            "skeleton": {"spine": "4.3.13"},
            "bones": bones,
            "slots": slots,
            "skins": [{"name": "default", "attachments": skin}],
        },
    )
    write(
        project / CLOTHES,
        {
            "sets": {
                "happy": {"slots": {"mouth": "happy_mouth"}},
                "surprised": {"slots": {"mouth": "surprised_mouth"}},
                "mask": {"hides": ["mouth"]},
            }
        },
    )
    (compiled / "skeleton.atlas").write_text("skeleton.png\nsize: 8, 8\n", encoding="utf-8")
    Image.new("RGBA", (8, 8)).save(compiled / "skeleton.png")
    opened = np.zeros((88, 144, 4), np.uint8)
    cv2.ellipse(opened, (72, 44), (48, 32), 0, 0, 360, (116, 41, 52, 255), -1, cv2.LINE_AA)
    pack(
        {
            "mouth": painting(),
            "smile": painting(True),
            "surprised_mouth": Image.fromarray(opened),
            **{part: Image.new("RGBA", (120, 130), "white") for part in ("face", "topwear")},
        },
        compiled,
    )
    return rebuild(project, stage)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Built:
    return build(tmp_path_factory.mktemp("mouth"))


def test_each_expression_shows_only_its_own_inside(made: Built) -> None:
    slots = made.skeleton["slots"]
    assert slots[-2:] == [
        {"name": part, "bone": "mouth", "attachment": "mouth"} for part in ("mouth_in", "mouth")
    ]
    sets = made.sets["sets"]
    assert sets["happy"]["slots"]["mouth_in"] == "happy_mouth"
    assert sets["surprised"]["slots"]["mouth_in"] is None
    assert "mouth_in" in sets["mask"]["hides"]
    inside = made.skeleton["skins"][0]["attachments"]["mouth_in"]
    assert {item["path"] for item in inside.values()} == {"mouth_in"}
    assert made.checks["pictures"] == 6


def pose(
    rig: Document,
    slot: str,
    name: str,
    opening: float,
    rounding: float = 0,
    yaw: float = 0,
    pitch: float = 0,
) -> Array:
    item = rig["skins"][0]["attachments"][slot][name]
    at = np.array(item["vertices"])
    for clip, time, mix in (
        ("mouth_y", opening, 1),
        ("mouth_x", rounding, opening),
        ("head_x", 0.5 + yaw / 2, 1),
        ("head_y", 0.5 - pitch / 2, 1),
    ):
        tracks = rig["animations"][clip]["attachments"]["default"][slot][name]
        for before, after in pairwise(tracks["deform"]):
            if time <= after["time"]:
                share = (time - before["time"]) / (after["time"] - before["time"])
                for key, weight in ((before, 1 - share), (after, share)):
                    if "vertices" in key:
                        at += mix * weight * np.array(key["vertices"])
                break
    return at.reshape(-1, 2) @ turning(12).T / SCALE


def test_the_cut_follows_the_ink_and_the_corners_come_in(made: Built) -> None:
    def inside(opening: float, rounding: float) -> Array:
        return pose(made.skeleton, "mouth_in", "mouth", opening, rounding)

    closed = inside(0, 0)
    width = np.ptp(closed[:, 0])
    assert width == pytest.approx(120, abs=4)
    assert 7 < closed[:, 1].min() < closed[:, 1].max() < 12, "the line, far above the shadow"
    a, o = inside(1, 0), inside(1, 1)
    assert np.ptp(a[:, 0]) == pytest.approx(0.76 * width, abs=0.01)
    assert np.ptp(o[:, 0]) == pytest.approx(0.4 * width, abs=0.01)
    assert np.ptp(a[:, 1]) == pytest.approx(HIGH * 1.12 * width, abs=1)
    assert np.ptp(o[:, 1]) == pytest.approx(np.ptp(o[:, 0]), rel=0.05), "round"
    np.testing.assert_allclose(inside(0, 1), closed)


def test_the_two_lips_meet_the_inside_without_folding_even_in_a_turn(made: Built) -> None:
    rig = made.skeleton
    skin = rig["skins"][0]["attachments"]
    for name in ("mouth", "happy_mouth"):
        for yaw, pitch in ((0, 0), (-1, 1), (1, 1), (0.7, -0.5)):
            for opening in (0, 0.07, 0.5, 0.73, 1):
                for rounding in (0, 0.4, 1):
                    lips, inside = (
                        pose(rig, slot, name, opening, rounding, yaw, pitch)
                        for slot in ("mouth", "mouth_in")
                    )
                    for slot, at in (("mouth", lips), ("mouth_in", inside)):
                        triangles = np.array(skin[slot][name]["triangles"]).reshape(-1, 3)
                        a, b, c = at[triangles].transpose(1, 0, 2)
                        area = np.linalg.det(np.stack([b - a, c - a], 1))
                        assert area.max() < 1e-6
                        if slot == "mouth_in":
                            assert (area.min() < -1) == (opening > 0)
                    uv = np.array(skin["mouth_in"][name]["uvs"]).reshape(-1, 2)
                    rim = inside[(uv[:, 1] == uv[:, 1].min()) | (uv[:, 1] == uv[:, 1].max())]
                    distance = np.linalg.norm(rim[:, None] - lips, axis=2).min(1)
                    assert distance.max() < 0.001
                    if yaw:
                        assert np.sign(inside[:, 0].mean()) == np.sign(yaw)


def test_a_painted_open_mouth_closes_towards_the_upper_lip_then_opens_again(made: Built) -> None:
    rest, quiet, loud = [
        pose(made.skeleton, "mouth", "surprised_mouth", level) for level in (0, 0.2, 1)
    ]
    np.testing.assert_allclose(rest, loud)
    assert np.ptp(rest[:, 1]) == pytest.approx(88, abs=0.01)
    assert np.ptp(quiet[:, 1]) == pytest.approx(0.45 * 88, abs=0.01)
    assert quiet[:, 1].mean() > rest[:, 1].mean() + 10
