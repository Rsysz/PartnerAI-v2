"""C2 · Joint placement, draw order and outlines on small painted parts."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from partnerai.spine.production.anatomy import arm_joints, body, bust_points, limbs, rims

POSE = Path(__file__).resolve().parents[1] / "partnerai/spine/production/pose.json"


def drawn(
    rig: Path,
    *parts: tuple[str, int, int, Image.Image],
    size: tuple[int, int] = (64, 96),
    scale: float = 0.5,
) -> Path:
    (rig / "parts").mkdir(parents=True)
    for name, _, _, art in parts:
        art.save(rig / "parts" / f"{name}.png")
    data = {
        "rig_size": size,
        "scale_rig_per_source": scale,
        "parts": [{"name": name, "x": x, "y": y} for name, x, y, _ in parts],
    }
    (rig / "parts.json").write_text(json.dumps(data), encoding="utf-8")
    return rig


def test_the_wrist_turns_where_the_arm_is_narrow(tmp_path: Path) -> None:
    """The palm widens only at the thumb. A pivot there leaves a gap when the hand turns."""
    arm = Image.new("RGBA", (200, 400))
    ImageDraw.Draw(arm).polygon(
        [(80, 0), (120, 0), (112, 290), (150, 320), (150, 390), (88, 390), (88, 290)],
        fill=(90, 90, 90, 255),
    )
    rig = drawn(tmp_path / "rig", ("handwear_r", 0, 0, arm), size=(200, 400), scale=1)
    pose = {
        "width": 200,
        "points": {"r_shoulder": [100, 10], "r_elbow": [100, 150], "r_wrist": [100, 310]},
    }
    x, y = arm_joints(rig, pose)["r_wrist"]
    assert 280 <= y <= 296
    assert x == pytest.approx(100, abs=2)


def test_boots_stay_in_front_of_the_shins_and_ears_turn_with_the_face(tmp_path: Path) -> None:
    leg = [
        {"part": "thigh_r", "from": "legwear", "bone": "leg_r0"},
        {"part": "shin_r", "from": "legwear", "bone": "leg_r1", "joint": "knee"},
        {"part": "foot_r", "from": "shoes", "bone": "leg_r2", "joint": "ankle"},
    ]
    cfg: dict[str, Any] = {
        "bones": [],
        "limbs": {"leg_r": {"segments": leg}},
        "turn": {"depths": {"face": 0.32, "ear_r": 0.88, "hair_front": 1}},
    }
    limbs(cfg, drawn(tmp_path / "rig"))
    assert cfg["limbs"]["leg_r"]["layout"] == {"parts": ["foot_r"], "after": {"part": "shin_r"}}
    assert [s.get("cap_shape") for s in leg] == [None, "disc", "disc"]
    assert cfg["turn"]["depths"] == {"face": 0.32, "ear_r": 0.32, "hair_front": 1}


@pytest.mark.parametrize("off", [3, -3])
def test_knees_keep_the_side_they_were_painted_on(tmp_path: Path, off: int) -> None:
    pose = json.loads(POSE.read_text(encoding="utf-8"))
    legs = Image.new("RGBA", (24, 40))
    ImageDraw.Draw(legs).rectangle([2, 0, 9, 39], fill=(20, 20, 20, 255))
    ImageDraw.Draw(legs).rectangle([14, 0, 21, 39], fill=(20, 20, 20, 255))
    shoes = Image.new("RGBA", (24, 6), (0, 0, 0, 255))
    drawn(tmp_path / "work/rig", ("legwear", 20, 44, legs), ("shoes", 20, 82, shoes))
    bones = [
        {"chain": f"leg_{side}", "points": [[x, 40], [x + off, 60]], "tip": [x, 78]}
        for side, x in (("r", 25.5), ("l", 37.5))
    ]
    cfg: dict[str, Any] = {"bones": bones, "motion": {}}
    body(cfg, tmp_path, pose)
    assert [c["bendPositive"] for c in cfg["constraints"]] == [off < 0] * 2


def test_a_short_top_is_measured_at_the_chest(tmp_path: Path) -> None:
    pose = json.loads(POSE.read_text(encoding="utf-8"))
    shoulder, hip = (
        4 * (pose["points"][f"r_{joint}"][1] * 64 / pose["width"]) for joint in ("shoulder", "hip")
    )
    # The hem ends above the waist.
    chest, end = round(0.25 * (hip - shoulder)), round(0.6 * (hip - shoulder))
    top = Image.new("RGBA", (160, 160))
    ImageDraw.Draw(top).polygon(
        [(48, 0), (16, chest), (40, end), (120, end), (144, chest), (112, 0)],
        fill=(250, 250, 250, 255),
    )
    rig = drawn(tmp_path / "rig", ("topwear", 48, round(shoulder), top), size=(256, 384))
    found = bust_points(rig, pose)
    assert found is not None
    assert abs(found["apex_r"][1] - (round(shoulder) + chest)) <= 2
    # At 128 px wide each apex lies halfway from the centre to the edge.
    assert (found["apex_r"][0], found["apex_l"][0]) == (96, 160)
    assert found["size"] > 0.5


def test_a_bent_elbow_shows_an_outline(tmp_path: Path) -> None:
    # A hanging sleeve 60 px wide with a 4 px outline.
    art = np.zeros((300, 100, 4), np.uint8)
    art[:, 20:80], art[:, 24:76] = (20, 20, 40, 255), (200, 180, 160, 255)
    image = Image.fromarray(art)
    bones = [
        {"chain": "sleeve_r", "points": [[50, 0], [50, 100], [50, 200]], "tip": [50, 290]},
        {"chain": "leg_r", "points": [[50, 0], [50, 100]], "tip": [50, 200]},
    ]
    arm = [
        {"part": "upperarm_r", "from": "handwear_r", "bone": "sleeve_r0"},
        {"part": "forearm_r", "from": "handwear_r", "bone": "sleeve_r1", "joint": "elbow"},
    ]
    leg = [
        {"part": "shin_r", "from": "legwear", "bone": "leg_r0"},
        {"part": "foot_r", "from": "legwear", "bone": "leg_r1", "joint": "ankle"},
    ]
    caps = tmp_path / "caps"
    rig = drawn(tmp_path / "rig", ("handwear_r", 0, 0, image), ("legwear", 0, 0, image))
    rims(
        {"bones": bones, "limbs": {"arm_r": {"segments": arm}, "leg_r": {"segments": leg}}},
        rig,
        caps,
    )
    assert [p.name for p in caps.iterdir()] == ["forearm_r.png"]  # No line over the boot.
    assert (arm[1]["cap"], "cap" in leg[1]) == ("caps/forearm_r.png", False)
    with Image.open(caps / "forearm_r.png") as im:
        cap = np.array(im)
    assert cap.shape[:2] == (60, 60)  # rig-c rejects even a 1 px error for a 30 px radius.
    assert cap[1, 30, :3].max() < 60  # The upper arc takes the outline colour.
    assert cap[..., 3].max() < 255  # Opaque pixels show through when straight.
    assert not (cap[12:, 30, 3].any() or cap[32:, :, 3].any())  # Keep the centre and lower half.
