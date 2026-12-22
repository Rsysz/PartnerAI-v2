"""C2 · Check the gesture book and read its Spine curves independently."""

from itertools import pairwise

import pytest

from partnerai.spine.gestures import BOOK, Curve, Gesture, arc, blinks, gestures, score
from partnerai.spine.weights import Document


def bezier(a: float, b: float, c: float, d: float, s: float) -> float:
    r = 1 - s
    return r**3 * a + 3 * r**2 * s * b + 3 * r * s**2 * c + s**3 * d


def spine(rows: list[Document], time: float) -> float:
    for start, end in pairwise(rows):
        a, b = start.get("time", 0), end["time"]
        if time > b:
            continue
        x, y = start["value"], end["value"]
        if "curve" not in start:
            return float(x + (y - x) * (time - a) / (b - a))
        t1, v1, t2, v2 = start["curve"]
        low, high = 0.0, 1.0
        for _ in range(50):
            mid = (low + high) / 2
            if bezier(a, t1, t2, b, mid) < time:
                low = mid
            else:
                high = mid
        return bezier(x, v1, v2, y, (low + high) / 2)
    return float(rows[-1]["value"])


def test_spine_curve_matches_at_fifty_moments() -> None:
    curve = Curve([(0, 0), (0.3, 1), (0.9, 2), (1.2, 2), (1.8, 0, -2, 0)])
    rows = curve.json(base=1)
    assert "time" not in rows[0] and "curve" not in rows[2]
    for i in range(50):
        t = 1.8 * i / 49
        # Spine controls are rounded to four decimals.
        assert spine(rows, t) == pytest.approx(1 + curve.at(t)[0], abs=5e-5)


def test_sum_preserves_values_and_both_speeds_between_different_keys() -> None:
    a = Curve(arc(0.3, 0.7, 4))
    b = Curve([(0, 0), (0.15, -1), (0.5, 2), (1, 0)])
    total = a.plus(b)
    assert [k[0] for k in total.keys] == [0, 0.15, 0.3, 0.5, 0.7, 1]
    for i in range(101):
        t = i / 100
        expected = tuple(x + y for x, y in zip(a.at(t), b.at(t), strict=True))
        assert total.at(t) == pytest.approx(expected, abs=1e-12)


def test_speed_is_continuous_through_keys_and_zero_at_reversals() -> None:
    curve = Curve([(0, 0), (0.3, 1), (1, 2), (1.5, -1)])
    assert curve.at(0.3)[1] > 0
    assert curve.at(1)[1] == 0
    for t, _, before, after in curve.keys:
        assert before == after
        assert curve.at(t - 1e-8)[2] == pytest.approx(before, abs=1e-6)
        assert curve.at(t + 1e-8)[1] == pytest.approx(after, abs=1e-6)


def test_blinks_repeat_exactly() -> None:
    expected = [
        (0, 0), (0.07, 1), (0.12, 1), (0.27, 0),
        (1, 0), (1.07, 1), (1.12, 1), (1.27, 0),
    ]  # fmt: skip
    assert blinks(0, 1) == blinks(0, 1) == expected


def test_only_alive_loops_away_from_rest() -> None:
    assert list(BOOK) == ["alive", "nod", "bow", "jump"]
    names = ["root", "head", "head_aim", "body_aim", "gaze_aim", "lids_aim"]
    for side in "rl":
        names.extend([f"brow_{side}", f"ankle_{side}_ik", f"leg_{side}0", f"leg_{side}1"])
        names.extend(f"sleeve_{side}{i}" for i in range(3))
    bones: dict[str, Document] = {name: {"name": name, "length": 20} for name in names}
    for name, gesture in BOOK.items():
        tracks = score(gesture, bones, 100, {})
        assert tracks
        for some in tracks.values():
            for curve in some.values():
                start, end = curve.keys[0], curve.keys[-1]
                assert start[0] == 0 and start[1:] == end[1:]
                if name == "alive":
                    assert end[0] == 20
                else:
                    assert start[1:] == (0, 0, 0)
    assert BOOK["alive"]["head"][0][1] == 0.5


def test_reach_shape_and_draw_order_on_one_arm() -> None:
    rig: Document = {
        "bones": [
            {"name": "hip"},
            {"name": "head_aim", "parent": "hip"},
            {"name": "sleeve_r0", "parent": "hip", "y": 30, "rotation": -90},
            {"name": "sleeve_r1", "parent": "sleeve_r0", "x": 20},
            {"name": "sleeve_r2", "parent": "sleeve_r1", "x": 15, "length": 10},
        ],
        "skins": [{"name": "default", "attachments": {"hand_r": {"fist_hand_r": {}}}}],
        "slots": [{"name": n} for n in ("upperarm_r", "forearm_r", "hand_r", "topwear")],
    }
    pose: Gesture = {
        "hands": [(0, None), (1, "waist"), (2, None)],
        "shape_r": [(1, "fist"), (2, "")],
        "front": [(1, "r"), (2, "")],
    }
    assert gestures(rig, 100, {"pose": pose}) == ["pose"]
    clip = rig["animations"]["pose"]
    assert [k["value"] for k in clip["bones"]["sleeve_r0"]["scalex"]] == [1, 0.86, 1]
    assert clip["bones"]["sleeve_r1"]["rotate"][1]["value"] != 0
    assert [k["name"] for k in clip["slots"]["hand_r"]["attachment"]] == ["fist_hand_r", "hand_r"]
    assert clip["drawOrder"] == [
        {
            "time": 1,
            "offsets": [{"slot": "forearm_r", "offset": 1}, {"slot": "hand_r", "offset": 1}],
        },
        {"time": 2},
    ]
