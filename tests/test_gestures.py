import copy
from itertools import pairwise

import pytest

from partnerai.spine.book import BOOK, REACH, Gesture, arc, blinks
from partnerai.spine.gestures import Arm, Curve, add_gestures, tracks_of
from partnerai.spine.weights import Document, Placed, _place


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
        assert spine(rows, t) == pytest.approx(1 + curve.at(t)[0], abs=5e-5)


def test_sum_preserves_values_and_both_speeds_between_different_keys() -> None:
    a = Curve(arc(0.3, 0.7, 4))
    b = Curve([(0, 0), (0.15, -1), (0.5, 2), (1, 0)])
    total = a.added_to(b)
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
    bones, places = figure()
    for name, gesture in BOOK.items():
        tracks = tracks_of(gesture, bones, 100, places)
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


def test_no_part_of_a_gesture_ends_before_the_others_or_jumps() -> None:
    bones, places = figure()
    for name, gesture in BOOK.items():
        for part, keys in gesture.items():
            times = [key[0] for key in keys]
            assert times == sorted(set(times)), (name, part)
        for bone, some in tracks_of(gesture, bones, 100, places).items():
            turn = some.get("rotate")
            if turn and "finger" not in bone:
                for i in range(int(turn.keys[-1][0] * 60)):
                    assert abs(turn.at(i / 60)[2]) < 1000, (name, bone, i / 60)


def test_the_dance_plants_a_foot_before_the_weight_goes_onto_it() -> None:
    dance = {part: Curve(keys) for part, keys in BOOK["dance"].items()
             if part.startswith(("foot_", "lift_"))}  # fmt: skip
    for i in range(int(8.75 * 60)):
        t = i / 60
        up = {side: dance[f"lift_{side}"].at(t)[0] for side in "rl"}
        assert min(up.values()) < 1e-6, "one foot always stands"
        for side in "rl":
            if abs(dance[f"foot_{side}"].at(t)[2]) > 1e-3:
                assert up[side] > 0, "a foot on the ground does not slide"


def test_a_low_elbow_brings_the_hand_up_in_front_and_a_high_one_beside_the_body() -> None:
    bones, places = figure()
    for side, way in (("r", -1), ("l", 1)):
        arm = Arm(side, bones, places, 100)
        for name, (*_, elbow) in REACH.items():
            _, bend, _ = arm.turns_to_reach(name)
            outward = bend * way
            assert -270 <= outward <= 90 if elbow == "low" else -90 <= outward <= 270, name


def test_fingers_follow_each_other_and_an_arm_takes_the_short_way() -> None:
    bones, places = figure()
    curl: Gesture = {"fingers_r": [(0, 0), (0.5, 1), (2, 0)]}
    tracks = tracks_of(curl, bones, 100, places)
    halfway = [tracks[f"finger_r{i}"]["scalex"].at(0.3)[0] / share
               for i, share in enumerate((0.2, 0.36, 0.36, 0.36))]  # fmt: skip
    assert halfway == sorted(halfway, reverse=True), "the little finger leads"
    arm: Gesture = {"hand_l": [(0, None), (1, "sky"), (2, "cheek"), (3, None)]}
    turns = [key[1] for key in tracks_of(arm, bones, 100, places)["sleeve_l0"]["rotate"].keys]
    assert all(abs(b - a) <= 180 for a, b in pairwise(turns[:-1]))


def test_one_finger_moves_alone_and_its_last_joint_the_most() -> None:
    bones, places = figure()
    for i, name in enumerate(("thumb", "index", "middle", "ring")):
        tracks = tracks_of({f"{name}_r": [(0, 0), (0.5, 1), (1, 0)]}, bones, 100, places)
        joints = [f"finger_r{i}{joint}" for joint in ("", "_1", "_2")]
        assert set(tracks) == set(joints)
        shorter = [-min(key[1] for key in tracks[joint]["scalex"].keys) for joint in joints]
        assert shorter == sorted(shorter) and shorter[0] > 0


def test_a_shoulder_rises_with_a_raised_arm_and_stays_for_a_low_one() -> None:
    bones, places = figure()
    for side in "rl":
        raised, low = (
            tracks_of({f"{side}0": [(0, 0), (1, turn), (2, 0)]}, bones, 100, places)
            for turn in (150, 20)
        )
        assert raised[f"shoulder_{side}_aim"]["translatey"].at(1)[0] == pytest.approx(60)
        assert low[f"shoulder_{side}_aim"]["translatey"].at(1)[0] == 0
    both = tracks_of({"shoulders": [(0, 0), (1, 0.8), (2, 0)]}, bones, 100, places)
    assert [both[f"shoulder_{side}_aim"]["translatey"].at(1)[0] for side in "rl"] == [80, 80]


def test_a_knee_bends_while_the_foot_stays_and_one_leg_can_be_tucked() -> None:
    bones, places = figure()
    bent = tracks_of({"knee_r": [(0, 0), (1, 0.05), (2, 0)]}, bones, 100, places)
    assert set(bent) == {"leg_r0", "leg_r1"}
    assert bent["leg_r0"]["scalex"].at(1)[0] == bent["leg_r1"]["scalex"].at(1)[0] > 0
    tucked = tracks_of({"tuck_l": [(0, 0), (1, 0.1), (2, 0)]}, bones, 100, places)
    assert set(tucked) == {"ankle_l_ik", "leg_l0", "leg_l1"}
    assert tucked["ankle_l_ik"]["translatey"].at(1)[0] == pytest.approx(10)
    toes = tracks_of({"toes": [(0, 0), (1, 0.2), (2, 0)]}, bones, 100, places)
    assert {name: set(some) for name, some in toes.items()} == {
        "foot_r": {"scaley"}, "foot_l": {"scaley"},
    }  # fmt: skip


def test_a_sign_without_its_picture_is_left_out() -> None:
    bones, _ = figure()
    hands: Document = {f"hand_{s}": {f"hand_{s}": {}} for s in "rl"}
    hands |= {f"hand_{s}_shape": {f"fist_hand_{s}": {}} for s in "rl"}
    rig: Document = {
        "bones": list(bones.values()),
        "skins": [{"name": "default", "attachments": hands}],
        "slots": [{"name": n} for n in hands],
    }
    some = {name: BOOK[name] for name in ("cheer", "peace")}
    assert add_gestures(copy.deepcopy(rig), 100, some) == ["cheer"]
    hands["hand_r_shape"]["peace_hand_r"] = {}
    assert add_gestures(rig, 100, some) == ["cheer", "peace"]
    shown = rig["animations"]["peace"]["slots"]["hand_r_shape"]["attachment"]
    assert [key["name"] for key in shown] == ["peace_hand_r", None]


def figure() -> tuple[dict[str, Document], dict[str, Placed]]:
    rows = [("root", "", 0, 0, 0), ("hip", "root", 0, 52, 0), ("chest", "hip", 0, 20, 0)]
    rows += [("head", "chest", 0, 12, 0), ("mouth", "head", 0, 2, 0)]
    rows += [(f"{name}_aim", "root", 0, 0, 0) for name in ("head", "body", "gaze", "lids")]
    for side, way in (("r", -1), ("l", 1)):
        rows += [
            (f"eye_{side}", "head", 2 * way, 6, 0), (f"brow_{side}", "head", 2 * way, 8, 0),
            (f"ankle_{side}_ik", "root", 4 * way, 4, 0),
            (f"leg_{side}0", "hip", 4 * way, 0, -90), (f"leg_{side}1", f"leg_{side}0", 24, 0, 0),
            (f"sleeve_{side}0", "chest", 8 * way, 7, -90 + 25 * way),
            (f"sleeve_{side}1", f"sleeve_{side}0", 14, 0, 0),
            (f"sleeve_{side}2", f"sleeve_{side}1", 12, 0, 0),
        ]  # fmt: skip
        rows += [(f"foot_{side}", f"leg_{side}1", 24, 0, 0)]
        rows += [(f"shoulder_{side}_aim", "root", 0, 0, 0)]
        rows += [(f"finger_{side}{i}", f"sleeve_{side}2", 4, 0, 20 * i - 40) for i in range(4)]
        rows += [
            (f"finger_{side}{i}_{joint}", f"finger_{side}{i}" + "_1" * (joint - 1), 3, 0, 0)
            for i in range(4)
            for joint in (1, 2)
        ]
    bones: dict[str, Document] = {
        name: {"name": name, "x": x, "y": y, "rotation": turn, "length": 9}
        | ({"parent": parent} if parent else {})
        for name, parent, x, y, turn in rows
    }
    return bones, dict(zip(bones, _place(list(bones.values())), strict=True))


def test_reach_shape_and_draw_order_on_one_arm() -> None:
    rig: Document = {
        "bones": [
            {"name": "hip"},
            {"name": "head_aim", "parent": "hip"},
            {"name": "sleeve_r0", "parent": "hip", "y": 30, "rotation": -90},
            {"name": "sleeve_r1", "parent": "sleeve_r0", "x": 20},
            {"name": "sleeve_r2", "parent": "sleeve_r1", "x": 15, "length": 10},
        ],
        "skins": [{"name": "default", "attachments": {"hand_r_shape": {"fist_hand_r": {}}}}],
        "slots": [
            {"name": n} for n in ("upperarm_r", "forearm_r", "hand_r", "hand_r_shape", "topwear")
        ],
    }
    pose: Gesture = {
        "hands": [(0, None), (1, "side"), (2, None)],
        "shape_r": [(1, "fist"), (2, "")],
        "front": [(1, "r"), (2, "")],
    }
    assert add_gestures(rig, 100, {"pose": pose}) == ["pose"]
    clip = rig["animations"]["pose"]
    assert [k["value"] for k in clip["bones"]["sleeve_r0"]["scalex"]] == [1, 0.94, 1]
    assert clip["bones"]["sleeve_r1"]["rotate"][1]["value"] != 0
    assert [k["name"] for k in clip["slots"]["hand_r_shape"]["attachment"]] == ["fist_hand_r", None]
    assert [k["value"] for k in clip["slots"]["hand_r"]["alpha"]] == [1, 0, 1]
    assert clip["drawOrder"] == [
        {
            "time": 1,
            "offsets": [
                {"slot": name, "offset": 1} for name in ("forearm_r", "hand_r", "hand_r_shape")
            ],
        },
        {"time": 2},
    ]


def test_the_back_of_the_hand_shows_unless_the_hand_is_raised() -> None:
    shapes = {f"{name}_hand_r": {"width": 9, "height": 9} for name in ("back", "fist")}
    rig: Document = {
        "bones": [
            {"name": "hip"},
            {"name": "chest", "parent": "hip", "y": 25},
            {"name": "eye_r", "parent": "chest", "x": -3, "y": 30},
            {"name": "head_aim", "parent": "hip"},
            {"name": "sleeve_r0", "parent": "hip", "x": -8, "y": 40, "rotation": -90},
            {"name": "sleeve_r1", "parent": "sleeve_r0", "x": 20},
            {"name": "sleeve_r2", "parent": "sleeve_r1", "x": 15, "length": 10},
        ],
        "skins": [{"name": "default", "attachments": {"hand_r_shape": shapes}}],
        "slots": [{"name": "hand_r", "attachment": "hand_r"}, {"name": "hand_r_shape"}],
    }
    wave = [(0, None), (1, "hail"), (2, "hail"), (3, None)]
    book: dict[str, Gesture] = {
        "wave": {"hand_r": wave},
        "touch": {"hand_r": [(0, None), (1, "heart"), (2, None)]},
        "cheer": {"hand_r": wave, "shape_r": [(0.6, "fist"), (2.4, "")]},
        "shrug": {"shape_r": [(1, "palm"), (2, "")], "head": [(0, 0), (3, 0)]},
        "other": {"hand_r": wave, "shape_r": [(0.6, "claw"), (2.4, "")]},
    }
    assert add_gestures(rig, 100, book) == list(book)
    assert rig["slots"][0]["color"] == "ffffff00"
    assert rig["slots"][1]["attachment"] == "back_hand_r"
    shown = {}
    for name, clip in rig["animations"].items():
        slots = clip.get("slots", {})
        shown[name] = (
            [(k["time"], k["name"]) for k in slots["hand_r_shape"]["attachment"]] if slots else []
        )
        alpha = [k["value"] for k in slots["hand_r"]["alpha"]] if slots else [0]
        assert alpha == [0, *(int(not picture) for _, picture in shown[name])]
    back, fist = "back_hand_r", "fist_hand_r"
    assert shown == {
        "wave": [(0.5, None), (2.5, back)],
        "touch": [],
        "cheer": [(0.5, fist), (2.4, back)],
        "shrug": [(1, None), (2, back)],
        "other": [(0.5, None), (2.5, back)],
    }
    turn = rig["animations"]["wave"]["bones"]["sleeve_r2"]["scaley"]
    assert [(k.get("time", 0), k["value"]) for k in turn] == [
        (0, 1), (0.4, 1), (0.5, 0.25), (0.6, 1), (2.4, 1), (2.5, 0.25), (2.6, 1), (3, 1),
    ]  # fmt: skip
    assert "scaley" not in rig["animations"]["touch"]["bones"].get("sleeve_r2", {})


def test_a_hand_on_its_way_to_her_body_stays_in_sight_and_beside_her_hip() -> None:
    names = [
        "hair",
        "hand_r",
        "hand_r_shape",
        "forearm_r",
        "upperarm_r",
        "thigh_r",
        "bottomwear",
        "topwear",
        "face",
    ]
    rig: Document = {
        "bones": [
            {"name": "hip"},
            {"name": "chest", "parent": "hip", "y": 25},
            {"name": "eye_r", "parent": "chest", "x": -3, "y": 30},
            {"name": "head_aim", "parent": "hip"},
            {"name": "sleeve_r0", "parent": "hip", "x": -8, "y": 40, "rotation": -90},
            {"name": "sleeve_r1", "parent": "sleeve_r0", "x": 20},
            {"name": "sleeve_r2", "parent": "sleeve_r1", "x": 15, "length": 10},
        ],
        "skins": [{"name": "default", "attachments": {}}],
        "slots": [{"name": name} for name in names],
    }
    book: dict[str, Gesture] = {
        "touch": {"hand_r": [(0, None), (1, "heart"), (2, "belly"), (3, None)]},
        "wave": {"hand_r": [(0, None), (1, "hail"), (3, None)]},
    }
    assert add_gestures(rig, 100, book) == ["touch", "wave"]
    assert [slot["name"] for slot in rig["slots"]] == [
        "hair", "thigh_r", "bottomwear", "hand_r", "hand_r_shape", "forearm_r", "upperarm_r",
        "topwear", "face",
    ]  # fmt: skip
    fore = {name: rig["animations"][name]["bones"]["sleeve_r1"] for name in book}
    keys = {k.get("time", 0): k["value"] for k in fore["touch"]["scalex"]}
    assert keys == {0: 1, 0.5: 0.6, 1: 1, 2: 1, 2.5: 0.6, 3: 1}
    assert "scalex" not in fore["wave"]
