"""A top and a replacement coat on the same grid, at rest and during a jump."""

import math
from copy import deepcopy

import pytest

from partnerai.spine import weights

APEX, STEP = 300, 20
GRID = [(x, y) for x in range(-220, 221, STEP) for y in range(60, 441, STEP)]
POINTS = [*GRID, (-101.5, 250)]
HIP, CHEST, RIGHT, LEFT = range(5, 9)
BONES = [
    {"name": "root"},
    {"name": "hip", "parent": "root", "y": 100},
    {"name": "chest", "parent": "hip", "y": 100},
    {"name": "boob_r", "parent": "chest", "x": -101.5, "y": 100, "rotation": -90},
    {"name": "boob_l", "parent": "chest", "x": 101.5, "y": 100, "rotation": -90},
    *(
        {"name": f"turn_topwear_{name}", "parent": name}
        for name in ("hip", "chest", "boob_r", "boob_l")
    ),
]


def mesh(base):
    """rig-c gives only the base mesh two disjoint circles and leaves hip pull at the shoulders."""
    placed = weights._place(BONES)
    data = []
    for x, y in POINTS:
        distance = math.hypot(abs(x) - 101.5, y - APEX)
        share = max(0, 1 - distance / 78) if base else 0
        hip = min(1, max(0.2, (280 - y) / 60)) * (1 - share)
        parts = {HIP: hip, CHEST: 1 - share - hip, RIGHT if x < 0 else LEFT: share}
        data.append(sum(w > 0 for w in parts.values()))
        for bone, w in parts.items():
            if w > 0:
                data.extend((bone, *placed[bone].inside(x, y), w))
    return {"type": "mesh", "uvs": [0] * (2 * len(POINTS)), "vertices": data}


@pytest.fixture
def rig():
    attachments = {
        "topwear": {"topwear": mesh(True), "coat_topwear": mesh(False)},
        "bottomwear": {"bottomwear": mesh(False)},
    }
    return {"bones": deepcopy(BONES), "skins": [{"attachments": attachments}]}


def positions(mesh, lift):
    placed = weights._place(BONES)
    result = {}
    for point, vertex in zip(POINTS, weights.influences(mesh), strict=True):
        x = y = 0
        for bone, lx, ly, w in vertex:
            bx, by = placed[bone].outside(lx, ly)
            x += w * bx
            y += w * (by + lift.get(bone, 0))
        result[point] = (x, y)
    return result


def rise(mesh, lift):
    return {at: y - at[1] for at, (_, y) in positions(mesh, lift).items()}


def folds(mesh):
    # The chest rises halfway, and the apexes rise another 106 px relative to it.
    now = positions(mesh, {CHEST: 53, RIGHT: 159, LEFT: 159})
    return any(now[x, y + STEP][1] <= now[x, y][1] for x, y in GRID if (x, y + STEP) in now)


def test_the_mesh_does_not_fold_over_in_a_jump(rig):
    tops = rig["skins"][0]["attachments"]["topwear"]
    assert folds(tops["topwear"])
    weights.soften(rig)
    for mesh in tops.values():
        assert not folds(mesh)


def test_the_coat_moves_with_the_top_below_it(rig):
    tops = rig["skins"][0]["attachments"]["topwear"]
    lift = {RIGHT: 60, LEFT: 60, CHEST: 30}
    assert rise(tops["coat_topwear"], lift)[-100, APEX] < 30
    weights.soften(rig)
    top, coat = (rise(tops[name], lift) for name in ("topwear", "coat_topwear"))
    assert top[-100, APEX] > 55
    assert coat == pytest.approx(top, abs=1)


def test_the_shoulders_follow_the_chest_and_the_hem_follows_the_hip(rig):
    weights.soften(rig)
    for mesh in rig["skins"][0]["attachments"]["topwear"].values():
        hip = rise(mesh, {HIP: 40})
        chest = rise(mesh, {CHEST: 40, RIGHT: 40, LEFT: 40})
        for x, y in GRID:
            if y >= APEX:
                assert hip[x, y] == pytest.approx(0, abs=1e-3)
                assert chest[x, y] == pytest.approx(40)
            if y <= APEX - 160:
                assert hip[x, y] == pytest.approx(40)
                assert chest[x, y] == pytest.approx(0, abs=1e-3)
        # Halfway to the waist, half the original hip fraction remains after the apex share.
        assert hip[-101.5, 250] == pytest.approx(40 * (1 - 0.67) * 0.5 * 0.5)


def test_the_two_sides_blend_across_the_middle(rig):
    weights.soften(rig)
    for mesh in rig["skins"][0]["attachments"]["topwear"].values():
        right = rise(mesh, {RIGHT: 100})
        assert right[0, APEX] == pytest.approx(33.98 / 2)
        assert right[-40, APEX] == pytest.approx(65.8 / (1 + math.exp(-80 / 30)))


def test_the_slot_can_supply_one_apex_per_mesh_on_a_larger_rig(rig):
    # Twice the spacing makes 100 px above each apex read as 50 px on the profile.
    rig["bones"][3]["x"], rig["bones"][4]["x"] = -203, 203
    tops = rig["skins"][0]["attachments"]["topwear"]
    for mesh, bone in zip(tops.values(), (RIGHT, LEFT), strict=True):
        mesh.update(uvs=[0, 0], vertices=[1, bone, -100, 0, 1])
    weights.soften(rig)
    chest = next(i for i, bone in enumerate(rig["bones"]) if bone["name"] == "chest")
    for mesh, bone in zip(tops.values(), (RIGHT, LEFT), strict=True):
        (vertex,) = weights.influences(mesh)
        shares = {index: w for index, _, _, w in vertex}
        # The tiny weight on the far side is dropped and the other two are normalized.
        assert shares == pytest.approx({chest: 0.25, bone: 0.75}, abs=0.001)
        assert sum(shares.values()) == pytest.approx(1)


def test_no_vertex_moves_at_rest(rig):
    attachments = rig["skins"][0]["attachments"]
    untouched = deepcopy(attachments["bottomwear"])
    assert weights.soften(rig) == ["topwear/topwear", "topwear/coat_topwear"]
    assert attachments["bottomwear"] == untouched
    for mesh in attachments["topwear"].values():
        for point, at in positions(mesh, {}).items():
            assert at == pytest.approx(point, abs=1e-3)


@pytest.mark.parametrize("missing", ["chest", "boob_r", "boob_l"])
def test_a_rig_without_a_chest_is_left_alone(rig, missing):
    for bone in rig["bones"]:
        if bone["name"] == missing:
            bone["name"] = "other"
        if bone.get("parent") == missing:
            bone["parent"] = "other"
    before = deepcopy(rig)
    assert weights.soften(rig) == []
    assert rig == before
