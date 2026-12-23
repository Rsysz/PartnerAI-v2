from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from PIL import Image

from partnerai.spine.book import BOOK, BREATH_S
from partnerai.spine.eyes import Eye
from partnerai.spine.gestures import (
    LONGEST_CURVE_S,
    Curve,
    add_gestures,
    enliven,
    split_long_curves,
)
from partnerai.spine.head import Face
from partnerai.spine.mesh import Array, Mesh, Sheet
from partnerai.spine.relief import FULL_TRAVEL, Body, Shoulder, standing_height
from partnerai.spine.shape import Frame
from partnerai.spine.weights import Document, _place


def test_split_preserves_the_outline_uvs_and_weights() -> None:
    places = _place([{"name": "root"}, {"name": "right", "parent": "root", "x": 8}])
    square = {
        "type": "mesh",
        "uvs": [0, 0, 1, 0, 1, 1, 0, 1],
        "triangles": [0, 1, 2, 0, 2, 3],
        "vertices": [
            1, 0, 0, 0, 1,
            1, 1, 0, 0, 1,
            1, 1, 0, 8, 1,
            1, 0, 0, 8, 1,
        ],
    }  # fmt: skip
    mesh = Mesh(square, 0, places)
    mesh.bisect_long_edges(3)
    assert len(mesh.at) == 25 and len(mesh.triangles) == 32
    rim = mesh.boundary_points()
    assert len(rim) == 16
    for a, b in rim:
        assert np.linalg.norm(mesh.at[a] - mesh.at[b]) == 2
        assert any(mesh.at[a, i] == mesh.at[b, i] in (0, 8) for i in (0, 1))
    np.testing.assert_array_equal(mesh.uvs, mesh.at / 8)
    for (x, _), weights in zip(mesh.at, mesh.weights, strict=True):
        assert weights.get(0, 0) == 1 - x / 8
        assert weights.get(1, 0) == x / 8
    saved = mesh.json()
    assert saved["hull"] == 16
    restored = Mesh(saved, 0, places)
    np.testing.assert_array_equal(restored.at, mesh.at)
    np.testing.assert_array_equal(restored.uvs, mesh.uvs)
    assert restored.weights == mesh.weights


def test_near_draws_back_to_front_and_keeps_ties_in_order() -> None:
    mesh = Mesh({"width": 4, "height": 2}, 0, _place([{"name": "root"}]))
    mesh.grid(2)
    original = mesh.triangles.copy()
    mesh.draw_near_last(np.array([3.0, 1, 0, 3, 1, 0]))
    assert mesh.triangles == [original[i] for i in (2, 3, 0, 1)]
    mesh.draw_near_last(np.zeros(6))
    assert mesh.triangles == [original[i] for i in (2, 3, 0, 1)]


def test_only_coarse_edges_are_cut() -> None:
    mesh = Mesh({"width": 8, "height": 8}, 0, _place([{"name": "root"}]))
    mesh.grid(4)
    mesh.bisect_long_edges(100, lambda a, b: a[:, 0] * b[:, 0] < 0)
    assert len(mesh.at) == 9
    mesh.bisect_long_edges(100, lambda a, b: (a[:, 0] > 0) | (b[:, 0] > 0))
    assert (mesh.at[9:, 0] > 0).all() and len(mesh.at) > 200
    np.testing.assert_allclose(mesh.at, (mesh.uvs - 0.5) * [8, -8])


def test_zero_turn_leaves_the_torso_in_place() -> None:
    points = np.array([[-20.0, 0], [20, 0], [0, -25], [0, 15], [1, -5]])
    face = Face([np.array([-8.0, 0]), np.array([8.0, 0])], points)
    np.testing.assert_allclose(face.place(*face.seat(points)), points, atol=1e-9)
    body = Body(np.array([0.0, -25]), np.array([0.0, 5]), [], 1, points)
    depth = body.depth(points, body.rows, body.half)
    move, scale = body.twist(points, depth, 0)
    np.testing.assert_array_equal(move, np.zeros_like(points))
    np.testing.assert_array_equal(scale, np.ones(len(points)))
    move, scale = body.bend(points, depth, 0)
    np.testing.assert_array_equal(np.round(move, 3), np.zeros_like(points))
    np.testing.assert_array_equal(np.round(scale, 4), np.ones(len(points)))


def test_the_deepest_bow_never_folds_the_belly() -> None:
    height = np.arange(0.0, 370, 5)
    outline = np.array([[side * 190.0, y] for side in (-1, 1) for y in height])
    apexes = [np.array([side * 97.0, 130]) for side in (-1, 1)]
    body = Body(np.array([0.0, 0]), np.array([0.0, 182]), apexes, 100, outline)
    for column in (0.0, 60, 97):
        points = np.stack([np.full(len(height), column), height], 1)
        depth = body.depth(points, body.rows, body.half)
        move, _ = body.bend(points, depth, FULL_TRAVEL["body_y"][1])
        assert (np.diff(points[:, 1] + move[:, 1]) > 0).all()


class Painted(Sheet):
    def __init__(self, x: Array, y: Array) -> None:
        self.at = np.stack([x, -y], 1)
        self.known = {(round(a), round(b)) for a, b in self.at}

    def opaque_points(self) -> Array:
        return self.at

    def opaque_share(self, at: Array) -> float:
        return float(np.mean([(round(a), round(b)) in self.known for a, b in at]))


FLAT = Frame(np.zeros(2), 1, np.array([1.0, 0]), np.array([0.0, -1]))


def test_a_shoulder_rises_without_the_neck_the_waist_or_the_other_side() -> None:
    neck, joint, waist = np.array([0.0, 100.0]), np.array([-50.0, 105.0]), np.array([0.0, 0.0])
    at = np.array([joint, neck, waist, (50.0, 105.0), (-60.0, 105.0)])
    shoulder = Shoulder(neck, joint, waist)
    up, down = (shoulder.sink(at, np.zeros(len(at)), much)[0] for much in (-1, 1))
    assert up[0, 1] > 15 and -15 < down[0, 1] < -5
    assert up[0, 0] > 0, "a raised shoulder comes closer to the neck"
    assert np.abs(up[1:4]).max() < 0.5
    assert up[4] == pytest.approx(up[0]), "the arm goes along in one piece"


def eye() -> tuple[Eye, Array, Array]:
    x, y = (some.ravel().astype(float) for some in np.meshgrid(range(70, 201), range(-90, 60)))
    t = (x - 135) / 60
    top, low = -40 * (1 - t**2), 32 * (1 - t**2)
    white = (np.abs(t) < 1) & (y >= top) & (y <= low)
    lash = (np.abs(t) < 1.05) & (
        ((y > top - 14) & (y <= top)) | (abs(y - top + 38) < 2) | ((y > low) & (y < low + 4))
    )
    pictures = [Painted(x[some], y[some]) for some in (white, lash)]
    return Eye(FLAT, *pictures), pictures[0].at, pictures[1].at


def test_a_closed_eye_hides_the_white_behind_one_almost_straight_line() -> None:
    lids, white, _ = eye()
    line = lids.shut
    assert 0 < line[len(line) // 2] - max(line[0], line[-1]) < 20, "it hangs, but is not hollow"
    assert np.abs(np.diff(line, 2)).max() < 0.1
    shut = -(white + lids.close_eyeball(white, 1))[:, 1]
    assert (shut <= np.interp(white[:, 0], lids.x, line) + 0.5).all()
    half = -(white + lids.close_eyeball(white, 0.5))[:, 1]
    assert np.ptp(half) > 0.35 * np.ptp(white[:, 1])
    np.testing.assert_allclose(lids.close_eyeball(white, 0), 0 * white, atol=1e-9)


def test_the_lashes_part_from_the_crease_as_they_come_down() -> None:
    lids, _, _ = eye()
    mesh = Mesh({"width": 131, "height": 150, "x": 135, "y": 15}, 0, _place([{"name": "root"}]))
    corners = mesh.at.copy()
    crease = lids.lay_lash_mesh(mesh)
    np.testing.assert_allclose(mesh.at.min(0), corners.min(0), atol=0.5)
    middle = np.abs(mesh.at[:, 0] - 135) < 10
    above = middle & (crease > 0.9) & (np.abs(mesh.at[:, 1] - 78) < 4)
    below = middle & (crease == 0) & (np.abs(mesh.at[:, 1] - 45) < 4)
    fell = -lids.close_lashes(mesh.at, crease, 1)[:, 1]
    assert above.any() and below.any()
    assert 2 < fell[above].max() < fell[below].min() - 4, "the lid shows between the two"
    for part in (crease > 0, crease == 0):
        for much in (0.25, 0.5, 0.75, 1):
            gone = mesh.at + lids.close_lashes(mesh.at, crease, much)
            for x in np.unique(mesh.at[middle, 0]):
                column = part & (mesh.at[:, 0] == x)
                order = np.argsort(mesh.at[column, 1], kind="stable")
                assert (np.diff(gone[column, 1][order]) > -1e-6).all()


def test_enliven_adds_controls_in_place_and_leaves_the_picture_alone() -> None:
    atlas = "skeleton.png\nface\nbounds:0,0,48,48\ntopwear\nbounds:0,48,48,48"
    rig: Document = {
        "bones": [
            {"name": "root"},
            {"name": "hip", "parent": "root"},
            {"name": "chest", "parent": "hip", "y": 24},
            {"name": "head", "parent": "chest", "y": 48},
            {"name": "eye_r", "parent": "head", "x": -8},
            {"name": "eye_l", "parent": "head", "x": 8},
        ],
        "slots": [
            {"name": "topwear", "bone": "chest", "attachment": "topwear"},
            {"name": "face", "bone": "head", "attachment": "face"},
        ],
        "skins": [
            {
                "name": "default",
                "attachments": {
                    name: {name: {"width": 48, "height": 48}} for name in ("topwear", "face")
                },
            }
        ],
        "constraints": [{"type": "ik"}],
        "animations": {"bow": {"bones": {}}},
    }
    with TemporaryDirectory() as folder:
        picture = Path(folder) / "skeleton.png"
        Image.new("RGBA", (48, 96), "white").save(picture)
        before = picture.read_bytes()
        assert enliven(rig, atlas, picture, None) == [
            name for name in BOOK if name not in ("bow", "peace", "idea", "praise", "okay")
        ]
        assert list(Path(folder).iterdir()) == [picture] and picture.read_bytes() == before
    assert standing_height(rig) == pytest.approx(96)
    assert rig["animations"]["bow"] == {"bones": {}}
    assert [bone["name"] for bone in rig["bones"][-2:]] == ["head_aim", "body_aim"]
    assert rig["constraints"][-1] == {"type": "ik"}
    clip = rig["animations"]["head_x"]
    keys = clip["attachments"]["default"]["face"]["face"]["deform"]
    assert keys[4] == {"time": 0.5}
    assert keys[0]["vertices"][8] == -keys[-1]["vertices"][8] != 0


def test_missing_face_skips_the_picture_and_the_book() -> None:
    rig: Document = {"bones": [{"name": "root"}], "slots": []}
    assert enliven(rig, "", Path("absent.png"), None) == []
    assert rig == {"bones": [{"name": "root"}], "slots": []}


def test_long_curves_become_short_ones_of_the_same_shape() -> None:
    whole = Curve([(0, 0), (1.5, 40), (2, 10), (4, 10)])
    clips: Document = {
        "dance": {"bones": {"hip": {"rotate": whole.json(), "scalex": [{}, {"time": 1}]}}}
    }
    split_long_curves(clips)
    keys = clips["dance"]["bones"]["hip"]["rotate"]
    assert clips["dance"]["bones"]["hip"]["scalex"] == [{}, {"time": 1}]
    assert keys[-2:] == [{"time": 2, "value": 10}, {"time": 4, "value": 10}]
    for key, after in pairwise(keys[:-1]):
        assert 0 < after["time"] - key["time"] < LONGEST_CURVE_S + 1e-4
        x1, y1, x2, y2 = key["curve"]
        start, end = (np.array([k["time"], k["value"]]) for k in (key, after))
        for u in (0, 0.3, 0.7):
            v = 1 - u
            t, y = (v**3 * start + 3 * v * v * u * np.array([x1, y1])
                    + 3 * v * u * u * np.array([x2, y2]) + u**3 * end)  # fmt: skip
            assert y == pytest.approx(whole.at(t)[0], abs=0.01)


def test_idle_ends_as_it_begins() -> None:
    for part, keys in BOOK["alive"].items():
        curve = Curve(keys)
        assert curve.keys[-1][0] == 20, part
        assert curve.at(20)[0] == pytest.approx(curve.at(0)[0]), part
        assert curve.at(20)[1] == pytest.approx(curve.at(0)[2]), part


def test_the_rig_breathes_at_the_pace_of_the_book() -> None:
    chest: Document = {"translatey": [
        {"curve": [0.3, 0, 0.6, 9]}, {"time": 0.9, "value": 9, "curve": "stepped"}, {"time": 3.6}
    ]}  # fmt: skip
    skeleton: Document = {
        "bones": [{"name": "head_aim"}, {"name": "lids_aim"}],
        "slots": [],
        "skins": [{"name": "default", "attachments": {}}],
        "animations": {"idle": {"bones": {"chest_ctl": chest, "eye_r": {"scaley": [{}]}}}},
    }
    add_gestures(skeleton, 100, {"alive": {"lids": [(0, 0), (20, 0)]}})
    assert skeleton["animations"]["idle"]["bones"].keys() == {"chest_ctl"}
    keys = chest["translatey"]
    assert [key["time"] for key in keys] == pytest.approx([0, BREATH_S / 4, BREATH_S])
    assert keys[0]["curve"] == pytest.approx(
        [0.3 / 3.6 * BREATH_S, 0, 0.6 / 3.6 * BREATH_S, 9], abs=1e-4
    )


def test_the_hip_turns_back_without_a_corner() -> None:
    corners = [(0, 0), (1, 3), (2, 0), (3, -3), (4, 0)]
    hip: Document = {"translatex": [{"time": t, "value": v} for t, v in corners]}
    skeleton: Document = {
        "bones": [{"name": "head_aim"}],
        "slots": [],
        "skins": [{"name": "default", "attachments": {}}],
        "animations": {"sway": {"bones": {"hip": hip}}},
    }
    add_gestures(skeleton, 100, {})
    keys = hip["translatex"]
    assert [key["value"] for key in keys] == pytest.approx([0, 1.35, 0, -1.35, 0])
    out = [(key["curve"][1] - key["value"]) / (key["curve"][0] - key.get("time", 0))
           for key in keys[:-1]]  # fmt: skip
    into = (keys[4]["value"] - keys[3]["curve"][3]) / (4 - keys[3]["curve"][2])
    assert out == pytest.approx([1.35, 0, -1.35, 0], abs=0.01)
    assert into == pytest.approx(out[0], abs=0.01)
