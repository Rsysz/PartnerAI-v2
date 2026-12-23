"""C2 · Depth and deformation on small hand-built meshes."""

from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from PIL import Image

from partnerai.spine.book import BOOK
from partnerai.spine.gestures import LONGEST, Curve, enliven, finer, gestures
from partnerai.spine.head import Face
from partnerai.spine.mesh import Array, Mesh, Sheet
from partnerai.spine.relief import Body, Eye, height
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
    mesh.split(3)
    assert len(mesh.at) == 25 and len(mesh.triangles) == 32
    rim = mesh.rim()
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
    mesh.near(np.array([3.0, 1, 0, 3, 1, 0]))
    assert mesh.triangles == [original[i] for i in (2, 3, 0, 1)]
    mesh.near(np.zeros(6))
    assert mesh.triangles == [original[i] for i in (2, 3, 0, 1)]


def test_zero_turn_leaves_face_and_torso_in_place() -> None:
    points = np.array([[-20.0, 0], [20, 0], [0, -25], [0, 15], [1, -5]])
    face = Face([np.array([-8.0, 0]), np.array([8.0, 0])], points)
    u, v = face.seat(points)
    np.testing.assert_allclose(face.place(u, v), points, atol=1e-9)
    for family in ("face", "iris", "ear", "hair_front", "hair_back", "neck"):
        still = face.move(family, u, v, 0, 0, np.ones(len(u)))
        np.testing.assert_allclose(still, np.zeros_like(points), atol=1e-9)
    body = Body(np.array([0.0, -25]), np.array([0.0, 5]), [], 1, points)
    depth = body.depth(points, body.rows, body.half)
    move, scale = body.twist(points, depth, 0)
    np.testing.assert_array_equal(move, np.zeros_like(points))
    np.testing.assert_array_equal(scale, np.ones(len(points)))
    # Bend uses a tiny angle to avoid 0/0. The exported pose rounds back to rest.
    move, scale = body.bend(points, depth, 0)
    np.testing.assert_array_equal(np.round(move, 3), np.zeros_like(points))
    np.testing.assert_array_equal(np.round(scale, 4), np.ones(len(points)))


class Painted(Sheet):
    """Stands in for a picture whose opaque pixels are known."""

    def __init__(self, x: Array, v: Array) -> None:
        self.at = np.stack([x, -v], 1)

    def points(self) -> Array:
        return self.at


def eye() -> tuple[Eye, Array, Array]:
    """An almond of 60 by 36 with lashes 8 thick above it, a fold 14 higher and lashes below."""
    rim = np.array([[-120.0, 0], [120, 0], [0, -130]])
    face = Face([np.array([-60.0, 0]), np.array([60.0, 0])], rim)
    x, v = (some.ravel().astype(float) for some in np.meshgrid(range(-90, -29), range(-50, 40)))
    t = (x + 60) / 30
    top, low = -20 * (1 - t**2), 16 * (1 - t**2)
    white = (v >= top) & (v <= low)
    lash = ((v > top - 8) & (v <= top)) | (abs(v - top + 22) < 1.5) | ((v > low) & (v < low + 3))
    pictures = [Painted(x[some], v[some]) for some in (white, lash)]
    return Eye(face, *pictures), pictures[0].at, pictures[1].at


def test_a_closed_eye_hides_the_white_behind_one_smooth_hanging_line() -> None:
    lids, white, _ = eye()
    line = lids.shut
    assert line[len(line) // 2] - max(line[0], line[-1]) > 8
    assert np.abs(np.diff(line, 2)).max() < 0.1
    shut = -(white + lids.close(white, 1, False))[:, 1]
    assert (shut <= np.interp(white[:, 0], lids.spot, line) + 0.5).all()
    half = -(white + lids.close(white, 0.5, False))[:, 1]
    assert np.ptp(half) > 0.35 * np.ptp(white[:, 1])


def test_the_lids_come_down_without_folding_and_the_crease_keeps_its_curve() -> None:
    lids, _, lash = eye()
    for much in (0.25, 0.5, 0.75, 1):
        gone = lash + lids.close(lash, much, True)
        for x in (-80, -60, -40):
            column = lash[:, 0] == x
            assert (np.diff(gone[column, 1][np.argsort(lash[column, 1])]) > -1e-6).all()
    t = (lash[:, 0] + 60) / 30
    crease = (np.abs(t) < 0.9) & (-lash[:, 1] < -20 * (1 - t**2) - 15)
    fell, lashes = (-lids.close(lash[some], 1, True)[:, 1] for some in (crease, ~crease))
    assert fell.min() > 2 and np.ptp(fell) < 0.1 * np.ptp(lashes)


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
    assert height(rig) == pytest.approx(96)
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
    finer(clips)
    keys = clips["dance"]["bones"]["hip"]["rotate"]
    assert clips["dance"]["bones"]["hip"]["scalex"] == [{}, {"time": 1}]
    assert keys[-2:] == [{"time": 2, "value": 10}, {"time": 4, "value": 10}]  # held, not cut
    for key, after in pairwise(keys[:-1]):
        assert 0 < after["time"] - key["time"] < LONGEST + 1e-4
        x1, y1, x2, y2 = key["curve"]
        start, end = (np.array([k["time"], k["value"]]) for k in (key, after))
        for u in (0, 0.3, 0.7):
            v = 1 - u
            t, y = (v**3 * start + 3 * v * v * u * np.array([x1, y1])
                    + 3 * v * u * u * np.array([x2, y2]) + u**3 * end)  # fmt: skip
            assert y == pytest.approx(whole.at(t)[0], abs=0.01)


def test_the_hip_turns_back_without_a_corner() -> None:
    corners = [(0, 0), (1, 3), (2, 0), (3, -3), (4, 0)]
    hip: Document = {"translatex": [{"time": t, "value": v} for t, v in corners]}
    skeleton: Document = {
        "bones": [{"name": "head_aim"}],
        "slots": [],
        "skins": [{"name": "default", "attachments": {}}],
        "animations": {"sway": {"bones": {"hip": hip}}},
    }
    gestures(skeleton, 100, {})
    keys = hip["translatex"]
    assert [key["value"] for key in keys] == pytest.approx([0, 1.35, 0, -1.35, 0])
    out = [(key["curve"][1] - key["value"]) / (key["curve"][0] - key.get("time", 0))
           for key in keys[:-1]]  # fmt: skip
    into = (keys[4]["value"] - keys[3]["curve"][3]) / (4 - keys[3]["curve"][2])
    assert out == pytest.approx([1.35, 0, -1.35, 0], abs=0.01)
    assert into == pytest.approx(out[0], abs=0.01)  # the end runs into the start
