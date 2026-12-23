"""C2 · A drawn head that turns like a solid one, on an oval face under a round bob."""

import math

import numpy as np
import pytest

from partnerai.spine.hair import hang
from partnerai.spine.head import FULL, Array, Face
from partnerai.spine.mesh import Mesh
from partnerai.spine.nose import WIDE as NOSE
from partnerai.spine.nose import Nose
from partnerai.spine.weights import _place

WIDE = 100
"""Half a face, in rig units."""


def oval(wide: float, top: float, low: float) -> Array:
    """Points all over an oval, with y up and the eyes at the origin."""
    x, y = np.meshgrid(np.arange(-wide, wide + 1, 2.0), np.arange(low, top + 1, 2.0))
    middle, high = (top + low) / 2, (top - low) / 2
    keep = (x / wide) ** 2 + ((y - middle) / high) ** 2 <= 1
    return np.c_[x[keep], y[keep]]


@pytest.fixture(scope="module")
def face() -> Face:
    eyes = [np.array([-50.0, 0]), np.array([50.0, 0])]
    hair = oval(165, 190, -190)
    window = (np.abs(hair[:, 0]) < 85) & (hair[:, 1] < 25)
    return Face(eyes, oval(WIDE, 110, -130), hair, hair[~window])


def moved(face: Face, family: str, at: list[tuple[float, float]], yaw: float, pitch: float = 0):
    """Where points in half face widths go, v down."""
    u, v = np.array(at, float).T
    way = face.move(family, u, v, yaw, pitch, np.ones(len(u)))
    return np.c_[u, v] + way * [1, -1] / face.wide


def test_a_turn_moves_the_nose_most_and_both_sides_alike(face: Face) -> None:
    at = [(0.0, 0.5), (0.9, 0.0), (-0.9, 0.0)]
    right, left = moved(face, "face", at, FULL), moved(face, "face", at, -FULL)
    way = right[:, 0] - [u for u, _ in at]
    assert way[0] > way[1] and way[0] > 0.5, "the middle goes farther than the sides"
    np.testing.assert_allclose(right[0, 0], -left[0, 0], atol=0.02)
    np.testing.assert_allclose(right[1, 0], -left[2, 0], atol=0.03)


@pytest.mark.parametrize("yaw", [-FULL, -12, 12, FULL])
@pytest.mark.parametrize("family", ["face", "hair_front"])
def test_nothing_folds_over(face: Face, family: str, yaw: float) -> None:
    for v in (-1.2, -0.4, 0.3, 0.9):
        row = [(float(u), v) for u in np.linspace(-1.6, 1.6, 65)]
        assert (np.diff(moved(face, family, row, yaw)[:, 0]) > 0).all()


def test_the_whole_head_goes_round_and_not_only_the_face(face: Face) -> None:
    """The silhouette of the hair stood still once, and the face slid about below a cap."""
    for v in (-0.8, 0.0):
        left, right = (float(side[0]) for side in face.hair.at(np.array([v])))
        near, far = moved(face, "hair_front", [(left, v), (right, v)], FULL)[:, 0]
        assert 0.88 < (far - near) / (right - left) < 1.02, "a skull is as deep as it is wide"
        assert far < right - 0.1, "it closes in on the far cheek"
        assert near < left - 0.1, "the back of the head comes into view on the near side"


def test_the_far_eye_lies_on_the_bend_of_the_head(face: Face) -> None:
    inner, outer = 0.25, 0.85
    row = [(-outer, 0.0), (-inner, 0.0), (inner, 0.0), (outer, 0.0)]
    eyes = moved(face, "eyewhite", row, FULL)[:, 0]
    near, far = eyes[1] - eyes[0], eyes[3] - eyes[2]
    assert near == pytest.approx(outer - inner, abs=0.03), "the near one keeps its shape"
    assert 0.45 < far / near < 0.6
    cheek = moved(face, "face", [(float(face.rows(np.zeros(1))[1][0]), 0)], FULL)[0, 0]
    assert 0 < cheek - eyes[3] < 0.15, "beside the outline of the cheek and never outside"
    ridge = moved(face, "face", [(0, 0.1)], FULL)[0, 0]
    assert eyes[1] < ridge < (eyes[2] + eyes[3]) / 2, "the nose does not cover it"


def test_a_turned_face_shows_the_corner_of_the_jaw_and_the_chin(face: Face) -> None:
    corner = 0.5 * face.chin
    half = float(face.rows(np.array([corner]))[1][0])
    at = [(-half, corner), (0.0, 0.98 * face.chin)]
    way = moved(face, "face", at, FULL)[:, 0] - [u for u, _ in at]
    assert way[1] > way[0] + 0.1, "the chin goes ahead of the corner"


@pytest.mark.parametrize("yaw", [-FULL, FULL])
def test_the_far_lock_makes_room_for_the_cheek(face: Face, yaw: float) -> None:
    side, v = math.copysign(1, yaw), 0.2
    assert face.locks is not None
    edge = float(face.rows(np.array([v]))[1][0]) * side
    lock = max(face.locks) * side
    assert abs(lock) < abs(edge), "from the front it covers the outline"
    cheek = moved(face, "face", [(edge, v)], yaw)[0, 0]
    assert (moved(face, "hair_front", [(lock, v)], yaw)[0, 0] - cheek) * side > 0
    cheek, near = (
        moved(face, f, [(u, v)], yaw)[0, 0] for f, u in (("face", -edge), ("hair_front", -lock))
    )
    assert (near - cheek) * side > 0, "the near one goes on covering it"


def test_the_nose_unfolds_towards_the_turn(face: Face) -> None:
    picture = {"type": "region", "width": 2 * NOSE * WIDE, "height": 60, "x": 0, "y": -50}
    nose = Nose(Mesh(picture, 0, _place([{"name": "root"}])), face)

    def width(yaw: float, side: int) -> float:
        row = (nose.side == side) & (nose.v == nose.v.min())
        return float(np.ptp((nose.u + nose.move(yaw)[:, 0] / WIDE)[row]))

    for yaw in (0, 8):
        assert width(yaw, -1) < 0.01 and width(yaw, 1) < 0.01, "nothing shows from the front"
    assert width(-FULL, -1) == pytest.approx(NOSE, abs=0.06) and width(-FULL, 1) < 0.01
    assert width(FULL, 1) == pytest.approx(NOSE, abs=0.06) and width(FULL, -1) < 0.01


def test_looking_up_and_down_moves_the_features_and_not_the_neck(face: Face) -> None:
    for pitch, sign in ((25, 1), (-20, -1)):
        nose, collar = moved(face, "face", [(0, 0.5)], 0, pitch), moved(face, "neck", [(0, 1.6)], 0)
        assert (nose[0, 1] - 0.5) * sign > 0.1
        np.testing.assert_allclose(collar[0], (0, 1.6), atol=1e-6)


def test_a_draped_mesh_shows_the_same_picture(face: Face) -> None:
    picture = {"type": "region", "width": 400, "height": 420}
    mesh = Mesh(picture, 0, _place([{"name": "root"}]))
    corners = mesh.at.copy()
    mesh.drape(face, 16)
    assert mesh.uvs.min() == 0 and mesh.uvs.max() == 1
    np.testing.assert_allclose(mesh.at.min(0), corners.min(0), atol=0.5)
    np.testing.assert_allclose(mesh.at.max(0), corners.max(0), atol=0.5)
    np.testing.assert_allclose(mesh.at, (mesh.uvs - 0.5) * [400, -420], atol=0.5)


def test_hair_hangs_on_chains_and_the_roots_stay(face: Face) -> None:
    bones = [{"name": "root"}, {"name": "head", "parent": "root", "y": -120}]
    skeleton = {"bones": bones}
    places = _place(bones)
    mesh = Mesh({"type": "region", "width": 330, "height": 380}, 1, places)
    mesh.drape(face, 16)
    hair = hang(skeleton, {("hair_front", "hair_front"): mesh}, places, face)
    chains = {bone["name"].rsplit("_", 1)[0] for bone in bones[2:]}
    assert len(chains) >= 4 and set(hair.roots) == {f"{name}_0" for name in chains}
    rules = skeleton["constraints"]
    assert {rule["bone"] for rule in rules} == {bone["name"] for bone in bones[2:]}
    _, v = face.seat(mesh.at)
    for low, weights in zip(v, mesh.weights, strict=True):
        assert math.isclose(sum(weights.values()), 1, abs_tol=5e-3 * len(weights))
        if low < -1.2:
            assert set(weights) == {1}, "the crown belongs to the head"
    assert max(hair.held["hair_front", "hair_front"]) > 0.99
