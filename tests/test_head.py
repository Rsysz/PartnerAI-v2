import math

import numpy as np
import pytest

from partnerai.spine.hair import LOOSE_FROM, hang_hair
from partnerai.spine.head import Array, Face
from partnerai.spine.mesh import Mesh, turning
from partnerai.spine.relief import FULL_TRAVEL
from partnerai.spine.shape import (
    AXIS_BELOW_EYES,
    DEPTH_OF_BLACK,
    DEPTH_OF_WHITE,
    EYES_TO_CHIN,
    SQUARE_SIDE,
    Frame,
    Shape,
)
from partnerai.spine.weights import _place

FULL = FULL_TRAVEL["head_x"][1]

WIDE = 100


def oval(wide: float, top: float, low: float) -> Array:
    x, y = np.meshgrid(np.arange(-wide, wide + 1, 2.0), np.arange(low, top + 1, 2.0))
    middle, high = (top + low) / 2, (top - low) / 2
    keep = (x / wide) ** 2 + ((y - middle) / high) ** 2 <= 1
    return np.c_[x[keep], y[keep]]


@pytest.fixture(scope="module")
def face() -> Face:
    eyes = [np.array([-50.0, 0]), np.array([50.0, 0])]
    hair = oval(165, 190, -190)
    return Face(eyes, oval(WIDE, 110, -130), hair)


def moved(shape: Shape, family: str, at: list[tuple[float, float]], yaw: float, pitch: float = 0):
    x, y = np.array(at, float).T
    return np.c_[x, y] + shape.move(family, x, y, yaw, pitch) * [1, -1] / shape.frame.unit


@pytest.fixture(scope="module")
def shape(face: Face) -> Shape:
    return Shape.without_measurement(face)


def test_a_head_that_looks_ahead_is_the_painting(shape: Shape) -> None:
    x, y = (
        some.ravel() for some in np.meshgrid(np.arange(-300, 301, 50.0), np.arange(-300, 301, 50.0))
    )
    for family in ("face", "iris", "ear", "hair_front", "hair_back", "neck", "shine"):
        np.testing.assert_allclose(shape.move(family, x, y, 0, 0), np.zeros((len(x), 2)), atol=1e-9)


def test_a_turn_moves_the_nose_most_and_both_sides_alike(shape: Shape) -> None:
    at = [(0.0, 90.0), (180.0, 0.0), (-180.0, 0.0)]
    right, left = moved(shape, "face", at, FULL), moved(shape, "face", at, -FULL)
    way = right[:, 0] - [x for x, _ in at]
    assert way[0] > way[1] and way[0] > 100, "the middle goes farther than the sides"
    np.testing.assert_allclose(right[0, 0], -left[0, 0], atol=1)
    np.testing.assert_allclose(right[1, 0], -left[2, 0], atol=1)


@pytest.mark.parametrize("yaw", [-FULL, -12, 12, FULL])
@pytest.mark.parametrize("family", ["face", "hair_front"])
def test_nothing_folds_over(shape: Shape, family: str, yaw: float) -> None:
    for y in (-250, -100, 0, 90, 200):
        half = shape._half_width(np.array([float(y)]))[0] * 0.95
        row = [(float(x), float(y)) for x in np.linspace(-half, half, 65)]
        assert (np.diff(moved(shape, family, row, yaw)[:, 0]) > 0).all()


def test_the_whole_head_goes_round_and_not_only_the_face(shape: Shape) -> None:
    near, far = moved(shape, "hair_front", [(-360, -100), (360, -100)], FULL)[:, 0]
    assert near > -360 + 10 and far < 360 + 10, "it closes in on the far cheek"
    assert 0.8 < (far - near) / 720 < 1


def test_the_hair_behind_and_in_front_meet_at_the_rim(shape: Shape) -> None:
    rim, inside = [(-370.0, 60.0), (370.0, 60.0)], [(0.0, 60.0)]
    for yaw in (-FULL, FULL):
        front, behind = (moved(shape, f"hair_{part}", rim, yaw) for part in ("front", "back"))
        np.testing.assert_allclose(front, behind, atol=1)
        front, behind = (moved(shape, f"hair_{part}", inside, yaw) for part in ("front", "back"))
        assert abs(front[0, 0] - behind[0, 0]) > 60


def test_an_eye_keeps_to_the_skin_around_it(shape: Shape) -> None:
    at = [(140.0, 0.0), (165.0, 40.0), (100.0, -20.0)]
    for yaw in (-FULL, FULL):
        far = moved(shape, "iris", at, yaw) - moved(shape, "face", at, yaw)
        assert np.abs(far).max() < 14


def test_a_turned_face_shows_the_corner_of_the_jaw_and_the_chin(shape: Shape) -> None:
    corner = 0.55 * EYES_TO_CHIN
    half = float(shape._half_width(np.array([corner]))[0])
    at = [(-half, corner), (0.0, 0.98 * EYES_TO_CHIN)]
    way = moved(shape, "face", at, FULL)[:, 0] - [x for x, _ in at]
    assert way[1] > way[0] + 20, "the chin goes ahead of the corner"


def test_looking_up_moves_the_face_more_than_the_neck(shape: Shape) -> None:
    for pitch, sign in ((14, -1), (-14, 1)):
        nose = moved(shape, "face", [(0, 90)], 0, pitch)[0, 1] - 90
        neck = moved(shape, "neck", [(0, 330)], 0, pitch)[0, 1] - 330
        assert nose * sign > 40 and abs(neck) < abs(nose) / 2


def test_a_measured_depth_is_read_from_the_picture(face: Face) -> None:
    turned = turning(8)
    corners = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * 90 @ turned.T + [7, 40]
    frame = Frame.around(corners)
    x, y = np.array([0.0, 200, -140]), np.array([0.0, 100, -60])
    np.testing.assert_allclose(frame.seat(frame.place(x, y)), (x, y), atol=1e-9)
    assert frame.unit == pytest.approx(180 / SQUARE_SIDE)
    across = np.linspace(0, 255, 90).round().astype(np.uint8)[None].repeat(90, 0)
    shape = Shape.measured(face, across, across.T, frame)
    for family, along in (("mouth", x), ("headwear", y - AXIS_BELOW_EYES)):
        there = DEPTH_OF_BLACK + (along / SQUARE_SIDE + 0.5) * (DEPTH_OF_WHITE - DEPTH_OF_BLACK)
        np.testing.assert_allclose(shape.depth(family, x, y), there, atol=6)


def test_a_draped_mesh_shows_the_same_picture(face: Face) -> None:
    picture = {"type": "region", "width": 400, "height": 420}
    mesh = Mesh(picture, 0, _place([{"name": "root"}]))
    corners = mesh.at.copy()
    mesh.follow_hair(face, 16)
    assert mesh.uvs.min() == 0 and mesh.uvs.max() == 1
    np.testing.assert_allclose(mesh.at.min(0), corners.min(0), atol=0.5)
    np.testing.assert_allclose(mesh.at.max(0), corners.max(0), atol=0.5)
    np.testing.assert_allclose(mesh.at, (mesh.uvs - 0.5) * [400, -420], atol=0.5)


def test_hair_hangs_on_chains_and_the_roots_stay(face: Face) -> None:
    bones = [{"name": "root"}, {"name": "head", "parent": "root", "y": -120}]
    skeleton = {"bones": bones}
    places = _place(bones)
    mesh = Mesh({"type": "region", "width": 330, "height": 380}, 1, places)
    mesh.follow_hair(face, 16)
    hair = hang_hair(skeleton, {("hair_front", "hair_front"): mesh}, places, face)
    chains = {bone["name"].rsplit("_", 1)[0] for bone in bones[2:]}
    assert len(chains) >= 4 and set(hair.roots) == {f"{name}_0" for name in chains}
    rules = skeleton["constraints"]
    assert {rule["bone"] for rule in rules} == {bone["name"] for bone in bones[2:]}
    _, v = face.seat(mesh.at)
    for low, weights in zip(v, mesh.weights, strict=True):
        assert math.isclose(sum(weights.values()), 1, abs_tol=5e-3 * len(weights))
        if low < -1.2:
            assert set(weights) == {1}, "the crown belongs to the head"
    held = hair.held["hair_front", "hair_front"]
    assert set(held) == set(hair.roots) and sum(held.values()).max() == pytest.approx(1)
    first = [root for root in held if face.seat(hair.roots[root].at[None])[1][0] < 0]
    assert first and all(held[root][v > LOOSE_FROM].max() < 1e-9 for root in first), (
        "only the fringe"
    )
