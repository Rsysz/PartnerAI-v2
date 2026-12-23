"""C2, C3, D1, D2 · From the compiled project of the real character to the version in use."""

import copy
import json
import shutil
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image

from partnerai.spine import __main__ as command
from partnerai.spine import motion, review, weights
from partnerai.spine.build import read, rig_folder
from partnerai.spine.library import Library
from partnerai.spine.validation import regions, validate
from tests import character

pytestmark = character.needed
NOW = datetime(2026, 12, 22, 2, 0, tzinfo=UTC)
CLOTHES = "out/rig/sets.json"
BY_HAND = "motion-overrides.json"
COAT = {"handwear_l": "coat_handwear_l", "handwear_r": "coat_handwear_r", "topwear": "coat_topwear"}
MADE_BY_HAND = {"hello", "wave", "bow", "nod", "look", "shrug", "swaystep"}


@pytest.fixture
def project(tmp_path):
    return character.copy(tmp_path / "characters")


@pytest.fixture
def library(tmp_path):
    return Library(tmp_path / "library")


@contextmanager
def changed(file):
    document = read(file)
    yield document
    file.write_text(json.dumps(document), encoding="utf-8")


def accept(library, version, *, approved=True):
    """A person looks at the pictures and decides."""
    folder = library.pictures(version)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sheet.png").write_bytes(b"picture")
    return library.decide(version, approved=approved, note="", now=NOW)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Two versions. Building them takes a second each, so the tests work on copies."""
    made = Library(tmp_path_factory.mktemp("built") / "library")
    return made.folder, made.add(character.SOURCE), made.add(character.SOURCE, ["wave"])


@pytest.fixture
def pair(built, library):
    """Both, before anybody looked at them."""
    folder, old, new = built
    shutil.copytree(folder, library.folder)
    return old, new


@pytest.fixture
def two(pair, library):
    """The version in use, and a newer one that a person has accepted."""
    old, new = pair
    accept(library, old)
    accept(library, new)
    library.publish(old)
    return old, new


# ── Gestures ──


@pytest.mark.parametrize("name", motion.GESTURES)
def test_gestures_are_fitted_to_the_limits(name):
    clip, scale = motion.fit(name, motion.FURTHEST)
    assert motion.check(clip) == []
    assert 0.3 < scale <= 1
    assert clip == motion.generate(name, motion.FURTHEST, scale)


def test_a_gesture_needs_its_bones():
    assert motion.fit("nod", {"head"})[0]["bones"].keys() == {"head"}
    with pytest.raises(ValueError, match="沒有這個動作需要的骨頭"):
        motion.fit("wave", {"root"})


@pytest.mark.parametrize(
    ("curves", "problem"),
    [
        ({"head": [0, 5, 10, 15, 10, 5, 0]}, "上限是 14°"),
        ({"tail": [0, 30, 60, 30, 0]}, "太快"),
        ({"tail": [0, 0, 23, 23, 0]}, "會抖"),  # the speed alone is allowed
        ({"sleeve_r0": [0, -5, 0], "sleeve_r1": [120, 136, 120]}, "差了 141°"),
    ],
)
def test_what_would_look_broken_is_named(curves, problem):
    clip = {"bones": {bone: {"rotate": [{"value": v} for v in c]} for bone, c in curves.items()}}
    assert any(problem in found for found in motion.check(clip))


# ── Clothes that follow the chest ──


def places(skeleton, name, moved=()):
    """Where the vertices of a mesh of the upper body are, with some bones moved upwards."""
    placed = weights._place(skeleton["bones"])
    names = [bone["name"] for bone in skeleton["bones"]]
    lift = [40 if name in moved else 0 for name in names]
    result = []
    for vertex in weights.influences(part(skeleton, "topwear", name)):
        assert sum(weight for *_, weight in vertex) == pytest.approx(1)
        points = [(*placed[b].outside(x, y), lift[b], w) for b, x, y, w in vertex]
        result.append((sum(x * w for x, _, _, w in points),
                       sum((y + up) * w for _, y, up, w in points)))  # fmt: skip
    return result


def part(skeleton, slot, name):
    return skeleton["skins"][0]["attachments"][slot][name]


def test_the_coat_follows_the_chest_and_no_vertex_moves(project):
    skeleton = read(rig_folder(project) / "skeleton.json")
    before = {name: places(skeleton, name) for name in ("topwear", "coat_topwear")}
    assert {"topwear/topwear", "topwear/coat_topwear"} <= set(weights.soften(skeleton))
    assert len(before["coat_topwear"]) > 300
    for name, vertices in before.items():
        for old, new in zip(vertices, places(skeleton, name), strict=True):
            assert new == pytest.approx(old, abs=1e-3)


def test_the_coat_moves_as_far_as_the_body_below_it(project):
    """On 20 December 2026 the chest moved, but the coat over it stood still."""
    skeleton = read(rig_folder(project) / "skeleton.json")
    chest = {"turn_topwear_boob_r", "turn_topwear_boob_l"}

    def rise(name):
        rest, lifted = places(skeleton, name), places(skeleton, name, chest)
        return {at: top - at[1] for at, (_, top) in zip(rest, lifted, strict=True)}

    assert max(rise("coat_topwear").values()) == 0
    weights.soften(skeleton)
    body, coat = rise("topwear"), rise("coat_topwear")
    assert max(body.values()) > 30
    apart = []
    for (x, y), up in body.items():
        if up > 4:  # a tenth of the way
            (near_x, near_y), same = min(
                coat.items(), key=lambda item: abs(item[0][0] - x) + abs(item[0][1] - y)
            )
            if abs(near_x - x) + abs(near_y - y) < 12:
                apart.append(abs(same - up))
    assert len(apart) > 20
    assert sorted(apart)[len(apart) // 2] < 6
    assert max(coat.values()) == pytest.approx(max(body.values()), abs=6)


# ── Building ──


def test_the_same_sources_give_the_same_version(project, library):
    before = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    version = library.add(project)
    assert library.add(project) == version
    assert {p: p.read_bytes() for p in project.rglob("*") if p.is_file()} == before
    manifest = library.check(version)
    assert {"idle", "sway", *MADE_BY_HAND} <= set(manifest.animations)
    assert {"accessories", "coat"} <= set(manifest.outfits)
    assert manifest.checks["bones"] > 100
    assert {"topwear/topwear", "topwear/coat_topwear"} <= set(manifest.checks["follow_the_chest"])
    assert manifest.source["project"] == character.NAME
    assert manifest.source["seed"] and manifest.source["compiler"].startswith("@rig-c/core 3.")
    assert [p.name for p in library.folder.iterdir()] == [version]


def test_every_source_changes_the_version(project, library):
    version = library.add(project)
    with changed(project / "config.json") as config:
        config["generation"]["seed"] += 1
    assert library.add(project) != version


def test_a_gesture_made_by_hand_stays_until_it_is_calculated_anew(pair, library):
    kept, anew = pair
    clips = [read(library.folder / v / "skeleton.json")["animations"] for v in (kept, anew)]
    by_hand = read(character.SOURCE / BY_HAND)
    assert all(clips[0][name] == by_hand[name] for name in MADE_BY_HAND)
    assert clips[1]["wave"] != by_hand["wave"]
    assert clips[1] == clips[0] | {"wave": clips[1]["wave"]}
    assert library.check(anew).checks["calculated_gestures"].keys() == {"wave"}


def test_a_face_becomes_an_expression(project, library):
    with changed(project / CLOTHES) as clothes:
        clothes["sets"]["happy"] = {"hides": ["mouth"]}
    manifest = library.check(library.add(project))
    assert manifest.expressions == ("happy",)
    assert "happy" not in manifest.outfits


BROKEN = {
    "只支援 Spine 4.3": lambda s: s["skeleton"].update(spine="4.2.40"),
    "骨頭 hip 的上層": lambda s: s["bones"][1].update(parent="gone"),
    "名稱重複：root": lambda s: s["bones"][1].update(name="root"),
    "插槽 hair_back 的骨頭": lambda s: s["slots"][0].update(bone="gone"),
    "插槽 hair_back 原本的附件": lambda s: s["slots"][0].update(attachment="gone"),
    "附件 mouth/mouth 的圖": lambda s: part(s, "mouth", "mouth").update(path="gone"),
    "附件 topwear/coat_topwear 用了": lambda s: part(s, "topwear", "coat_topwear")[
        "vertices"
    ].__setitem__(1, 999),
    "骨頭權重壞了": lambda s: part(s, "topwear", "topwear")["vertices"].pop(),
    "約束 bang_r0_physics": lambda s: s["constraints"][0].update(bone="gone"),
    "動畫 idle 的 bones": lambda s: s["animations"]["idle"]["bones"].update(gone={}),
    "沒有遞增": lambda s: s["animations"]["idle"]["bones"].update(
        hip={"translate": [{"time": 1}, {"time": 1}]}
    ),
    "動畫 idle 的附件": lambda s: s["animations"]["idle"].update(
        slots={"neckwear": {"attachment": [{"name": "gone"}]}}
    ),
}


@pytest.fixture(scope="module")
def parts():
    compiled = rig_folder(character.SOURCE)
    pictures = regions((compiled / "skeleton.atlas").read_text(encoding="utf-8"))
    return read(compiled / "skeleton.json"), read(character.SOURCE / CLOTHES), pictures


@pytest.mark.parametrize("problem", BROKEN)
def test_a_broken_part_is_named(parts, problem):
    skeleton, clothes, pictures = parts
    validate(skeleton, clothes, pictures)
    broken = copy.deepcopy(skeleton)
    BROKEN[problem](broken)
    with pytest.raises(ValueError, match=problem):
        validate(broken, clothes, pictures)


@pytest.mark.parametrize(
    ("group", "problem"),
    [
        ({"slots": {"gone": "coat_topwear"}}, "插槽不存在：gone"),
        ({"slots": COAT | {"topwear": "gone"}}, "在 topwear 的附件不存在：gone"),
        ({"slots": COAT, "hides": ["topwear"]}, "又換又藏"),
    ],
)
def test_broken_clothes_stop_the_build(project, library, group, problem):
    with changed(project / CLOTHES) as clothes:
        clothes["sets"]["coat"] = group
    with pytest.raises(ValueError, match=problem):
        library.add(project)
    assert list(library.folder.iterdir()) == []


def test_a_broken_picture_stops_the_build(project, library):
    texture = rig_folder(project) / "skeleton.png"
    texture.write_bytes(texture.read_bytes()[:-2000])
    with pytest.raises((ValueError, OSError)):
        library.add(project)
    assert list(library.folder.iterdir()) == []


# ── Versions, decisions, publishing ──


@pytest.mark.parametrize("name", ["skeleton.png", "sets.json", "manifest.json"])
def test_a_change_after_the_build_is_found(pair, library, name):
    version, _ = pair
    file = library.folder / version / name
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="改過"):
        library.check(version)


def test_a_person_must_see_and_accept_exactly_this_version(pair, library):
    old, new = pair
    with pytest.raises(ValueError, match="沒有畫面"):
        library.decide(old, approved=True, note="", now=NOW)
    decision = accept(library, old)
    assert decision.pictures.keys() == {"sheet.png"}
    with pytest.raises(ValueError, match="沒有人看過"):
        library.publish(new)
    accept(library, new, approved=False)
    with pytest.raises(ValueError, match="退回"):
        library.publish(new)
    assert library.current is None
    library.publish(old)
    assert library.current.version == old


def test_an_interrupted_switch_keeps_the_old_version(library, two, monkeypatch):
    old, new = two
    with monkeypatch.context() as patch:

        def interrupted(*_):
            raise OSError("interrupted")

        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            library.publish(new)
    assert library.current.version == old
    library.publish(new)
    assert (library.current.version, library.current.previous) == (new, old)


def test_back_and_forth(library, two):
    old, new = two
    with pytest.raises(ValueError, match="沒有上一版"):
        library.roll_back()
    library.publish(new)
    library.publish(new)  # a second time changes nothing
    assert library.roll_back() == old
    assert library.roll_back() == new


def test_a_damaged_version_is_not_used_again(library, two):
    old, new = two
    library.publish(new)
    (library.folder / old / "skeleton.atlas").unlink()
    with pytest.raises(ValueError, match="改過"):
        library.roll_back()
    assert library.current.version == new


# ── Review. The pictures themselves are drawn in test_desktop.py ──


def picture(folder, name, colour, height=200):
    image = Image.new("RGBA", (120, height))
    image.paste(colour, (20, 20, 100, height))
    image.save(folder / f"{name}.png")


def test_the_review_shows_what_changed(library, two, monkeypatch):
    old, new = two

    def draw(_library, version, folder):
        folder.mkdir()
        picture(folder, "rest", "#40a0a0")
        picture(folder, "wave", "#40a0a0" if version == old else "#a04040")
        if version == new:
            picture(folder, "nod", "#40a0a0", height=240)

    monkeypatch.setattr(review, "_draw", draw)
    (library.pictures(new) / "pose-gone.png").write_bytes(b"from the review before")
    assert review.review(library, new) == {"nod": 1.0, "wave": 1.0}
    names = {p.name for p in library.pictures(new).glob("*.png")}
    assert names == {"sheet.png", "changes.png", "pose-nod.png", "pose-rest.png", "pose-wave.png"}
    assert read(library.pictures(new) / "report.json")["compared_with"] == old
    assert review.review(library, old) == {}
    assert not (library.pictures(old) / "changes.png").exists()


def test_the_feet_stay_at_the_same_place(tmp_path):
    """A gesture that makes the picture larger is not a change of everything."""
    picture(tmp_path, "before", "#40a0a0")
    with Image.open(tmp_path / "before.png") as before:
        larger = Image.new("RGBA", (160, 260))
        larger.paste(before, (20, 60))
    larger.save(tmp_path / "after.png")
    assert review._changed(tmp_path / "before.png", tmp_path / "after.png") == 0


# ── Commands ──


def test_commands_from_the_rig_to_the_character_in_use(tmp_path, capsys, monkeypatch):
    def run(*words):
        code = command.main(["--data", str(tmp_path / "data"), *map(str, words)])
        return code, capsys.readouterr()

    def draw(_library, _version, folder):
        folder.mkdir()
        picture(folder, "rest", "#40a0a0")

    opened = []

    def play(library, version, names):
        assert library.check(version).animations and names["emotions"]["shy"] == "害羞"
        opened.append((library.folder, version))

    monkeypatch.setattr(review, "_draw", draw)
    monkeypatch.setattr(command, "open_window", play)
    assert run("list") == (0, ("", ""))
    assert run("build", "外套")[1].err.endswith("裡沒有「外套」\n")
    character.copy(tmp_path / "data/characters").rename(tmp_path / "data/characters/外套")
    code, said = run("build", "外套", "--gesture", "nod")
    assert (code, "accessories、coat" in said.out) == (0, True)
    version = said.out[:12]
    assert run("try", version)[0] == run("try", "外套")[0] == 0
    kept, once = opened
    assert kept[0] == tmp_path / "data/library" and kept[1].startswith(version)
    assert once[1] != kept[1] and not once[0].exists()  # built only to look at
    code, said = run("publish", version)
    assert (code, said.err) == (1, "沒有完成：這個版本還沒有人看過並核准\n")
    assert run("review", version)[0] == run("approve", version, "--note", "好")[0] == 0
    assert run("publish", version)[0] == 0
    assert run("list")[1].out == f"{version}  使用中  外套  好\n"
    assert run("rollback")[0] == 1
    assert run("publish", "123")[1].err.startswith("沒有完成：找不到唯一的版本")
