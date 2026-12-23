import json
import re
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..build import read
from ..closeup import FOLDER, SIDE_HAIR
from ..relief import FULL_TRAVEL
from ..shape import HAIR, SKIN
from ..validation import Document
from . import accessories, closeup, depth, dressing, feet, hands, portrait, sides
from .anatomy import arm_points, shoulder_discs
from .jobs import HEAD_PICTURE, PAINTINGS_TO_CHOOSE_FROM, Garment, choose, load, wear
from .layers import FACE_PARTS, face_mask, has_art
from .opening import show_her_own_sweater_in_the_opening
from .painting import POSE, Box, config, picture, png
from .parting import take_her_skirt_out_of
from .rigc import plan_from, tail
from .stops import Blocked
from .tidy import only_clothes
from .work import Work

FACE_STEPS = 18
WHITE_ROWS_BELOW_SHOES = 8
CORRECTIONS_AT_ONCE = 4
SIDES_TO_CHOOSE_FROM = 3


def paint(work: Work) -> None:
    job, artist = work.job, work.tools.artist
    settings = config(job.drawing, job.costume, job.seed)
    if garment := job.garment:
        person = work.where.parent / garment.of
        draw, box = _how_to_paint_over(work, person, garment)
        if box and garment.part != "feet":
            settings["seethrough"]["head_box"] = box
        shutil.copyfile(person / "pose.json", work.where / "pose.json")
        work.config = settings
        made = _candidates(work, draw)
        if garment.part == "face" and (person / HEAD_PICTURE).exists():
            box = None
        dressing.choices(made, work.where / "choices.png", box)
        job.choose = True
        return
    shutil.copyfile(POSE, work.where / "pose.json")
    work.fresh("alt")
    work.fresh("layers/clean")
    work.config = settings
    made = _candidates(work, lambda seed: artist.person(job.costume, seed))
    scores = work.tools.judge(made)
    work.write("scores.json", {p.name: vars(s) for p, s in zip(made, scores, strict=True)})
    good = [i for i, score in enumerate(scores) if score.good and _shoes_are_whole(made[i])]
    if not good:
        why = "；".join(s.why if not s.good else "鞋子被畫面切掉" for s in scores)
        raise RuntimeError(f"沒有一張能用：{why}")
    choose(work.where, job.seed + min(good, key=lambda i: (scores[i].rank, -scores[i].points)))


def _shoes_are_whole(painting: Path) -> bool:
    return bool((np.asarray(picture(painting))[-WHITE_ROWS_BELOW_SHOES:].min(2) > 200).all())


def finish(work: Work) -> None:
    settings, job, artist = work.config, work.job, work.tools.artist
    seed = settings["generation"]["seed"]
    whole = artist.finish(picture(work.where / f"paint/{seed}.png"), job.costume, seed)
    work.go_on()
    head = portrait.find_head(whole, work.read(POSE.name))
    whole = portrait.mirror_better_half(whole, head)
    close = artist.portrait(whole.crop(head.box), portrait.repaint_area(head), job.costume, seed)
    work.keep(work.where / HEAD_PICTURE, png(close))
    work.keep(work.where / "painting.png", png(portrait.with_small_copy(whole, close, head.box)))
    settings["seethrough"]["head_box"] = list(head.box)
    work.config = settings
    artist.rest()


def _how_to_paint_over(
    work: Work, person: Path, garment: Garment
) -> tuple[Callable[[int], bytes], tuple[int, int, int, int] | None]:
    artist, base, words = work.tools.artist, person / "painting.png", work.job.costume
    if garment.part == "hand":
        shape = hands.SHAPES[garment.alias or ""]
        close, area = hands.scene(person, shape)
        words = f"{words}, {shape.pose}"

        def paint(seed: int) -> bytes:
            made = artist.hand(close, area, words, shape.avoid, seed, strength=shape.strength)
            return png(hands.join_to_wrist(person, shape, made))

        return paint, None
    if garment.part == "feet":

        def paint_feet(seed: int) -> bytes:
            return png(feet.paint_over(person, partial(artist.foot, words=words, seed=seed)))

        return paint_feet, feet.box(person)
    costume, settings = load(person).costume, read(person / "config.json")
    if garment.part == "face":
        box = tuple(settings["seethrough"]["head_box"])
        return partial(artist.face, *_face_canvas(person, settings), costume, words), box
    mask = dressing.paintable_region(person, garment.part)
    if garment.part == "accessories":
        more, head = accessories.room_above(settings["seethrough"]["head_box"])
        size = (mask.shape[1], mask.shape[0])
        if more:
            high = Image.new("RGB", size, "white")
            high.paste(picture(base), (0, more))
            base = work.where / "base.png"
            work.keep(base, png(high))
        box = accessories.crop(head, size)
        return partial(artist.accessories, base, mask, box, costume, words, garment.avoid), box
    sketch = base
    if garment.hem:
        sketch = work.where / "base.png"
        work.keep(sketch, png(dressing.lengthened(person, garment.hem, garment.tint)))
    return partial(artist.garment, base, sketch, mask, garment.part, words, garment.avoid), None


def _face_canvas(person: Path, settings: Document) -> tuple[Path, Image.Image, Box]:
    skin = face_mask(person / "layers/head", settings["assemble"]["plan"])
    if (person / HEAD_PICTURE).exists():
        return person / HEAD_PICTURE, skin, (0, 0, *skin.size)
    return person / "painting.png", skin, settings["seethrough"]["head_box"]


def _candidates(work: Work, paint: Callable[[int], bytes]) -> list[Path]:
    made = []
    for seed in range(work.job.seed, work.job.seed + PAINTINGS_TO_CHOOSE_FROM):
        work.go_on()
        path = work.where / f"paint/{seed}.png"
        if not path.exists():
            work.keep(path, paint(seed))
        made.append(path)
    work.tools.artist.rest()
    return made


def full(work: Work) -> None:
    split(work, "full")


def head_box(work: Work) -> None:
    if (work.where / HEAD_PICTURE).exists():
        return
    with Image.open(work.where / "painting.png") as painting:
        w, h = painting.size
    said = work.rig("propose", "--head-box", "--full", "layers/full", "--canvas", f"{w}x{h}")
    found = re.search(r'\{"head_box":\s*(\[[^\]]+\])\}', said)
    if not found:
        raise RuntimeError(f"找不到頭：{tail(said)}")
    settings = work.config
    settings["seethrough"]["head_box"] = json.loads(found[1])
    work.config = settings


def head(work: Work) -> None:
    split(work, "head")
    order = work.job.garment
    if not order:
        _draw_mole(work, work.where)
    elif order.part == "face" and (work.where / HEAD_PICTURE).exists():
        _draw_mole(work, work.where.parent / order.of)


def measure(work: Work) -> None:
    if not (work.where / HEAD_PICTURE).exists():
        return
    artist, looks = work.tools.artist, _depth_and_normals(work.where)
    if all(path.exists() for some in looks for path in some.values()):
        return
    layers = _clean_head_layers(work.where)
    if not depth.has_open_face(layers):
        return
    shown = depth.pictures_to_measure(layers)
    for look, some in zip((artist.depth, artist.normals), looks, strict=True):
        for name, path in some.items():
            work.go_on()
            if not path.exists():
                work.keep(path, look(Image.fromarray(shown[name][..., ::-1])))
    artist.rest()


def side_hair(work: Work) -> None:
    if not (work.where / HEAD_PICTURE).exists():
        return
    layers = _clean_head_layers(work.where)
    if not depth.has_open_face(layers):
        return
    painting = closeup.read_picture(work.where / HEAD_PICTURE)
    head = sides.TurnedHead(layers, _charts(work.where, layers))
    for slot, path in _side_pictures(work.where).items():
        if path.exists():
            continue
        yaw = SIDE_HAIR[slot] * FULL_TRAVEL["head_x"][1]
        side, seed = head.side(yaw, painting), work.config["generation"]["seed"]
        shown, mask = Image.fromarray(side.seen[..., ::-1]), Image.fromarray(side.mask)
        tries = []
        for n in range(SIDES_TO_CHOOSE_FROM):
            work.go_on()
            made = work.tools.artist.side_hair(shown, mask, work.job.costume, seed + n)
            tries.append(np.asarray(made.convert("RGB"))[..., ::-1])
        rest = head.at_rest(yaw, side, sides.least_odd(side, tries))
        work.keep(path, png(Image.fromarray(rest[..., [2, 1, 0, 3]])))
    work.tools.artist.rest()


def _side_pictures(where: Path) -> dict[str, Path]:
    return {slot: where / f"layers/head/sides/{slot}.png" for slot in SIDE_HAIR}


def _charts(where: Path, layers: dict[str, closeup.Art]) -> dict[str, depth.Picture]:
    depths, normals = (
        {name: np.asarray(picture(path))[..., ::-1] for name, path in some.items()}
        for some in _depth_and_normals(where)
    )
    return depth.charts(layers, depths, normals)


def _depth_and_normals(where: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    depths, normals = (
        {name: where / f"layers/head/measured/{name}_{kind}.png" for name in (SKIN, HAIR)}
        for kind in ("depth", "normal")
    )
    return depths, normals


def _clean_head_layers(where: Path) -> dict[str, closeup.Art]:
    return closeup.clean_layers(
        closeup.read_picture(where / HEAD_PICTURE), closeup.layers(where / "layers/head")
    )


def _draw_mole(work: Work, person: Path, within: str = "") -> None:
    side = work.job.drawing.mole
    if not side:
        return
    run, mine = (
        read(person / "layers/head/layers.json"),
        work.read(f"{within}layers/head/layers.json"),
    )
    eye = next(one for one in run["layers"] if one["name"] == f"irides-{side[0]}")
    folder = work.where / within
    skin = next(one for one in mine["layers"] if one["name"] == "face")
    with Image.open(person / f"layers/head/parts/irides-{side[0]}.png") as image:
        rows, columns = np.nonzero(np.asarray(image.getchannel("A")) > 128)
    at = eye["left"] + float(np.median(columns)), eye["top"] + float(np.median(rows))
    size, box = run["width"], work.config["seethrough"]["head_box"]
    scale = (box[2] - box[0]) / size
    for file, left, top, k in (
        (folder / "layers/head/parts/face.png", -skin["left"], -skin["top"], 1.0),
        (folder / HEAD_PICTURE, 0, 0, 1.0),
        (folder / "painting.png", box[0], box[1], scale),
    ):
        if file.exists():
            with Image.open(file) as image:
                image.load()
            spot = (at[0] * k + left, at[1] * k + top)
            work.keep(file, png(portrait.draw_mole(image, spot, side, size * k)))


def split(work: Work, part: str, within: str = "") -> None:
    out, order = f"{within}layers/{part}", work.job.garment
    quick = within or (order and order.part == "face")
    work.fresh(out)
    work.rig(
        "inputs", "--source", f"{within}painting.png", "--config", "config.json",
        "--out", f"{within}inputs",
    )  # fmt: skip
    image = f"{within}inputs/st_input_{part}.png"
    if part == "head" and (work.where / f"{within}{HEAD_PICTURE}").exists():
        image = f"{within}{HEAD_PICTURE}"
    said = work.rig(
        "comfy", "seethrough", "--image", image, "--out", out,
        "--host", work.tools.comfy, "--resolution", 1280, "--offload", "--lama",
        "--wait", 3600, "--timeout", 7200, *(["--steps", FACE_STEPS] if quick else []),
    )  # fmt: skip
    if not (work.where / out / "layers.json").exists():
        (work.where / "seethrough.log").write_text(said, encoding="utf-8")
        raise Blocked(f"See-through 沒拆出來：{tail(said)}（全部的輸出在 seethrough.log）")


def plan(work: Work) -> None:
    said = work.rig(
        "assemble", "--propose-plan", "--source", "painting.png", "--full", "layers/full",
        "--head", "layers/head", "--config", "config.json",
    )  # fmt: skip
    settings = work.config
    settings["assemble"].update(plan_from(said))
    work.config = settings


def faces(work: Work) -> None:
    settings = work.config
    sets = _faces(work, settings) if work.job.drawing.faces else []
    clothes = [a for a in settings["assemble"].pop("alternates", []) if not _is_face(a)]
    if sets or clothes:
        settings["assemble"]["alternates"] = sets + clothes
    work.config = settings


def _faces(work: Work, settings: Document) -> list[Document]:
    layout, feelings = settings["assemble"]["plan"], work.job.drawing.faces
    base, mask, box = _face_canvas(work.where, settings)
    large = base.name == HEAD_PICTURE
    for n, (name, words) in enumerate(feelings.items()):
        work.go_on()
        path = work.where / f"alt/{name}/painting.png"
        if not path.exists():
            seed = settings["generation"]["seed"] + n
            made = work.tools.artist.face(base, mask, box, work.job.costume, words, seed)
            if large:
                work.keep(path.with_name(HEAD_PICTURE), made)
                made = portrait.figure_with_head(work.where, path.with_name(HEAD_PICTURE), settings)
            work.keep(path, made)
            print(f"　畫好表情 {name}")
    work.tools.artist.rest()
    sets = []
    for name in feelings:
        work.go_on()
        folder, finished = f"alt/{name}/", work.where / f"alt/{name}/split"
        if not finished.exists():
            split(work, "head", folder)
            if large:
                _draw_mole(work, work.where, folder)
            finished.touch()
            print(f"　拆好表情 {name}")
        mine = {part: tag for part, run, tag in layout if run == "head" and part in FACE_PARTS}
        drawn = [p for p, tag in mine.items() if has_art(work.where / folder / "layers/head", tag)]
        hidden = [part for part in mine if part not in drawn]
        one = {
            "name": name, "source": f"{folder}painting.png", "full": "layers/full",
            "head": f"{folder}layers/head", "parts": drawn,
        }  # fmt: skip
        sets.append(one | ({"hides": hidden} if hidden else {}))
    return sets


def _is_face(alternate: Document) -> bool:
    return str(alternate["source"]).startswith("alt/")


def touchup(work: Work) -> None:
    settings, pose = work.config, work.read("pose.json")
    plan, joints = settings["assemble"]["plan"], shoulder_discs(pose)

    def correct(out: str, source: str, full: str, head: str, **how: Any) -> None:
        work.tools.correct(
            work.where / source, work.where / out, plan, work.where / full, work.where / head,
            settings["seethrough"]["head_box"], joints, **how,
        )  # fmt: skip

    def alternate(one: Document) -> None:
        work.go_on()
        folder, source, how = f"alt/{one['name']}", one["source"], {}
        if not _is_face(one):
            worn = one["parts"]
            how = {"base": work.where / "layers/clean", "worn": worn, "arms": arm_points(pose)}
            picture = only_clothes(
                work.where, work.where / source, work.where / one["full"], plan, worn
            )
            source = f"{folder}/painting.png"
            work.keep(work.where / source, picture)
        work.fresh(f"{folder}/layers/clean")
        correct(f"{folder}/layers/clean", source, one["full"], one["head"], square=True, **how)

    work.fresh("layers/clean")
    correct("layers/clean", "painting.png", "layers/full", "layers/head")
    if (work.where / HEAD_PICTURE).exists():
        _collar(work, pose)
    with ThreadPoolExecutor(CORRECTIONS_AT_ONCE) as pool:
        list(pool.map(alternate, settings["assemble"].get("alternates", [])))
    if (work.where / HEAD_PICTURE).exists():
        _large_head_layers(work, [one["name"] for one in settings["assemble"].get("alternates", [])
                      if _is_face(one)])  # fmt: skip


def _collar(work: Work, pose: Document) -> None:
    raw = closeup.layers(work.where / "layers/head")
    worn = [raw[name] for name in closeup.CLOTHES_BESIDE_THE_HEAD if name in raw]
    if not worn:
        return
    both = np.maximum(worn[0][1], worn[-1][1])
    run = work.read("layers/clean/layers.json")
    line = round(pose["points"]["neck"][1] * run["width"] / pose["width"])
    for one in run["layers"]:
        if one["name"] in closeup.CLOTHES_BESIDE_THE_HEAD:
            closeup.without_scraps(
                work.where / f"layers/clean/parts/{one['name']}.png", (one["left"], one["top"]),
                both, work.config["seethrough"]["head_box"], line,
            )  # fmt: skip


def _large_head_layers(work: Work, feelings: list[str]) -> None:
    work.go_on()
    work.fresh(FOLDER.as_posix())
    folder, usual = work.where / FOLDER, _clean_head_layers(work.where)
    folder.mkdir()
    names = [name for name in feelings if (work.where / "alt" / name / HEAD_PICTURE).exists()]
    with ThreadPoolExecutor(CORRECTIONS_AT_ONCE) as pool:
        found = list(pool.map(lambda name: _clean_head_layers(work.where / "alt" / name), names))
    others = {
        name: closeup.match_usual_face(one, usual) for name, one in zip(names, found, strict=True)
    }
    charts = _charts(work.where, usual) if depth.has_open_face(usual) else None
    beside = {
        slot: closeup.read_layer(path)
        for slot, path in _side_pictures(work.where).items()
        if path.exists()
    }
    box = work.config["seethrough"]["head_box"]
    closeup.save(folder, {"": usual} | others, box, charts, beside)


def put_on(work: Work) -> None:
    garment = work.job.garment
    assert garment
    person = work.where.parent / garment.of
    if garment.part == "coat" and take_her_skirt_out_of(work.where, person):
        print("　外套和底下的裙子分開了")
    if garment.worn_open:
        show_her_own_sweater_in_the_opening(work.where, person)
        print("　開口裡換成她自己的毛衣了")
    wear(person, work.where, garment.alias or garment.part, part=garment.part)
