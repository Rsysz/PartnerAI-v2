"""C1 · From the description to layers that add up to the painting again."""

import json
import re
import shutil
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from PIL import Image

from ..build import read
from ..validation import Document
from . import accessories, dressing, hands
from .anatomy import arm_points, shoulders
from .jobs import CANDIDATES, Garment, choose, load, wear
from .layers import FACE_PARTS, face_mask, has_art
from .painting import POSE, config, png
from .rigc import plan_from, tail
from .stops import Blocked
from .tidy import only_clothes
from .work import Work


def paint(work: Work) -> None:
    """Several paintings. The model picks the best face, and the user the best garment."""
    job, artist = work.job, work.tools.artist
    settings = config(job.drawing, job.costume, job.seed)
    if garment := job.garment:
        person = work.where.parent / garment.of
        draw, box = _over(work, person, garment)
        if box:
            settings["seethrough"]["head_box"] = box
        shutil.copyfile(person / "pose.json", work.where / "pose.json")
        work.config = settings
        made = _candidates(work, draw)
        dressing.choices(made, work.where / "choices.png", box)
        job.choose = True
        return
    shutil.copyfile(POSE, work.where / "pose.json")
    work.fresh("alt")  # the faces of another painting would not fit
    work.fresh("layers/clean")
    work.config = settings
    made = _candidates(work, lambda seed: artist.person(job.costume, seed))
    scores = work.tools.judge(made)
    work.write("scores.json", {p.name: vars(s) for p, s in zip(made, scores, strict=True)})
    good = [i for i, score in enumerate(scores) if score.good]
    if not good:
        raise RuntimeError(f"臉都不合格：{'；'.join(score.why for score in scores)}")
    choose(work.where, job.seed + min(good, key=lambda i: (scores[i].rank, -scores[i].points)))


def _over(
    work: Work, person: Path, garment: Garment
) -> tuple[Callable[[int], bytes], tuple[int, int, int, int] | None]:
    """How to paint something over her, and the square around her head if only that matters."""
    artist, base, words = work.tools.artist, person / "painting.png", work.job.costume
    if garment.part == "hand":
        close, area = hands.scene(person)
        return lambda seed: png(hands.join(person, artist.hand(close, area, words, seed))), None
    costume, settings = load(person).costume, read(person / "config.json")
    if garment.part == "face":
        box = tuple(settings["seethrough"]["head_box"])
        skin = face_mask(person / "layers/head", settings["assemble"]["plan"])
        return partial(artist.face, base, skin, box, costume, words), box
    mask = dressing.region(person, garment.part)
    if garment.part == "accessories":
        size = (mask.shape[1], mask.shape[0])
        box = accessories.crop(settings["seethrough"]["head_box"], size)
        return partial(artist.accessories, base, mask, box, costume, words, garment.avoid), box
    return partial(artist.garment, base, mask, garment.part, words, garment.avoid), None


def _candidates(work: Work, paint: Callable[[int], bytes]) -> list[Path]:
    """After an interruption the finished ones are still there."""
    made = []
    for seed in range(work.job.seed, work.job.seed + CANDIDATES):
        work.go_on()
        path = work.where / f"paint/{seed}.png"
        if not path.exists():
            work.keep(path, paint(seed))
        made.append(path)
    work.tools.artist.rest()  # the model that judges needs the graphics card
    return made


def full(work: Work) -> None:
    split(work, "full")


def head_box(work: Work) -> None:
    """The head is split once more on its own, because it is too small in the whole figure."""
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


def split(work: Work, part: str, within: str = "") -> None:
    """See-through takes about ten minutes for a picture."""
    out = f"{within}layers/{part}"
    work.fresh(out)
    work.rig(
        "inputs", "--source", f"{within}painting.png", "--config", "config.json",
        "--out", f"{within}inputs",
    )  # fmt: skip
    said = work.rig(
        "comfy", "seethrough", "--image", f"{within}inputs/st_input_{part}.png", "--out", out,
        "--host", work.tools.comfy, "--resolution", 1280, "--offload", "--lama",
        "--wait", 3600, "--timeout", 7200,
    )  # fmt: skip
    if not (work.where / out / "layers.json").exists():
        (work.where / "seethrough.log").write_text(said, encoding="utf-8")
        raise Blocked(f"See-through 沒拆出來：{tail(said)}（全部的輸出在 seethrough.log）")


def plan(work: Work) -> None:
    """Which part comes from which of the two runs, and what lies in front of what."""
    said = work.rig(
        "assemble", "--propose-plan", "--source", "painting.png", "--full", "layers/full",
        "--head", "layers/head", "--config", "config.json",
    )  # fmt: skip
    settings = work.config
    settings["assemble"].update(plan_from(said))
    work.config = settings


def faces(work: Work) -> None:
    """A face for each feeling, as parts that replace the usual ones."""
    settings = work.config
    sets = _faces(work, settings) if work.job.drawing.faces else []
    clothes = [a for a in settings["assemble"].pop("alternates", []) if not _is_face(a)]
    if sets or clothes:
        settings["assemble"]["alternates"] = sets + clothes
    work.config = settings


def _faces(work: Work, settings: Document) -> list[Document]:
    """All are painted before the first is split. The painting model and See-through do not fit
    on the graphics card together, and changing between them takes long."""
    layout, box = settings["assemble"]["plan"], settings["seethrough"]["head_box"]
    mask, feelings = face_mask(work.where / "layers/head", layout), work.job.drawing.faces
    for n, (name, words) in enumerate(feelings.items()):
        work.go_on()
        path = work.where / f"alt/{name}/painting.png"
        if not path.exists():
            seed = settings["generation"]["seed"] + n
            base = work.where / "painting.png"
            work.keep(path, work.tools.artist.face(base, mask, box, work.job.costume, words, seed))
            print(f"　畫好表情 {name}")
    work.tools.artist.rest()
    sets = []
    for name in feelings:
        work.go_on()
        folder, finished = f"alt/{name}/", work.where / f"alt/{name}/split"
        if not finished.exists():
            split(work, "head", folder)
            finished.touch()
            print(f"　拆好表情 {name}")
        mine = {part: tag for part, run, tag in layout if run == "head" and part in FACE_PARTS}
        drawn = [p for p, tag in mine.items() if has_art(work.where / folder / "layers/head", tag)]
        # Closed eyes have no iris. The usual one must not show.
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
    """Correct the layers of the person, of each face and of all clothes. The model paints more
    than the clothes, so first only they are laid over her own painting."""
    settings, pose = work.config, work.read("pose.json")
    runs: list[tuple[str, str, str, str, dict[str, Any]]] = [
        ("layers/clean", "painting.png", "layers/full", "layers/head", {})
    ]
    for one in settings["assemble"].get("alternates", []):
        how: dict[str, Any] = {"square": True}
        if not _is_face(one):
            how |= {"base": work.where / "layers/clean", "worn": one["parts"],
                    "arms": arm_points(pose)}  # fmt: skip
        out = f"alt/{one['name']}/layers/clean"
        runs.append((out, one["source"], one["full"], one["head"], how))
    for out, source, whole, close, how in runs:
        work.go_on()
        work.fresh(out)
        if "worn" in how:
            picture = only_clothes(
                work.where, work.where / source, work.where / whole,
                settings["assemble"]["plan"], how["worn"],
            )  # fmt: skip
            source = f"{out.removesuffix('/layers/clean')}/painting.png"
            work.keep(work.where / source, picture)
        work.tools.correct(
            work.where / source, work.where / out, settings["assemble"]["plan"],
            work.where / whole, work.where / close, settings["seethrough"]["head_box"],
            shoulders(pose), **how,
        )  # fmt: skip


def put_on(work: Work) -> None:
    """The person gets the finished garment and goes back into the queue."""
    garment = work.job.garment
    assert garment
    person = work.where.parent / garment.of
    wear(person, work.where, garment.alias or garment.part, part=garment.part)
