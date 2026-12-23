"""C1 · Paints other clothes over a finished person and hands them over to put on and take off."""

from collections.abc import Sequence
from pathlib import Path
from typing import get_args

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...core.contracts import Emotion
from ..build import read, write
from . import accessories, restore
from .anatomy import arm_points
from .painting import Mask

CLOTHES = {"coat": ("topwear", "handwear_r", "handwear_l"), "skirt": ("bottomwear",)}
PARTS = (*CLOTHES, "accessories")


def region(person: Path, part: str) -> Mask:
    """Where the clothes or accessories may be painted, in painting pixels."""
    if not (person / "layers/clean/layers.json").exists():
        raise ValueError(f"「{person.name}」還沒校正圖層，請先執行 redo {person.name} touchup")
    with Image.open(person / "painting.png") as image:
        w, h = image.size
    config = read(person / "config.json")
    plan = config["assemble"]["plan"]
    layers = restore.read_run(person / "layers/clean", (w, h))
    owner = np.zeros((h, w), np.int32)
    ids = {name: i for i, (name, _, _) in enumerate(plan, 1)}
    for name, _, tag in plan:
        if tag in layers:
            owner[restore.whole(layers[tag], (w, h)) > restore.SOLID] = ids[name]

    def visible(name: str) -> Mask:
        seen: Mask = owner == ids.get(name, -1)
        return seen

    if part == "accessories":
        head = config["seethrough"]["head_box"]
        return accessories.mask(head, visible("ear_r"), visible("ear_l"))

    # Lengths are in half shoulder widths.
    pose = read(person / "pose.json")
    points = {name: np.array(at) * w / pose["width"] for name, at in pose["points"].items()}
    unit = float(np.linalg.norm(points["l_shoulder"] - points["r_shoulder"]) / 2)
    cx, neck = points["neck"]
    y, x = np.ogrid[:h, :w]
    arms = visible("handwear_r") | visible("handwear_l")
    waist = np.flatnonzero(visible("bottomwear").any(axis=1))
    if part == "skirt":
        if not waist.size:
            raise ValueError(f"「{person.name}」看不到 bottomwear")
        shoes = np.flatnonzero(visible("shoes").any(axis=1))
        hem = shoes[0] if shoes.size else min(points[f"{side}_ankle"][1] for side in "rl")
        top = waist[0] + 0.6 * unit
        width = 1.7 * unit + np.clip((y - top) * 0.3, 0, unit)
        skirt: Mask = (y >= top) & (y < hem) & (abs(x - cx) <= width) & ~arms
        return skirt

    size = 2 * round(0.2 * unit) + 1
    round_brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.dilate((visible("topwear") | arms).astype(np.uint8), round_brush)
    for _, *lower in arm_points(pose).values():
        elbow, wrist = (np.array(at) * w for at in lower)
        dx, dy = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        normal = np.array([-dy, dx]) * unit
        sleeve = [
            elbow - 0.75 * normal, wrist - 0.5 * normal, wrist + 0.5 * normal,
            elbow + 0.75 * normal,
        ]  # fmt: skip
        cv2.fillConvexPoly(mask, np.rint(sleeve).astype(np.int32), 1)
        # The cuff ends square to the forearm.
        past = (x - wrist[0]) * dx + (y - wrist[1]) * dy
        mask[(past >= 0) & (abs(x - wrist[0]) < 1.8 * unit)] = 0
    # From the waist the hem widens down to the hips and leaves the hands free.
    hip = (points["l_hip"][1] + points["r_hip"][1]) / 2
    start = waist[0] if waist.size else hip - 2.5 * unit
    hem_area = (y >= start) & (y <= hip) & (abs(x - cx) <= unit + 0.3 * (y - start)) & ~arms
    # The face and the V of the collar stay.
    collar = np.clip(0.5 * unit - (y - neck) * 0.8, 0, 0.5 * unit)
    coat: Mask = (
        ((mask > 0) | hem_area)
        & ~visible("face")
        & (y >= (points["nose"][1] + neck) / 2)
        & (abs(x - cx) >= collar)
    )
    return coat


def choices(paths: Sequence[Path], out: Path, box: tuple[int, int, int, int] | None = None) -> None:
    """The paintings side by side, with their numbers."""
    font = ImageFont.load_default(44)
    with Image.open(paths[0]) as image:
        width = 840 if box else round(image.width * 840 / image.height)
    sheet = Image.new("RGB", (width * len(paths), 900), "white")
    pen = ImageDraw.Draw(sheet)
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            cell = image.resize((width, 840), Image.Resampling.LANCZOS, box=box)
            sheet.paste(cell, (i * width, 60))
        pen.text(((i + 0.5) * width, 30), str(i + 1), font=font, fill="black", anchor="mm")
    sheet.save(out)


def check_name(alias: str) -> None:
    if alias in get_args(Emotion):
        raise ValueError(f"「{alias}」是表情的名稱，請換一個")


def wear(
    person: Path, garment: Path, alias: str, parts: Sequence[str] | None = None, *, part: str = ""
) -> None:
    """Enter the parts of another painting in the settings of the person."""
    config = read(person / "config.json")
    check_name(alias)
    for needed in ("painting.png", "layers/full/layers.json"):
        if not (garment / needed).exists():
            raise ValueError(f"「{garment.name}」還沒有 {needed}，要先畫好並拆完全身")
    known = [row[0] for row in config["assemble"]["plan"]]
    if parts is None:
        parts = [name for name in CLOTHES[part or alias] if name in known]
    if unknown := [part for part in parts if part not in known]:
        raise ValueError(f"「{person.name}」沒有這些部位：{'、'.join(unknown)}")
    others = [a for a in config["assemble"].get("alternates", []) if a["name"] != alias]
    entry = {
        "name": alias,
        "source": f"../{garment.name}/painting.png",
        "full": f"../{garment.name}/layers/full",
        "head": "layers/head",
        "parts": list(parts),
    }
    config["assemble"]["alternates"] = [*others, entry]
    write(person / "config.json", config, sort=False)
