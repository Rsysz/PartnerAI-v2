"""C2 · Prepare corrected See-through layers for rig-c and mask the face for repainting."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..validation import Document

FACE_PARTS = (
    "face", "eyewhite_r", "eyewhite_l", "iris_r", "iris_l", "mouth",
    "lash_r", "lash_l", "brow_l", "brow_r",
)  # fmt: skip
"""Skin and features to repaint under the fringe."""


def single(where: Path, cfg: Document) -> Document:
    """Give rig-c one run at the painting's resolution.

    Each alternate still needs a head run, so use the same run twice.
    Changing any part of a limb requires every segment of that limb.
    """

    def meta(folder: str) -> Document:
        run: Document = json.loads((where / folder / "layers.json").read_text(encoding="utf-8"))
        return run

    def pieces(parts: list[str]) -> list[str]:
        limbs = cfg.get("limbs", {}).values()
        whole = [limb for limb in limbs if any(s["from"] in parts for s in limb["segments"])]
        cut = {s["from"] for limb in limbs for s in limb["segments"]}
        return [part for part in parts if part not in cut] + [
            s["part"] for limb in whole for s in limb["segments"]
        ]

    base, assemble = meta("layers/clean"), cfg["assemble"]
    there = {layer["name"] for layer in base["layers"]}
    tags = {part: tag for part, _, tag in assemble["plan"] if tag in there}
    sets = []
    for alt in assemble.get("alternates", []):
        folder = f"alt/{alt['name']}/layers/clean"
        drawn = {layer["name"] for layer in meta(folder)["layers"]}
        shown = [part for part in alt["parts"] if tags.get(part) in drawn]
        gone = [
            part
            for part in (*alt["parts"], *alt.get("hides", []))
            if part in tags and part not in shown
        ]
        source = f"{folder}/painting.png"  # restore.fit may have moved the sleeves.
        sets.append(
            {
                "name": alt["name"],
                "source": source if (where / source).exists() else alt["source"],
                "full": folder,
                "head": folder,
                "head_box": cfg["seethrough"]["head_box"],
                "parts": pieces(shown),
                **({"hides": pieces(gone)} if gone else {}),
            }
        )
    split = {key: value for key, value in cfg["seethrough"].items() if key != "head_box"}
    return {
        **cfg,
        "seethrough": {**split, "resolution": max(base["width"], base["height"])},
        "assemble": {
            **assemble,
            "plan": [[part, "full", tag] for part, tag in tags.items()],
            "extend_below_crop": [],
            **({"alternates": sets} if sets else {}),
        },
    }


def has_art(run: Path, tag: str) -> bool:
    """Whether See-through painted anything on this layer."""
    path = run / "parts" / f"{tag}.png"
    if not path.exists():
        return False
    with Image.open(path) as im:
        return im.mode == "RGBA" and cast(int, im.getchannel("A").getextrema()[1]) > 128


def face_mask(head: Path, plan: Sequence[Sequence[str]]) -> Image.Image:
    """An L mask on the head canvas (1280). Leave the fringe in place."""
    meta = json.loads((head / "layers.json").read_text(encoding="utf-8"))
    at = {layer["name"]: (layer["left"], layer["top"]) for layer in meta["layers"]}

    def layer(tag: str) -> NDArray[np.bool_]:
        canvas = Image.new("L", (meta["width"], meta["height"]), 0)
        path = head / "parts" / f"{tag}.png"
        if tag in at and path.exists():
            with Image.open(path) as im:
                canvas.paste(im.convert("RGBA").getchannel("A"), at[tag])
        return np.asarray(canvas) > 128

    tags = {part: tag for part, source, tag in plan if source == "head"}
    face = np.zeros((meta["height"], meta["width"]), bool)
    for part in FACE_PARTS:
        if part in tags:
            face |= layer(tags[part])
    for part, tag in tags.items():
        if part.startswith("hair"):
            face &= ~layer(tag)
    return Image.fromarray(face.astype(np.uint8) * 255)
