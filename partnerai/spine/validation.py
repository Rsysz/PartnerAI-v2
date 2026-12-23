"""C2 · Finds a broken rig before anybody has to look at it."""

import math
from collections.abc import Iterable
from typing import Any

from .weights import influences

Document = dict[str, Any]


def regions(atlas: str) -> set[str]:
    """The pictures in an atlas with one page called skeleton.png."""
    page, *lines = atlas.strip().splitlines()
    if page != "skeleton.png" or "" in lines:
        raise ValueError("圖集應該只有一頁 skeleton.png")
    return {line for line in lines if ":" not in line}


def validate(skeleton: Document, sets: Document, pictures: set[str]) -> None:
    """Raises ValueError and names the first part that is broken."""
    if not str(skeleton.get("skeleton", {}).get("spine", "")).startswith("4.3."):
        raise ValueError("只支援 Spine 4.3 的骨架")
    bones = _bones(skeleton["bones"])
    slots = _index(skeleton.get("slots", []), "插槽")
    for name, slot in slots.items():
        _known(slot["bone"], bones, f"插槽 {name} 的骨頭")
    worn = _attachments(skeleton, slots, len(bones), pictures)
    for name, slot in slots.items():
        if attachment := slot.get("attachment"):
            _known(attachment, worn.get(name, {}), f"插槽 {name} 原本的附件")
    _sets(sets, slots, worn)
    animations = skeleton.get("animations", {})
    constraints = _index(skeleton.get("constraints", []), "約束")
    for name, constraint in constraints.items():
        if constraint.get("type") == "slider":
            _known(constraint["animation"], animations, f"約束 {name} 的動畫")
        for bone in [*constraint.get("bones", []), constraint.get("bone")]:
            if bone is not None:
                _known(bone, bones, f"約束 {name} 的骨頭")
    for name, clip in animations.items():
        for part, known in (("bones", bones), ("slots", slots)):
            for target, tracks in clip.get(part, {}).items():
                _known(target, known, f"動畫 {name} 的 {part}")
                for track, keys in tracks.items():
                    _times(keys, f"動畫 {name} 的 {target}/{track}")
                for key in tracks.get("attachment", []) if part == "slots" else []:
                    if key.get("name"):
                        _known(key["name"], worn.get(target, {}), f"動畫 {name} 的附件")


def _bones(rows: list[Document]) -> dict[str, Document]:
    bones = _index(rows, "骨頭")
    if not bones:
        raise ValueError("骨架沒有骨頭")
    seen: set[str] = set()
    for name, bone in bones.items():
        parent = bone.get("parent")
        if (parent is None) != (not seen) or (parent is not None and parent not in seen):
            raise ValueError(f"骨頭 {name} 的上層 {parent} 不存在、排在後面，或有兩個起點")
        seen.add(name)
    return bones


def _attachments(
    skeleton: Document, slots: dict[str, Document], bones: int, pictures: set[str]
) -> dict[str, dict[str, Document]]:
    skins = _index(skeleton.get("skins", []), "外觀")
    worn: dict[str, dict[str, Document]] = skins.get("default", {}).get("attachments", {})
    for slot, attachments in worn.items():
        _known(slot, slots, "附件的插槽")
        for name, attachment in attachments.items():
            where = f"附件 {slot}/{name}"
            if attachment.get("type", "region") in ("region", "mesh"):
                picture = attachment.get("path") or attachment.get("name") or name
                _known(picture, pictures, f"{where} 的圖")
            for vertex in influences(attachment) or []:
                if any(not 0 <= bone < bones for bone, *_ in vertex):
                    raise ValueError(f"{where} 用了不存在的骨頭")
    return worn


def _sets(sets: Document, slots: dict[str, Document], worn: dict[str, dict[str, Document]]) -> None:
    for name, group in sets.get("sets", {}).items():
        for piece in group.get("pieces", []):
            _known(piece, sets["sets"], f"替換組 {name} 裡的一件")
        changes, hides = group.get("slots", {}), group.get("hides", [])
        if set(changes) & set(hides):
            raise ValueError(f"替換組 {name} 對同一個插槽又換又藏")
        for slot in [*changes, *hides]:
            _known(slot, slots, f"替換組 {name} 的插槽")
        for slot, attachment in changes.items():
            if attachment is not None:
                _known(attachment, worn.get(slot, {}), f"替換組 {name} 在 {slot} 的附件")


def _index(rows: list[Document], kind: str) -> dict[str, Document]:
    found: dict[str, Document] = {}
    for row in rows:
        name = row.get("name")
        if not name or name in found:
            raise ValueError(f"{kind}沒有名稱或名稱重複：{name}")
        found[name] = row
    return found


def _known(name: str, among: Iterable[str], what: str) -> None:
    if name not in among:
        raise ValueError(f"{what}不存在：{name}")


def _times(keys: list[Document], what: str) -> None:
    last = -1.0
    for key in keys:
        time = key.get("time", 0)
        if not math.isfinite(time) or time < 0 or time <= last:
            raise ValueError(f"{what} 的時間沒有遞增：{time}")
        last = time
