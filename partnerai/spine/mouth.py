from copy import copy
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .mesh import Array, Mesh, Sheet, Triangle, _cells, turning
from .relief import AIM_DISTANCE
from .texture import add_pictures
from .weights import Document, _place

INSIDE = "mouth_in"
TEETH_SHARE = 0.16
TEETH_APPEAR_AT = 0.55
OPEN_IF_HIGHER_THAN = 0.3
LARGEST_OPENING = 0.42
OPEN_LINE_CALMS_BY = 0.75


def _inside_picture() -> Image.Image:
    x, y = np.meshgrid(np.linspace(-1, 1, 192), np.linspace(0, 1, 128))
    light = (y * (1 - 0.6 * x**2))[..., None]
    colour = [84, 32, 40] + light * [80, 36, 38]
    tongue = np.clip((y - 0.5 - 0.45 * x**2) / 0.12, 0, 1)
    teeth = np.clip((0.14 - y - 0.16 * x**4) / 0.045, 0, 1)
    teeth *= np.clip(y / 0.055, 0, 1) * (1 - 0.45 * x**2)
    for tint, share in (([218, 132, 134], tongue), ([251, 229, 226], teeth)):
        colour += (tint - colour) * share[..., None]
    return Image.fromarray(colour.astype(np.uint8)).convert("RGBA")


def _colour_and_ink(page: Image.Image, atlas: str, name: str) -> Image.Image:
    lines = atlas.splitlines()
    fields = {}
    for line in lines[lines.index(name) + 1 :]:
        if ":" not in line:
            break
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    x, y, w, h = map(int, fields["bounds"].split(","))
    if fields.get("rotate") in ("90", "true"):
        part = page.crop((x, y, x + h, y + w)).transpose(Image.Transpose.ROTATE_270)
    else:
        part = page.crop((x, y, x + w, y + h))
    left, low, wide, high = map(int, fields.get("offsets", f"0,0,{w},{h}").split(","))
    whole = Image.new("RGBA", (wide, high))
    whole.paste(part, (left, high - h - low))
    return whole


def _lip_line(ink: Array, columns: NDArray[np.intp]) -> Array:
    rows = np.arange(ink.shape[0])[:, None] + 0.5
    dark = ink[:, columns] == ink[:, columns].max(0)
    line = (rows * dark).sum(0) / dark.sum(0)
    points = np.linspace(columns[0], columns[-1], 17)
    distance = (columns - points[:, None]) / (np.ptp(columns) / 32)
    weight = np.exp(-0.5 * distance**2)
    return np.asarray(weight @ line / weight.sum(1))


class Mouth:
    def __init__(self, mesh: Mesh, art: Image.Image) -> None:
        grey, alpha = np.asarray(art.convert("LA")).transpose(2, 0, 1)
        sheet = Sheet(alpha, mesh)
        solid = sheet.solid
        columns = np.flatnonzero(solid.any(0))
        self.mesh, self.size = mesh, np.array(art.size)
        self.origin = np.array([-0.5, -0.5, 1]) @ sheet.back
        self.axes = sheet.back[:2]
        self.left, self.right = int(columns[0]), int(columns[-1]) + 1
        self.wide = self.right - self.left
        self.middle = (self.left + self.right) / 2

        top = solid.argmax(0)
        below = np.arange(art.height)[:, None] >= top
        stroke = solid & ~np.logical_or.accumulate(below & ~solid)
        inner = columns[
            (columns > self.left + self.wide / 4) & (columns < self.right - self.wide / 4)
        ]
        self.open = np.median(stroke[:, inner].sum(0)) > OPEN_IF_HIGHER_THAN * self.wide
        self.top = float(np.median(top[columns]))
        if not self.open:
            ink = (256.0 - grey) * alpha * stroke
            self.line = _lip_line(ink, columns)

    def follow_head_turns(self, clips: Document, name: str) -> dict[str, list[tuple[float, Array]]]:
        mesh = self.mesh
        bones = [b for some in mesh.weights for b in some]
        spins = np.array([turning(mesh.places[b].degrees) for b in bones])
        pixels = np.repeat(mesh.uvs * self.size, [len(w) for w in mesh.weights], axis=0)
        fit = np.linalg.pinv(np.c_[pixels - [self.middle, self.top], np.ones(len(pixels))])
        turns: dict[str, list[tuple[float, Array]]] = {}
        for clip, limit in (("head_x", 0.12), ("head_y", 0.06)):
            tracks = clips.get(clip, {}).get("attachments", {}).get("default", {}).get("mouth", {})
            if name not in tracks:
                continue
            keys = turns[clip] = []
            for key in tracks[name]["deform"]:
                move = np.zeros((2, 2))
                if "vertices" in key:
                    local = np.array(key["vertices"]).reshape(-1, 2)
                    world = np.einsum("nij,nj->ni", spins, local)
                    move = (fit @ world @ np.linalg.inv(self.axes))[[0, 2]]
                    move[0, 0] = max(move[0, 0], -limit)
                keys.append((key["time"], move))
        return turns

    def build(self, skin: Document, clips: Document, name: str) -> None:
        turns = self.follow_head_turns(clips, name)

        def attach(
            slot: str, mesh: Mesh, at: Array, steps: list[tuple[float, Array]], rounder: Array
        ) -> None:
            skin.setdefault(slot, {})[name] = mesh.json()

            def key(clip: str, moves: list[tuple[float, Array]]) -> None:
                tracks = clips[clip]["attachments"]["default"].setdefault(slot, {})
                keys = []
                for time, move in moves:
                    row: Document = {"time": time}
                    if move.any():
                        row["vertices"] = (
                            mesh.local_offsets(move @ self.axes).round(5).ravel().tolist()
                        )
                    keys.append(row)
                tracks[name] = {"deform": keys}

            across = np.c_[at[:, 0] - self.middle, np.ones(len(at))]
            for clip, keys in turns.items():
                key(clip, [(time, across @ move) for time, move in keys])
            key("mouth_y", steps)
            key("mouth_x", [(0, np.zeros_like(at)), (1, rounder)])

        if self.open:
            at = self.mesh.uvs * self.size
            shut = np.zeros_like(at)
            shut[:, 1] = 0.55 * (self.top - at[:, 1])
            rounder = np.zeros_like(at)
            rounder[:, 0] = 0.4 * (self.middle - at[:, 0])
            rest = np.zeros_like(at)
            attach("mouth", self.mesh, at, [(0, rest), (0.2, shut), (1, rest)], rounder)
            return

        t = -np.cos(np.linspace(0, np.pi, 49))
        x = self.middle + self.wide * t / 2
        line = np.interp(x, np.linspace(self.left + 0.5, self.right - 0.5, 17), self.line)
        edge = np.unique(np.r_[0, x, self.size[0]])
        seam = np.interp(edge, x, line)
        wide, rounder = self.lip_paths(edge, seam)
        lips = np.c_[np.tile(edge, 4), np.r_[0 * seam, seam, seam, 0 * seam + self.size[1]]]
        mesh = self.strip(lips, lips / self.size, _cells(1, len(edge) - 1))
        offset = 2 * len(edge)
        mesh.triangles += [(a + offset, b + offset, c + offset) for a, b, c in mesh.triangles[:]]
        spread, rounded = (np.vstack([a, a, b, b]) for a, b in (wide, rounder))
        attach("mouth", mesh, lips, [(0, np.zeros_like(lips)), (1, spread)], rounded)

        at = np.tile(np.c_[x, line], (3, 1))
        uv = np.c_[np.tile(0.5 + 0.49 * t, 3), np.repeat([0.01, TEETH_SHARE, 0.99], len(x))]
        cells = _cells(2, len(x) - 1)
        mesh = self.strip(at, uv, cells)
        columns = (edge >= self.left) & (edge <= self.right)
        top, low = wide[:, columns]
        hidden = TEETH_APPEAR_AT * np.vstack([top, top, low])
        shown = np.vstack([top, top + TEETH_SHARE * (low - top), low])
        a, b = rounder[:, columns]
        steps = [(0, np.zeros_like(at)), (TEETH_APPEAR_AT, hidden), (1, shown)]
        attach(INSIDE, mesh, at, steps, np.vstack([a, a, b]))

    def strip(self, at: Array, uv: Array, cells: list[Triangle]) -> Mesh:
        mesh = copy(self.mesh)
        mesh.at = self.origin + at @ self.axes
        mesh.uvs, mesh.triangles = uv, cells
        mesh.weights = [{mesh.bone: 1.0}] * len(at)
        return mesh

    def lip_paths(self, x: Array, line: Array) -> tuple[Array, Array]:
        t = np.clip(2 * (x - self.middle) / self.wide, -1, 1)
        arch = 1 - t**2
        inward, height = -0.12 * self.wide * t, LARGEST_OPENING * self.wide
        upper, lower = -0.12 * height * arch**0.4, height * arch**0.6
        flat = OPEN_LINE_CALMS_BY * (np.polyval(np.polyfit(t, line, 2), t) - line) * (arch > 0)
        wide = np.array([np.c_[inward, upper + flat], np.c_[inward, lower + flat]])
        inward, height = -0.3 * self.wide * t, 0.36 * self.wide
        mid = self.line[8] - line + 0.44 * height
        half = 0.56 * height * np.sqrt(arch)
        oval = np.array([np.c_[inward, mid - half], np.c_[inward, mid + half]])
        return wide, oval - wide


def add_mouth(skeleton: Document, atlas: str, picture: Path, sets: Document) -> None:
    slots = skeleton.get("slots", [])
    slot = next((s for s in slots if s["name"] == "mouth"), None)
    if not slot:
        return
    skin = next(s for s in skeleton["skins"] if s["name"] == "default")["attachments"]
    bones = skeleton["bones"]
    index = [bone["name"] for bone in bones].index(slot["bone"])
    places = _place(bones)
    clips = skeleton.setdefault("animations", {})
    for axis in "yx":
        clips[f"mouth_{axis}"] = {"attachments": {"default": {}}}
    with Image.open(picture) as page:
        for name, item in skin["mouth"].items():
            mesh = Mesh(item, index, places)
            made = Mouth(mesh, _colour_and_ink(page, atlas, item.get("path", name)))
            made.build(skin, clips, name)

    bones.append({"name": "mouth_aim", "parent": bones[0]["name"]})
    clips["mouth_y"]["slider"] = {"mouth_x": {"mix": [{"value": 0}, {"time": 1, "value": 1}]}}
    skeleton["constraints"] = [
        {
            "type": "slider", "name": f"mouth_{axis}", "animation": f"mouth_{axis}",
            "bone": "mouth_aim", "local": True, "additive": True, "property": axis,
            "scale": scale / AIM_DISTANCE, "mix": mix,
        }
        for axis, scale, mix in (("y", -1, 1), ("x", 1, 0))
    ] + skeleton.get("constraints", [])  # fmt: skip

    if INSIDE not in skin:
        return
    for item in skin[INSIDE].values():
        item["path"] = INSIDE
    add_pictures({INSIDE: _inside_picture()}, picture.parent)
    behind = {"name": INSIDE, "bone": slot["bone"]}
    if slot.get("attachment") in skin[INSIDE]:
        behind["attachment"] = slot["attachment"]
    slots.insert(slots.index(slot), behind)
    for group in sets.values():
        changes = group.get("slots", {})
        if "mouth" in changes:
            name = changes["mouth"]
            changes[INSIDE] = name if name in skin[INSIDE] else None
        elif "mouth" in group.get("hides", []):
            group["hides"].append(INSIDE)
