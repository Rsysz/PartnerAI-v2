import hashlib
import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .anatomy import limb_centre

Pixels = NDArray[np.uint8]
Mask = NDArray[np.bool_]
Field = NDArray[np.float32]
Labels = NDArray[np.int16]
View = tuple[slice, slice]
Size = tuple[int, int]
Layer = tuple[View, Field, Field]
Part = tuple[int, int, Pixels]
Discs = Mapping[str, Sequence[Sequence[float]]]

COVERED_ABOVE = 128
WHITE_RIM = 3
GAP_NEAR_SILHOUETTE = 14
SEAM_ERROR = 7
WIDEST_STRIP = 34
UNDERLAP = 26
FINE_LINES = ("hair", "eye", "iris", "lash", "mouth", "brow")
HEAD_PARTS = (*FINE_LINES, "face", "ear")
THINNEST_ATTACHMENT = 9
LARGEST_CRUMB = 60
HIDDEN_INSET = 16
JAW_LINE_WIDTH = 3
SAME_COLOUR_WITHIN = 14
HEM_RISES_BY = {("bottomwear", "topwear"): 44}
NEVER_UNDERLAP = {("legwear", "shoes")}


def read(path: Path) -> Pixels | None:
    data = np.fromfile(str(path), np.uint8)
    return cast(Pixels | None, cv2.imdecode(data, cv2.IMREAD_UNCHANGED))


def read_run(folder: Path, size: Size, box: Sequence[float] | None = None) -> dict[str, Layer]:
    meta = json.loads((folder / "layers.json").read_text(encoding="utf-8"))
    w, h = size
    if box:
        k, dx, dy = (box[2] - box[0]) / meta["width"], box[0], box[1]
    elif (meta["width"], meta["height"]) == (w, h):
        k, dx, dy = 1, 0, 0
    else:
        side = max(w, h)
        k, dx, dy = side / meta["width"], -((side - w) // 2), -((side - h) // 2)
    found: dict[str, Layer] = {}
    for layer in meta["layers"]:
        path = folder / "parts" / f"{layer['name']}.png"
        raw = read(path) if path.exists() else None
        if (
            raw is None
            or raw.ndim != 3
            or raw.shape[2] != 4
            or not (raw[..., 3] > COVERED_ABOVE).any()
        ):
            continue
        art = raw.astype(np.float32)
        art[..., :3] *= art[..., 3:] / 255
        if k < 0.6:
            art = cast(Field, cv2.blur(art, (round(1 / k),) * 2))
        x, y = k * layer["left"] + dx, k * layer["top"] + dy
        left, top = max(0, int(x)), max(0, int(y))
        wide = min(w, int(x + k * art.shape[1]) + 1) - left
        high = min(h, int(y + k * art.shape[0]) + 1) - top
        if wide <= 0 or high <= 0:
            continue
        turn = np.array(
            [[k, 0, x + 0.5 * k - 0.5 - left], [0, k, y + 0.5 * k - 0.5 - top]], np.float32
        )
        art = cast(Field, cv2.warpAffine(art, turn, (wide, high), flags=cv2.INTER_LINEAR))
        colour = np.clip(art[..., :3] / np.maximum(art[..., 3:] / 255, 1e-3), 0, 255)
        found[layer["name"]] = (
            (slice(top, top + high), slice(left, left + wide)),
            cast(Field, colour),
            art[..., 3],
        )
    return found


def on_whole_canvas(layer: Layer, size: Size) -> Pixels:
    out = np.zeros((size[1], size[0]), np.uint8)
    out[layer[0]] = np.clip(np.round(layer[2]), 0, 255)
    return out


def save_run(
    folder: Path,
    parts: dict[str, Part],
    tags: Mapping[str, str],
    size: Size,
    source: bytes,
    square: bool = False,
) -> None:
    w, h = (max(size),) * 2 if square else size
    dx, dy = (w - size[0]) // 2, (h - size[1]) // 2
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    layers = []
    for depth, (part, (left, top, art)) in enumerate(reversed(parts.items())):
        name = tags[part]
        rows, cols = _box(art[..., 3] > 0, 0)
        art, left, top = art[rows, cols], left + cols.start, top + rows.start
        for end, image in (
            ("", art),
            ("_depth", np.full(art.shape[:2], min(255, 8 * depth + 8), np.uint8)),
        ):
            cv2.imencode(".png", image)[1].tofile(str(folder / "parts" / f"{name}{end}.png"))
        layers.append(
            {
                "name": name,
                "filename": f"{name}.png",
                "left": left + dx,
                "top": top + dy,
                "right": left + dx + art.shape[1],
                "bottom": top + dy + art.shape[0],
                "depth_median": (8 * depth + 8) / 255,
                "depth_filename": f"{name}_depth.png",
            }
        )
    meta = {
        "prefix": "partnerai_clean",
        "timestamp": hashlib.sha256(source).hexdigest()[:16],
        "width": w,
        "height": h,
        "layers": layers,
    }
    (folder / "layers.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def spread(colour: Field, known: Mask) -> Field:
    def level(art: Field, w: Field) -> Field:
        h, k = w.shape
        if min(h, k) <= 2 or w.min() >= 1:
            mean = (art * w[..., None]).sum((0, 1)) / max(float(w.sum()), 1e-6)
            return art * w[..., None] + mean * (1 - w[..., None])
        half = (max(1, (k + 1) // 2), max(1, (h + 1) // 2))
        less = cv2.resize(w, half, interpolation=cv2.INTER_AREA)
        small = cv2.resize(art * w[..., None], half, interpolation=cv2.INTER_AREA)
        low = level(
            cast(Field, small.reshape(*less.shape, -1) / np.maximum(less, 1e-6)[..., None]),
            np.minimum(less * 4, 1),
        )
        wide = cv2.resize(low, (k, h), interpolation=cv2.INTER_LINEAR).reshape(h, k, -1)
        return art * w[..., None] + wide * (1 - w[..., None])

    return level(colour.astype(np.float32), known.astype(np.float32))


def _box(mask: Mask, pad: int) -> View:
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return (
        slice(max(0, int(ys[0]) - pad), min(mask.shape[0], int(ys[-1]) + pad + 1)),
        slice(max(0, int(xs[0]) - pad), min(mask.shape[1], int(xs[-1]) + pad + 1)),
    )


def _distance_to(mask: Mask) -> Field:
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return cast(Field, cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5))


def _grow(mask: Mask, size: int = 3) -> Mask:
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


def _grow_without_crossing_a_line(seed: Mask, open_ground: Mask, steps: int) -> Mask:
    grown = seed
    for _ in range(steps):
        grown = _grow(grown) & open_ground
    return grown


def _just_behind(solid: Mask, inside: Field) -> Mask:
    nearest = cv2.erode(
        np.where(solid, inside, np.inf).astype(np.float32), np.ones((3, 3), np.uint8)
    )
    return nearest < inside


def _close(mask: Mask) -> Mask:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def _connected_to(mask: Mask, base: Mask) -> Mask:
    _, label = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    joined = np.unique(label[mask & (cv2.dilate(base.astype(np.uint8), cross) > 0)])
    return mask & np.isin(label, joined[joined > 0])


def _nearest(mask: Mask, owner: Labels) -> tuple[Labels, Field]:
    far, label = cv2.distanceTransformWithLabels(
        (~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    names = np.full(cast(NDArray[np.int32], label).max() + 1, -1, np.int16)
    names[label[mask]] = owner[mask]
    return names[label], cast(Field, far)


def cut_out(painting: Pixels, held: Mask, hairy: Mask) -> tuple[Field, Field, Mask]:
    ink = (255 - painting.astype(np.int16)).max(-1)
    count, label, stats, _ = cv2.connectedComponentsWithStats(
        (ink <= 10).astype(np.uint8), connectivity=4
    )
    border = np.unique(np.r_[label[0], label[-1], label[:, 0], label[:, -1]])
    ground = np.isin(label, border[border > 0])
    for n in range(1, count):
        x, y, w, h, area = stats[n]
        if area < 12 or n in border:
            continue
        view = slice(y, y + h), slice(x, x + w)
        mine = label[view] == n
        if held[view][mine].mean() < 0.5 and hairy[view][mine].mean() < 0.5:
            ground[view] |= mine
    figure = ~ground
    inside = cast(Field, cv2.distanceTransform(figure.astype(np.uint8), cv2.DIST_L2, 5))
    deep = np.ceil(inside - 0.5).astype(np.int16)
    alpha, colour = figure.astype(np.float32), painting.astype(np.float32)
    dark = (255 - colour).max(-1)
    full = 255 - cv2.erode(
        painting, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * WHITE_RIM + 1,) * 2)
    ).astype(np.float32)
    share = ((255 - colour) * full).sum(-1) / np.maximum((full * full).sum(-1), 1)
    solid = np.zeros_like(figure)
    for depth in range(1, WHITE_RIM + 1):
        ring = figure & (deep == depth)
        inner = cv2.dilate(
            np.where(figure & (deep > depth), dark, 0).astype(np.float32), np.ones((3, 3), np.uint8)
        )
        soft = ring & ~_grow(solid) & (inner > dark + 8) & (full.max(-1) > 40)
        alpha[soft] = np.clip(share[soft], 0.02, 1)
        solid |= (ring & ~soft) | (soft & (alpha > 0.9))
    behind_a_line = _just_behind(figure & (alpha > 0.9), inside)
    alpha[behind_a_line] = 1
    pale = max(10, 0.25 * float(np.median(ink[hairy & figure]))) if (hairy & figure).any() else 10
    tint = np.abs(255 - colour - share[..., None] * full).max(-1)
    gap = (
        figure & ~held & (ink <= pale) & (tint < 30) & (_distance_to(ground) <= GAP_NEAR_SILHOUETTE)
    )
    gap |= _connected_to(figure & ~held & (ink <= 10), gap)
    gap = _grow_without_crossing_a_line(
        gap, figure & (share < 0.75) & (tint < 30) & ~(behind_a_line & _grow(held)), 2
    )
    alpha[gap] = np.minimum(alpha, np.clip(share, 0.02, 1))[gap]
    alpha[alpha > 0.97] = 1
    soft = figure & (alpha < 1)
    lift = alpha[soft][:, None]
    colour[soft] = np.clip((colour[soft] - 255 * (1 - lift)) / lift, 0, 255)
    return alpha, colour, figure


class Owners:
    def __init__(
        self,
        order: Sequence[str],
        cover: Mapping[str, Pixels],
        spare: Mapping[str, Pixels],
        painting: Pixels,
        figure: Mask,
    ) -> None:
        self.order, self.map = order, np.full(figure.shape, -1, np.int16)
        for i, name in enumerate(order):
            self.map[(cover[name] > COVERED_ABOVE) & figure] = i
        self.lab = cv2.cvtColor(painting, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.middle = {
            i: np.median(self.lab[self.map == i], axis=0)
            for i in range(len(order))
            if (self.map == i).sum() > 30
        }
        for i, name in enumerate(order):
            if name in spare:
                missed = figure & (self.map < 0) & (spare[name] > COVERED_ABOVE)
                self.map[_connected_to(missed, self.map == i)] = i
        for _ in range(3):
            self.give_to_best_neighbour(figure & (self.map < 0), lambda stat: True)
        self.merge_crumbs(LARGEST_CRUMB)
        self.map[figure & (self.map < 0)] = 0

    def give_to_best_neighbour(
        self, mask: Mask, chosen: Callable[[NDArray[np.int32]], bool | np.bool_], skip: int = -1
    ) -> None:
        count, label, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        for n in range(1, count):
            if not chosen(stats[n]):
                continue
            x, y, w, h = stats[n][:4]
            view = slice(max(0, y - 6), y + h + 6), slice(max(0, x - 6), x + w + 6)
            mine = label[view] == n
            tone = np.median(self.lab[view][mine], axis=0)
            best, score = -1, 0
            for i, amount in zip(
                *np.unique(self.map[view][_grow(mine, 5) & ~mine], return_counts=True), strict=True
            ):
                if i >= 0 and i != skip and i in self.middle:
                    close = amount / (12 + np.linalg.norm(tone - self.middle[i]))
                    if close > score:
                        best, score = i, close
            if best >= 0:
                self.map[view][mine] = best

    def merge_crumbs(self, limit: int) -> None:
        for i in self.middle:
            mask, thin = self.map == i, 0 if self.order[i].startswith(FINE_LINES) else 2.5
            count, _, stats, _ = cv2.connectedComponentsWithStats(
                mask.astype("uint8"), connectivity=8
            )
            if count > 2:
                top = stats[1:, 4].max()

                def small(stat: NDArray[np.int32], top: int = top, thin: float = thin) -> np.bool_:
                    return cast(np.bool_, stat[4] < min(top, max(limit, thin * max(stat[2:4]))))

                self.give_to_best_neighbour(mask, small, skip=i)


def _overlap(view: View, box: View) -> View:
    rows, cols = (
        slice(max(a.start, b.start), min(a.stop, b.stop)) for a, b in zip(view, box, strict=True)
    )
    return rows, cols


def _relative(area: View, origin: View) -> View:
    rows, cols = (
        slice(s.start - o.start, s.stop - o.start) for s, o in zip(area, origin, strict=True)
    )
    return rows, cols


class Tone:
    def __init__(
        self, seen: Mask, extent: Mask, colour: Field, outside: Field, rim: int = SEAM_ERROR - 1
    ) -> None:
        self.box = _box(extent, max(UNDERLAP, *HEM_RISES_BY.values()) + 4)
        mine, art, edge = seen[self.box], colour[self.box], outside[self.box]
        for near, line, least in ((rim, WHITE_RIM + 2, 60), (2, WHITE_RIM, 30), (0, 0, 0)):
            inner = mine & (edge > line) & (_distance_to(~mine) > near)
            if inner.sum() >= least:
                break
        self.clean, self.field = inner, spread(art, inner)
        smooth = cv2.GaussianBlur(self.field, (0, 0), 6)
        rough = np.where(inner, np.abs(self.field - smooth).max(-1), 0)[..., None]
        self.rough = np.clip(spread(rough, inner)[..., 0] * 2.5, SAME_COLOUR_WITHIN, 70)

    def _shared(self, view: View) -> tuple[View, View] | None:
        area = _overlap(view, self.box)
        rows, cols = area
        if rows.start >= rows.stop or cols.start >= cols.stop:
            return None
        return _relative(area, view), _relative(area, self.box)

    def colour_on(self, view: View, default: Field) -> Field:
        out, shared = default.copy(), self._shared(view)
        if shared:
            out[shared[0]] = self.field[shared[1]]
        return out

    def samples_in(self, view: View) -> Mask:
        out, shared = np.zeros([s.stop - s.start for s in view], bool), self._shared(view)
        if shared:
            out[shared[0]] = self.clean[shared[1]]
        return out

    def difference(self, view: View, colour: Field) -> Field:
        out, shared = np.full(colour.shape[:2], 1e3, np.float32), self._shared(view)
        if shared:
            out[shared[0]] = np.abs(colour[shared[0]] - self.field[shared[1]]).max(-1)
        return out

    def out_of_place(self, view: View, colour: Field) -> Field:
        out, shared = self.difference(view, colour), self._shared(view)
        if shared:
            out[shared[0]] /= self.rough[shared[1]]
        return out

    def belongs_to_pattern(self, view: View, colour: Field, asked: Mask) -> Mask:
        ys, xs = np.nonzero(asked)
        found = np.zeros(len(ys), bool)
        top, left = view[0].start - self.box[0].start, view[1].start - self.box[1].start
        h, w = self.clean.shape
        for dy in range(-18, 19, 3):
            for dx in range(-18, 19, 3):
                y, x = ys + top + dy, xs + left + dx
                inside = (y >= 0) & (y < h) & (x >= 0) & (x < w) & ~found
                inside[inside] = self.clean[y[inside], x[inside]]
                sample = self.field[y[inside], x[inside]]
                target = colour[ys[inside], xs[inside]]
                found[inside] = np.abs(sample - target).max(-1) < SAME_COLOUR_WITHIN * 0.8
        out = np.zeros_like(asked)
        out[ys, xs] = found
        return out


def return_taken_strips(
    owner: Labels, far: dict[int, Tone], near: dict[int, Tone], colour: Field
) -> None:
    for i, tone in far.items():
        view = _box(owner == i, 2)
        here, art, seen = owner[view], colour[view], owner[view] == i
        others = (here >= 0) & (here < i)
        if not others.any():
            continue
        who, gap = _nearest(others, here)
        difference = tone.difference(view, art)
        odd, taken = seen & (gap <= WIDEST_STRIP) & (difference > 45), np.zeros_like(seen)
        for j in np.unique(who[odd]):
            if j in near:
                taken |= odd & (who == j) & (near[j].difference(view, art) < 0.5 * difference)
        thick = (
            cv2.morphologyEx(taken.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
        )
        taken = _connected_to(taken & (_grow(thick, 5) | (gap <= 10)), others)
        line = cv2.morphologyEx(art.mean(-1), cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
        outer, inner = taken & _grow(others), taken & _grow(seen & ~taken)
        count, label = cv2.connectedComponents(taken.astype(np.uint8), connectivity=8)
        give = np.zeros_like(seen)
        for n in range(1, count):
            mine = label == n
            along = (mine & outer).sum() >= 0.3 * (mine & _grow(~mine)).sum()
            if (
                along
                and (mine & inner).any()
                and line[mine & inner].mean() > 1.5 * line[mine & outer].mean()
            ):
                give |= mine
        if give.any():
            sure = np.full(seen.shape, 3, np.int32)
            sure[seen] = np.where(_distance_to(give) > 10, 2, 0)[seen]
            sure[others | (give & (_distance_to(seen & ~give) > 6))] = 1
            cv2.watershed(np.ascontiguousarray(art.astype(np.uint8)), sure)
            give = seen & (_nearest(sure > 0, sure.astype(np.int16))[0] == 1)
            here[give] = who[give]


def give_outlines_to_front(
    owner: Labels, order: Sequence[str], tones: dict[int, Tone], colour: Field, outside: Field
) -> None:
    for back in (True, True, True, True, False):
        for i, tone in tones.items():
            seen = owner == i
            if not seen.any():
                continue
            view = _box(seen, SEAM_ERROR + 2)
            here, art = owner[view], colour[view]
            others = (here >= 0) & (here < i) if back else here > i
            if order[i].startswith("hair"):
                others &= ~np.isin(here, [j for j in tones if order[j].startswith("hair")])
            if not others.any():
                continue
            who, far = _nearest(others, here)
            off, free = tone.out_of_place(view, art), outside[view] > WHITE_RIM + 2
            if back:
                free |= _distance_to(seen[view] & free & (off < 1)) > WHITE_RIM + 3
            rim = seen[view] & (far <= SEAM_ERROR) & (off > (1.4 if back else 1)) & free
            wrong, like = rim & ~tone.belongs_to_pattern(view, art, rim), np.zeros_like(rim)
            for j in np.unique(who[wrong]):
                if j not in tones:
                    continue
                if back:
                    like |= (who == j) & (tones[j].out_of_place(view, art) < 1)
                else:
                    light, own, front = (
                        picture.mean(-1)
                        for picture in (
                            art,
                            tone.colour_on(view, art),
                            tones[j].colour_on(view, art),
                        )
                    )
                    line = (light < own - 12) & (light < front + 12)
                    like |= (who == j) & (
                        line | (tones[j].difference(view, art) < tone.difference(view, art))
                    )
            wrong = _connected_to(wrong & like, others)
            if not back:
                wide = others & ~np.isin(
                    here, [j for j in tones if order[j].startswith(FINE_LINES)]
                )
                wrong |= _grow(wrong | wide) & rim
                wrong |= _close(wide | wrong) & ~_close(wide) & seen[view]
            if wrong.sum() < 0.8 * seen.sum():
                here[wrong] = who[wrong]


def smooth_seams(owner: Labels, order: Sequence[str], alpha: Field) -> None:
    masks = {i: (owner == i).astype(np.uint8) for i in range(len(order))}
    hair = [i for i, name in enumerate(order) if name.startswith("hair")]
    wide = [
        i
        for i, name in enumerate(order)
        if not name.startswith(FINE_LINES)
        and cv2.morphologyEx(masks[i], cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).sum()
        > 0.5 * masks[i].sum()
    ]
    for group in (hair, wide):
        best, who, mine = np.zeros(owner.shape, np.float32), owner.copy(), np.isin(owner, group)
        for i in group:
            vote = cv2.GaussianBlur(masks[i].astype(np.float32), (0, 0), 2)
            who[vote > best] = i
            best = np.maximum(best, vote)
        owner[mine] = who[mine]
    top = np.argwhere(np.isin(owner, hair))
    crown = top[top[:, 0] == top[0, 0], 1].mean() if len(top) else 0
    for i in hair[:-1]:
        front, back = owner == hair[-1], owner == i
        opaque = (back & (alpha > 0.5)).astype(np.uint8)
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        thick = cv2.morphologyEx(opaque, cv2.MORPH_OPEN, disc) > 0
        for half in (np.arange(owner.shape[1]) < crown, np.arange(owner.shape[1]) >= crown):
            thin = back & ~thick & half
            count, label = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
            beside, rooted = (
                np.bincount(label[thin & _grow(other & half)], minlength=count) > 0
                for other in (front, thick)
            )
            owner[thin & (beside & ~rooted)[label]] = hair[-1]


def _keep_chin_and_neck_lines(
    owner: Labels, order: Sequence[str], drawn: Mapping[int, Mask]
) -> None:
    place = {name: i for i, name in enumerate(order)}
    face, neck, hair = (place.get(name) for name in ("face", "neck", "hair_back"))
    if face is not None:
        stray = (owner == face) & (_distance_to(drawn[face]) > JAW_LINE_WIDTH)
        for j in range(face - 1, -1, -1):
            mine = stray & drawn[j]
            owner[mine], stray = j, stray & ~mine
    if neck is not None and hair is not None:
        owner[(owner == neck) & ~drawn[neck] & drawn[hair]] = hair


def _split_blended_edge(art: Field, seen: Mask, behind: Mask, base: Field) -> None:
    deep = _distance_to(behind)
    rim = seen & (deep <= 2.3)
    if not rim.any():
        return
    view = _box(rim, 4)
    part, mine, base, rim, deep = art[view], seen[view], base[view], rim[view], deep[view]
    lean = np.abs(part[..., :3] - base).max(-1) * mine
    best, core = lean.copy(), part[..., :3].copy()
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            other = np.roll(lean, (dy, dx), (0, 1))
            better = rim & (other > best) & (np.roll(deep, (dy, dx), (0, 1)) > deep)
            best[better], core[better] = (
                other[better],
                np.roll(part[..., :3], (dy, dx), (0, 1))[better],
            )
    full = core - base
    amount = ((part[..., :3] - base) * full).sum(-1) / np.maximum((full * full).sum(-1), 1)
    odd = np.abs(part[..., :3] - base - np.clip(amount, 0.06, 1)[..., None] * full).max(-1)
    soft = rim & (best > 40) & (amount < 0.95) & (odd < 0.25 * best) & (part[..., 3] > 250)
    lift = np.clip(amount[soft], 0.06, 1)[:, None]
    part[soft] = np.c_[
        np.clip((part[soft][:, :3] - base[soft] * (1 - lift)) / lift, 0, 255), 255 * lift
    ]


def _darken_only(art: Field, below: Field, bare: Mask) -> None:
    part, mine = art[..., :3], bare & (art[..., 3] > 250)
    lift = (
        np.maximum(1 - part / np.maximum(below, 1), (part - below) / np.maximum(255 - below, 1))
        .max(-1)
        .clip(0.02, 1)[..., None]
    )
    art[mine] = np.dstack([((part - below * (1 - lift)) / lift).clip(0, 255), 255 * lift])[mine]


def _broadly_joined(hidden: Mask, seen: Mask, close: Mask) -> Mask:
    count, label, stats, _ = cv2.connectedComponentsWithStats(
        hidden.astype(np.uint8), connectivity=8
    )
    joined = cast(NDArray[np.int32], label[hidden & _grow(seen)])
    joint = np.bincount(joined, minlength=count)
    firm = joint >= 0.5 * stats[:, 4] ** 0.5
    firm[0] = False
    return _connected_to(hidden & (firm[label] | (close & (joint > 0)[label])), seen)


def _without_spurs(hidden: Mask, seen: Mask) -> Mask:
    neck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (THINNEST_ATTACHMENT, THINNEST_ATTACHMENT))
    _, label = cv2.connectedComponents(
        cv2.morphologyEx((seen | hidden).astype(np.uint8), cv2.MORPH_ERODE, neck), connectivity=8
    )
    joined = np.unique(label[seen])
    broad = np.isin(label, joined[joined > 0]).astype(np.uint8)
    return hidden & ((cv2.dilate(broad, neck) > 0) | _grow(seen))


def hidden_colour(tone: Tone, layer: Layer, view: View, colour: Field) -> tuple[Field, Field]:
    art, solid = colour.copy(), np.zeros(colour.shape[:2], np.float32)
    here = _overlap(view, layer[0])
    inside, source = _relative(here, view), _relative(here, layer[0])
    art[inside], solid[inside] = layer[1][source], layer[2][source]
    known = tone.samples_in(view) & (solid > 250)
    if known.sum() <= 30:
        return tone.colour_on(view, colour), solid
    usual, near = (
        np.median((colour - art)[known], axis=0),
        np.exp(-_distance_to(known) / 12)[..., None],
    )
    return art + usual + (spread(colour - art, known) - usual) * near, solid


def _extend_under_neighbours(
    i: int,
    order: Sequence[str],
    above: list[int],
    here: Labels,
    seen: Mask,
    front: Mask,
    hint: Mask,
    rim: Field,
    alpha: Field,
) -> tuple[Mask, Field]:
    drawn_under = (
        cv2.morphologyEx((hint & front).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        > 0
    )
    shape = _distance_to(_grow(drawn_under, 11) & hint)
    head = order[i].startswith(HEAD_PARTS)
    ends, gap = _nearest(seen, (shape <= 5).astype(np.int16)) if seen.any() else (seen, shape)
    firm = front & ~np.isin(here, [j for j in above if head or order[j].startswith(HEAD_PARTS)])
    deep = np.where(firm, min(UNDERLAP, 0.25 * max(int(seen.sum()), int(hint.sum())) ** 0.5), 3)
    width = cv2.boxFilter(
        (seen & _grow(firm)).astype(np.float32), -1, (2 * UNDERLAP + 1,) * 2, normalize=False
    )
    under = (gap <= np.minimum(deep, np.maximum(3, 0.6 * width))) & (gap <= shape) & (ends < 1)
    if head:
        under &= gap <= _distance_to(~(seen | front))
    if order[i].startswith("lash"):
        under &= hint
    for j in above:
        tall = HEM_RISES_BY.get((order[i], order[j]), 0)
        if tall:
            edge = seen & np.roll(here == j, 1, 0)
            meet = np.where(edge.any(0), edge.argmax(0), len(edge)).astype(np.float32)[None]
            level, rows = (
                cv2.erode(meet, np.ones((1, 2 * UNDERLAP + 1), np.uint8)),
                np.arange(len(edge))[:, None],
            )
            strip = edge.any(0) & (rows >= level - tall)
            wide = [
                np.roll(strip & (rows < meet - abs(k)), k, 1)
                for k in range(-SEAM_ERROR, SEAM_ERROR + 1)
            ]
            under[here == j] = np.any(wide, axis=0)[here == j]
    hidden = front & (hint | under)
    beside = _distance_to(seen & (rim <= WHITE_RIM)) if head else gap
    hidden &= (rim > np.clip((beside - UNDERLAP) * 0.5, 0, HIDDEN_INSET)) & (alpha > 0.98)
    joined = _broadly_joined(hidden, seen, gap <= deep)
    return (joined if head else _without_spurs(joined, seen)), gap


def restore(
    painting: Pixels,
    order: Sequence[str],
    layers: Mapping[str, Layer],
    spare: Mapping[str, Layer] | None = None,
    discs: Discs | None = None,
    worn: Collection[str] = (),
    bare: Mask | None = None,
) -> tuple[dict[str, Part], Labels]:
    spare, discs, size = spare or {}, discs or {}, painting.shape[1::-1]
    order = [name for name in order if name in layers]
    cover, extra = (
        {name: on_whole_canvas(layer, size) for name, layer in some.items()}
        for some in (layers, spare)
    )
    held, hairy = np.zeros(painting.shape[:2], bool), np.zeros(painting.shape[:2], bool)
    for source in (cover, extra):
        for name, opacity in source.items():
            target = hairy if name.startswith("hair") else held
            target |= opacity > COVERED_ABOVE
    alpha, colour, figure = cut_out(painting, held, hairy)
    outside = cast(Field, cv2.distanceTransform(figure.astype(np.uint8), cv2.DIST_L2, 5))
    owners = Owners(order, cover, extra, painting, figure)
    owner = owners.map
    ys, xs = np.ogrid[: owner.shape[0], : owner.shape[1]]
    drawn = {}
    for i, name in enumerate(order):
        drawn[i] = cover[name] > COVERED_ABOVE
        for x, y, r in discs.get(name, ()):
            far = (xs - x) ** 2 + (ys - y) ** 2
            if drawn[i][far <= (r / 2) ** 2].mean() < 0.5:
                drawn[i] |= far <= r * r

    def tones(rim: int = SEAM_ERROR - 1) -> dict[int, Tone]:
        return {
            i: Tone(owner == i, (owner == i) | drawn[i], colour, outside, rim)
            for i in range(len(order))
            if (owner == i).any()
        }

    return_taken_strips(owner, tones(WIDEST_STRIP), tones(), colour)
    give_outlines_to_front(owner, order, tones(), colour, outside)
    owners.merge_crumbs(12)
    smooth_seams(owner, order, alpha)
    _keep_chin_and_neck_lines(owner, order, drawn)
    for i in range(len(order)):
        if (owner == i).sum() < LARGEST_CRUMB:
            owners.give_to_best_neighbour(owner == i, lambda stat: True, skip=i)
    if bare is not None:
        new = np.isin(owner, [order.index(name) for name in worn if name in order])
        if new.any():
            owner[bare & figure & ~new] = _nearest(new, owner)[0][bare & figure & ~new]
    fields = tones(WHITE_RIM)
    parts: dict[str, Part] = {}
    for i, tone in fields.items():
        view = _box((owner == i) | drawn[i], max(UNDERLAP, *HEM_RISES_BY.values()) + 6)
        here, rim = owner[view], outside[view]
        above = [
            j for j, other in enumerate(order) if j > i and (order[i], other) not in NEVER_UNDERLAP
        ]
        seen, front, hint = here == i, np.isin(here, above), drawn[i][view]
        told, solid = hidden_colour(tone, layers[order[i]], view, colour[view])
        hidden, gap = _extend_under_neighbours(
            i, order, above, here, seen, front, hint, rim, alpha[view]
        )
        art = np.zeros((*seen.shape, 4), np.float32)
        mine = np.clip((gap - 2) / 14, 0, 1) * (solid > COVERED_ABOVE)
        art[..., :3] = np.where(
            seen[..., None],
            colour[view],
            tone.colour_on(view, colour[view]) * (1 - mine[..., None]) + told * mine[..., None],
        )
        outline = (gap > 3) & (solid > COVERED_ABOVE) & (_distance_to(~(seen | hidden)) <= 2)
        art[..., 3] = np.where(seen, alpha[view] * 255, hidden * np.where(outline, solid, 255.0))
        if order[i].startswith(("lash", "brow")) and "face" in order[:i]:
            below, eye = (
                composite(parts, order[since:i], owner.shape)
                for since in (0, order.index("face") + 1)
            )
            _darken_only(art, below[0][view], eye[1][view] == 0)
        for j in np.unique(here[(here >= 0) & (here < i) & (gap <= 3)]):
            if (order[j], order[i]) not in NEVER_UNDERLAP:
                _split_blended_edge(art, seen, here == j, fields[j].colour_on(view, colour[view]))
        pixels = np.clip(np.round(art), 0, 255).astype(np.uint8)
        pixels[pixels[..., 3] == 0] = 0
        parts[order[i]] = view[1].start, view[0].start, pixels
    settle_translucent_edges(parts, order, owner, painting, _distance_to(~figure) > WHITE_RIM + 1)
    return parts, owner


def settle_translucent_edges(
    parts: dict[str, Part], order: Sequence[str], owner: Labels, painting: Pixels, inner: Mask
) -> None:
    want = painting.astype(np.float32)
    wrong = inner & (np.abs(composite(parts, order, owner.shape)[0] - want).max(-1) > 10)

    def pick(i: int) -> tuple[Pixels, Mask, tuple[NDArray[np.intp], NDArray[np.intp]]]:
        left, top, art = parts[order[i]]
        inside = (ys >= top) & (ys < top + art.shape[0]) & (xs >= left) & (xs < left + art.shape[1])
        return art, inside, ((ys - top) * inside, (xs - left) * inside)

    for i in [i for i, name in enumerate(order) if name in parts]:
        mine = wrong & (owner == i)
        ys, xs = np.nonzero(mine)
        art, _, at = pick(i)
        colour, left, changes = art[at].astype(np.float32), np.ones(len(ys), bool), []
        lift = colour[:, 3:] / 255
        need = (want[ys, xs] - colour[:, :3] * lift) / np.maximum(1 - lift, 0.01)
        fits = (lift[:, 0] < 0.8) & (np.abs(need - 127.5) < 137.5).all(-1)
        for j in reversed([j for j in range(i) if order[j] in parts]):
            under, inside, spot = pick(j)
            shown = left & inside & (under[spot][:, 3] > 0)
            left &= ~shown
            shift = need - under[spot][:, :3]
            good = (
                shown
                & fits
                & (under[spot][:, 3] == 255)
                & (shift > -SAME_COLOUR_WITHIN).all(-1)
                & (shift < 2 * SAME_COLOUR_WITHIN).all(-1)
            )
            changes.append((under, spot, good))
            fits &= ~shown | good
        _, label = cv2.connectedComponents(_grow(mine, 5).astype(np.uint8), connectivity=8)
        piece = cast(NDArray[np.int32], label[ys, xs])
        bad = left | ~fits
        bad = (np.bincount(piece, bad) > 0.3 * np.bincount(piece))[piece] | bad if len(ys) else bad
        for under, spot, good in changes:
            good &= ~bad
            under[spot[0][good], spot[1][good], :3] = np.clip(np.round(need[good]), 0, 255)
        art[at[0][bad], at[1][bad]] = np.c_[
            painting[ys, xs][bad], np.full(int(bad.sum()), 255, np.uint8)
        ]


def align_sleeve(part: Part, own: Mask, joints: NDArray[np.float64]) -> Part:
    left, top, art = part
    (upper, before), (lower, after) = (
        (step / np.hypot(*step), np.hypot(*step)) for step in np.diff(joints, axis=0)
    )
    sheet = np.zeros((*own.shape, 4), np.float32)
    sheet[top : top + art.shape[0], left : left + art.shape[1]] = art
    arm, sleeve = [
        limb_centre(solid, joints[1], upper + lower)
        for solid in (own, sheet[..., 3] > COVERED_ABOVE)
    ]
    if arm is None or sleeve is None:
        return part
    shift = arm[0] - sleeve[0]
    ys, xs = np.mgrid[: own.shape[0], : own.shape[1]].astype(np.float32)
    dx, dy = xs - joints[1][0], ys - joints[1][1]
    far = np.maximum(
        (dx * lower[0] + dy * lower[1]) / after, -(dx * upper[0] + dy * upper[1]) / before
    )
    near = (0.5 + 0.5 * np.cos(np.pi * np.clip(far / 0.7, 0, 1))).astype(np.float32)
    sheet[..., :3] *= sheet[..., 3:] / 255
    moved = cv2.remap(
        sheet, xs - np.float32(shift[0]) * near, ys - np.float32(shift[1]) * near, cv2.INTER_LINEAR
    )
    rows, cols = _box(moved[..., 3] > 0.5, 0)
    shifted = cast(Field, moved[rows, cols])
    shifted[..., :3] /= np.maximum(shifted[..., 3:] / 255, 1e-3)
    return cols.start, rows.start, np.clip(np.round(shifted), 0, 255).astype(np.uint8)


def write_corrected_run(
    source: Path,
    out: Path,
    plan: Sequence[Sequence[str]],
    full: Path,
    head: Path | None = None,
    box: Sequence[float] | None = None,
    discs: Discs | None = None,
    square: bool = False,
    base: Path | None = None,
    worn: Collection[str] = (),
    arms: Mapping[str, Sequence[Sequence[float]]] | None = None,
) -> None:
    painting = cast(Pixels, read(source))[..., :3]
    size = painting.shape[1], painting.shape[0]
    runs = {"full": read_run(full, size)}
    if head:
        runs["head"] = read_run(head, size, box)
    tags, layers, spare = {}, {}, {}
    for part, run, tag in plan:
        mine, other = (
            (runs[run], runs["head" if run == "full" else "full"]) if head else (runs["full"], {})
        )
        if tag in mine:
            tags[part], layers[part] = tag, mine[tag]
            if tag in other:
                spare[part] = other[tag]
    bare = None
    if base:
        mine = read_run(base, size)
        own = {
            part: on_whole_canvas(mine[tag], size) > COVERED_ABOVE
            for part, _, tag in plan
            if tag in mine
        }
        bare = np.any([own[part] for part in own if part in worn], axis=0) & ~np.any(
            [own[part] for part in own if part not in worn], axis=0
        )
    circles = {
        part: [[v * size[0] for v in disc] for disc in some] for part, some in (discs or {}).items()
    }
    parts, _ = restore(painting, list(tags), layers, spare, circles, worn, bare)
    sleeves = {}
    if base:
        sleeves = {
            part: joints
            for part, joints in (arms or {}).items()
            if part in worn and part in parts and part in own
        }
    for part, joints in sleeves.items():
        parts[part] = align_sleeve(parts[part], own[part], np.array(joints) * size[0])
    save_run(out, parts, tags, size, source.read_bytes(), square)
    if sleeves:
        reference = np.round(composite(parts, tags, painting.shape[:2])[0]).astype(np.uint8)
        cv2.imencode(".png", reference)[1].tofile(str(out / "painting.png"))


def composite(parts: Mapping[str, Part], order: Iterable[str], shape: Size) -> tuple[Field, Field]:
    out, seen = np.full((*shape, 3), 255, np.float32), np.zeros(shape, np.float32)
    for name in order:
        if name in parts:
            left, top, art = parts[name]
            view = slice(top, top + art.shape[0]), slice(left, left + art.shape[1])
            a = art[..., 3].astype(np.float32) / 255
            out[view] = art[..., :3] * a[..., None] + out[view] * (1 - a[..., None])
            seen[view] = a + seen[view] * (1 - a)
    return out, seen
