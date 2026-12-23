import io
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter
from pydantic import BaseModel, ConfigDict

from ..validation import Document

Workflow = dict[str, Any]
Mask = NDArray[np.bool_]
Box = Sequence[int]

HERE = Path(__file__).parent
POSE = HERE / "pose.json"
POSE_PICTURE = HERE / "pose.png"

DRAFT_SIZE = (832, 1216)
PAINTING_SIZE = (1664, 2432)
APOSE = (
    "full body, head to toe, front view, facing viewer, standing, legs apart, "
    "arms spread away from body, hands apart away from skirt, open hands, looking at viewer, "
    "gentle smile, feet visible, simple background, white background, "
    "head upright, straight-on, symmetrical, hair over ears, whole shoes visible, "
    "even soft lighting, anime illustration, detailed, soft shading"
)
NOT_APOSE = (
    ", legs together, crossed legs, hands on skirt, holding, cropped, out of frame, from side, "
    "sitting, multiple views, cast shadow, sidelighting, shadow on face, head tilt, cropped feet"
)
NEGATIVE = (
    "closed eyes, half-closed eyes, black background, worst quality, low quality, bad anatomy, "
    "bad hands, extra digits, fewer digits, extra legs, extra arms, extra person, text, "
    "watermark, signature, chibi, monochrome, sketch"
)
AGE_LOCK_ON_EVERY_PICTURE = "loli, child, teenage, young, flat chest, petite"
MINOR = re.compile(
    r"\b(loli\w*|shota\w*|child\w*|kids?|teen\w*|underage|minors?|toddler\w*|infant\w*"
    r"|school ?girl\w*|school ?uniform|young(er)? girl|little girl|aged down)\b"
    r"|蘿莉|幼|未成年|小女孩|國中|高中|小學",
    re.I,
)
EYES_SHUT = re.compile(
    r"closed eyes|half-closed eyes|eyes closed|squint|wink|sleeping|\^\^|>_<", re.I
)
CONTROL = "controlnet-openpose-sdxl-1.0.safetensors"
ENLARGER = "4x-AnimeSharp.pth"
DEPTHS = "depth_anything_3_mono_large.safetensors"
NORMALS = "lotus-normal-d-v1-1.safetensors"
NORMALS_VAE = "sd21-vae-lotus.safetensors"
DECODE_IN_TILES = {"tile_size": 768, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}


PORTRAIT = (
    "portrait, front view, straight-on, facing viewer, looking at viewer, gentle smile, "
    "closed mouth, symmetrical face, (hair over ears, covered ears, sidelocks:1.2), "
    "visible eyebrows, anime illustration, detailed, soft shading, even soft lighting, "
    "simple background, white background"
)
NOT_A_PORTRAIT = (
    ", (ears, earrings, hair behind ear:1.3), "
    "(cast shadow, sidelighting, shadow on neck, shadow on face:1.2), heterochromia, head tilt, "
    "hair over eyes, stray hair on face, open mouth, teeth, mole"
)


SIDE_VIEW = (
    "portrait, three-quarter view, straight dark hair, "
    "(long hair strands from crown to tips, thick separate locks, layered bob cut, "
    "sidelocks in front of side hair, hair covering ear, blue inner hair:1.2), gentle smile, "
    "closed mouth, anime illustration, detailed, soft shading, simple background, white background"
)
NOT_BESIDE_THE_HEAD = (
    ", (ear, skin, bare neck, gap in hair, earrings, hair behind ear:1.3), "
    "(shiny hair, hair highlights, halo, sidelighting, cast shadow:1.2), hair ornament, braid, "
    "curly hair, messy hair, flat color"
)


class Drawing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint: str
    loras: tuple[tuple[str, float], ...] = ()
    who: str
    trigger: str = ""
    body: str
    mole: Literal["", "left", "right"] = ""
    faces: dict[str, str] = {}


class Canvas(Protocol):
    def upload(self, picture: bytes, name: str) -> None: ...
    def render(self, workflow: Workflow) -> bytes: ...
    def free(self) -> None: ...


class Painter:
    def __init__(self, canvas: Canvas, drawing: Drawing) -> None:
        self._canvas = canvas
        self._drawing = drawing

    def rest(self) -> None:
        self._canvas.free()

    def person(self, costume: str, seed: int) -> bytes:
        positive, negative = prompts(self._drawing, APOSE, dressed(costume))
        self._canvas.upload(POSE_PICTURE.read_bytes(), "partnerai_pose.png")
        flow = workflow(self._drawing, positive, negative + NOT_APOSE, seed, DRAFT_SIZE)
        _pose(flow, 0.8, 0.7)
        _second_round(flow, seed)
        return self._canvas.render(flow)

    def finish(self, draft: Image.Image, costume: str, seed: int) -> Image.Image:
        self._canvas.upload(png(draft), "partnerai_base.png")
        positive, negative = prompts(self._drawing, APOSE, dressed(costume))
        flow = workflow(self._drawing, positive, negative + NOT_APOSE, seed, DRAFT_SIZE)
        flow["base"] = _node("LoadImage", image="partnerai_base.png")
        flow["save"]["inputs"]["images"] = ["base", 0]
        _enlarge(flow, PAINTING_SIZE)
        del flow["latent"], flow["image"]
        flow["encode"] = _node(
            "VAEEncodeTiled", pixels=_shown(flow), vae=["ckpt", 2], **DECODE_IN_TILES
        )
        flow["paint"]["inputs"].update(latent_image=["encode", 0], denoise=0.35)
        flow["final"] = _node(
            "VAEDecodeTiled", samples=["paint", 0], vae=["ckpt", 2], **DECODE_IN_TILES
        )
        flow["save"]["inputs"]["images"] = ["final", 0]
        return _image(self._canvas.render(flow))

    def portrait(
        self, head: Image.Image, mask: Image.Image, costume: str, seed: int
    ) -> Image.Image:
        self._canvas.upload(png(head), "partnerai_base.png")
        self._canvas.upload(png(mask), "partnerai_mask.png")
        positive, negative = prompts(self._drawing, PORTRAIT, costume)
        flow = workflow(self._drawing, positive, negative + NOT_A_PORTRAIT, seed, mask.size)
        _inpaint(flow, denoise=0.55, steps=28)
        flow["sharp"] = _node("UpscaleModelLoader", model_name=ENLARGER)
        flow["x4"] = _node("ImageUpscaleWithModel", upscale_model=["sharp", 0], image=["base", 0])
        flow["fit"] = _node(
            "ImageScale", image=["x4", 0], upscale_method="lanczos", width=mask.width,
            height=mask.height, crop="disabled",
        )  # fmt: skip
        flow["encode"]["inputs"]["pixels"] = ["fit", 0]
        return _image(self._canvas.render(flow))

    def face(
        self, painting: Path, mask: Image.Image, box: Box, costume: str, words: str, seed: int
    ) -> bytes:
        base = picture(painting)
        left, top, right, bottom = box
        crop = base.crop((left, top, right, bottom))
        mask = mask.resize(crop.size, Image.Resampling.LANCZOS).filter(ImageFilter.MaxFilter(5))
        scene = f"portrait, close-up, face focus, front view, facing viewer, {words}"
        positive, negative = prompts(self._drawing, scene, costume)
        texts = positive, negative + NOT_ON_A_FACE
        face = keep_marks(self._portrait(crop, mask, texts, seed, denoise=0.6, steps=20), crop)
        soft = 1.5 * crop.width / HEAD_SQUARE_IN_PAINTING
        base.paste(face, (left, top), mask.filter(ImageFilter.GaussianBlur(soft)))
        return png(base)

    def side_hair(
        self, turned: Image.Image, mask: Image.Image, costume: str, seed: int
    ) -> Image.Image:
        positive, negative = prompts(self._drawing, SIDE_VIEW, costume)
        texts = positive, negative + NOT_BESIDE_THE_HEAD
        return self._portrait(turned, mask, texts, seed, denoise=0.58, steps=22)

    def accessories(
        self, painting: Path, mask: Mask, box: Box, costume: str, words: str, avoid: str, seed: int
    ) -> bytes:
        base = picture(painting)
        left, top, right, bottom = box
        crop = base.crop((left, top, right, bottom))
        inside = mask[top:bottom, left:right]
        area = Image.fromarray(inside.astype(np.uint8) * 255)
        scene = f"portrait, front view, looking at viewer, ({words}:1.2)"
        positive, negative = prompts(
            self._drawing, scene, f"{costume}, simple background, white background"
        )
        if avoid:
            negative += f", {avoid}"
        made = self._portrait(crop, area, (positive, negative), seed, denoise=1.0, steps=26)
        base.paste(blend_inside_mask(made, inside, crop), (left, top))
        return png(base)

    def depth(self, head: Image.Image) -> bytes:
        flow = {
            "model": _node(
                "LoadDA3Model", model_name=DEPTHS, weight_dtype="default"
            ),
            "look": _node(
                "DA3Inference", da3_model=["model", 0], image=["base", 0], resolution=1022,
                resize_method="upper_bound_resize", mode="mono",
            ),
            "image": _node(
                "DA3Render", da3_geometry=["look", 0], output="depth",
                **{"output.normalization": "min_max", "output.apply_sky_clip": False},
            ),
        }  # fmt: skip
        return self._measured(head, flow)

    def normals(self, head: Image.Image) -> bytes:
        flow = {
            "model": _node("UNETLoader", unet_name=NORMALS, weight_dtype="default"),
            "vae": _node("VAELoader", vae_name=NORMALS_VAE),
            "fit": _node(
                "ImageScale", image=["base", 0], upscale_method="lanczos", width=1024, height=1024,
                crop="disabled",
            ),
            "encode": _node("VAEEncode", pixels=["fit", 0], vae=["vae", 0]),
            "words": _node("LotusConditioning"),
            "guide": _node("BasicGuider", model=["model", 0], conditioning=["words", 0]),
            "steps": _node(
                "BasicScheduler", model=["model", 0], scheduler="normal", steps=1, denoise=1.0
            ),
            "first": _node("SetFirstSigma", sigmas=["steps", 0], sigma=999.0),
            "noise": _node("DisableNoise"),
            "euler": _node("KSamplerSelect", sampler_name="euler"),
            "look": _node(
                "SamplerCustomAdvanced", noise=["noise", 0], guider=["guide", 0],
                sampler=["euler", 0], sigmas=["first", 0], latent_image=["encode", 0],
            ),
            "image": _node("VAEDecode", samples=["look", 0], vae=["vae", 0]),
        }  # fmt: skip
        return self._measured(head, flow)

    def _measured(self, head: Image.Image, flow: Workflow) -> bytes:
        self._canvas.upload(png(head), "partnerai_base.png")
        flow["base"] = _node("LoadImage", image="partnerai_base.png")
        flow["save"] = _node("PreviewImage", images=["image", 0])
        return self._canvas.render(flow)

    def _portrait(
        self,
        crop: Image.Image,
        mask: Image.Image,
        texts: tuple[str, str],
        seed: int,
        *,
        denoise: float,
        steps: int,
    ) -> Image.Image:
        close = (max(1024, crop.width),) * 2
        self._canvas.upload(png(crop.resize(close, Image.Resampling.LANCZOS)), "partnerai_base.png")
        self._canvas.upload(png(mask.resize(close, Image.Resampling.LANCZOS)), "partnerai_mask.png")
        flow = workflow(self._drawing, *texts, seed, close)
        _inpaint(flow, denoise=denoise, steps=steps)
        made = _image(self._canvas.render(flow))
        return made.resize(crop.size, Image.Resampling.LANCZOS)

    def hand(
        self,
        base: Image.Image,
        mask: Image.Image,
        words: str,
        avoid: str,
        seed: int,
        *,
        strength: float,
    ) -> Image.Image:
        _adult(words)
        texts = HAND.format(words), f"{NOT_A_HAND}, {avoid}"
        return self._portrait(base, mask, texts, seed, denoise=strength, steps=24)

    def foot(self, sketch: Image.Image, mask: Image.Image, words: str, seed: int) -> Image.Image:
        _adult(words)
        texts = FOOT.format(words), NOT_A_FOOT
        return self._portrait(sketch, mask, texts, seed, denoise=0.75, steps=26)

    def garment(
        self,
        painting: Path,
        sketch: Path,
        mask: Mask,
        part: str,
        costume: str,
        avoid: str,
        seed: int,
    ) -> bytes:
        stands = json.loads((painting.parent / POSE.name).read_text(encoding="utf-8"))
        base = picture(painting)
        width, height = (max(1, round(n * 0.625 / 8)) * 8 for n in base.size)
        small = (width, height)
        area = Image.fromarray(mask.astype(np.uint8) * 255)
        start = picture(sketch).resize(small, Image.Resampling.LANCZOS)
        self._canvas.upload(png(start), "partnerai_base.png")
        self._canvas.upload(
            png(area.resize(small, Image.Resampling.BILINEAR)), "partnerai_mask.png"
        )
        self._canvas.upload(png(pose_picture(stands)), "partnerai_pose.png")
        positive, negative = prompts(self._drawing, APOSE, dressed(costume))
        negative += NOT_APOSE + (f", {avoid}" if avoid else "")
        flow = workflow(self._drawing, positive, negative, seed, small)
        _pose(flow, *((0.7, 0.6) if part == "coat" else (0.8, 0.7)))
        _inpaint(flow, denoise=1.0 if sketch == painting else 0.9, steps=28)
        _enlarge(flow, base.size)
        return png(blend_inside_mask(_image(self._canvas.render(flow)), mask, base))


HAND = (
    "masterpiece, best quality, amazing quality, close-up, hand focus, 1 hand, {}, "
    "wrist, bare hand, five fingers, anime illustration, detailed, soft shading, "
    "simple background, white background"
)
NOT_ON_A_FACE = ", stray hair, hair strand, hair over face, hair on cheek"
NOT_A_HAND = (
    "worst quality, low quality, bad hands, bad anatomy, extra digits, fewer digits, "
    "missing finger, extra hands, multiple hands, face, head, person, text, watermark, sleeve, "
    "gloves, nail polish, jewelry, middle finger, monochrome, sketch"
)
FOOT = (
    "masterpiece, best quality, amazing quality, close-up, one foot, single lower leg, front view, "
    "straight-on, standing, foot pointing at viewer, (no shoes:1.3), ({}:1.2), five toes, "
    "slender ankle, instep, 1girl, solo, adult woman, anime illustration, detailed, soft shading, "
    "simple background, white background"
)
NOT_A_FOOT = (
    "worst quality, low quality, bad anatomy, bad feet, extra toes, fewer toes, two feet, "
    "extra legs, shoes, boots, sandals, high heels, nail polish, text, watermark, hands, fingers, "
    "face, from side, from behind, sole, monochrome, sketch, shadow, floor pattern"
)


def dressed(costume: str) -> str:
    return f"{costume}, fully clothed, empty hands"


def prompts(drawing: Drawing, scene: str, clothes: str) -> tuple[str, str]:
    _adult(f"{scene} {clothes} {drawing.who} {drawing.body}")
    body, negative = drawing.body, NEGATIVE
    if EYES_SHUT.search(scene):
        body = body.replace("open eyes, ", "")
        negative = negative.replace("closed eyes, half-closed eyes, ", "")
    parts = (
        "masterpiece, best quality, amazing quality",
        drawing.who, drawing.trigger, scene, body, clothes,
    )  # fmt: skip
    return ", ".join(filter(None, parts)), f"{negative}, {AGE_LOCK_ON_EVERY_PICTURE}"


def _adult(words: str) -> None:
    if MINOR.search(words):
        raise ValueError("描述裡有未成年相關的字，不產生")


def blend_inside_mask(new: Image.Image, mask: Mask, base: Image.Image) -> Image.Image:
    edge = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    weight = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 3)
    weight[~mask] = 0
    return Image.composite(new, base, Image.fromarray(np.rint(weight * 255).astype(np.uint8)))


HEAD_SQUARE_IN_PAINTING = 471


def keep_marks(face: Image.Image, base: Image.Image) -> Image.Image:
    fine = max(1.0, base.width / HEAD_SQUARE_IN_PAINTING)
    old, new = (np.asarray(image.convert("RGB")) for image in (base, face))
    extra = cv2.dilate(_find_moles(new, fine).astype(np.uint8), _disc(5 * fine))
    new = cv2.inpaint(new, extra, 3, cv2.INPAINT_TELEA)
    area = _find_moles(old, fine)
    if area.any():
        skin = cv2.inpaint(
            old, cv2.dilate(area.astype(np.uint8), _disc(5 * fine)), 3, cv2.INPAINT_TELEA
        )
        near = cv2.dilate(area.astype(np.uint8), _disc(7 * fine)) > 0
        shade = np.where(near[..., None], old / np.maximum(skin.astype(np.float32), 1), 1)
        new = np.clip(new * np.minimum(shade, 1), 0, 255).astype(np.uint8)
    return Image.fromarray(new)


def _find_moles(face: NDArray[np.uint8], fine: float) -> Mask:
    grey = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    dark = (cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, _disc(11 * fine)) > 45).astype(np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(dark)
    found = np.zeros(grey.shape, np.bool_)
    for i in range(1, count):
        *_, w, h, area = stats[i]
        if max(w, h) > 7 * fine or area < 3 * fine**2 or max(w, h) >= 2 * min(w, h):
            continue
        dot = (label == i).astype(np.uint8)
        around = (cv2.dilate(dot, _disc(13 * fine)) - cv2.dilate(dot, _disc(7 * fine))) > 0
        if grey[around].min() > 150:
            found |= dot > 0
    return found


def _disc(size: float) -> NDArray[np.uint8]:
    odd = round(size) | 1
    return cast(NDArray[np.uint8], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd, odd)))


def picture(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _image(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def png(image: Image.Image) -> bytes:
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def workflow(
    drawing: Drawing, positive: str, negative: str, seed: int, size: tuple[int, int]
) -> Workflow:
    flow = {"ckpt": _node("CheckpointLoaderSimple", ckpt_name=drawing.checkpoint)}
    model, clip = ["ckpt", 0], ["ckpt", 1]
    for i, (name, strength) in enumerate(drawing.loras):
        flow[f"lora{i}"] = _node(
            "LoraLoader", model=model, clip=clip, lora_name=name,
            strength_model=strength, strength_clip=strength,
        )  # fmt: skip
        model, clip = [f"lora{i}", 0], [f"lora{i}", 1]
    flow["skip"] = _node("CLIPSetLastLayer", clip=clip, stop_at_clip_layer=-2)
    for key, text in (("pos", positive), ("neg", negative)):
        flow[key] = _node("CLIPTextEncode", clip=["skip", 0], text=text)
    flow["latent"] = _node("EmptyLatentImage", width=size[0], height=size[1], batch_size=1)
    flow["paint"] = _node(
        "KSampler", model=model, positive=["pos", 0], negative=["neg", 0],
        latent_image=["latent", 0], seed=seed, steps=20, cfg=5.5, sampler_name="dpmpp_2m",
        scheduler="karras", denoise=1.0,
    )  # fmt: skip
    flow["image"] = _node("VAEDecode", samples=["paint", 0], vae=["ckpt", 2])
    flow["save"] = _node("PreviewImage", images=["image", 0])
    return flow


def _node(kind: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": kind, "inputs": inputs}


def _shown(flow: Workflow) -> Any:
    return flow["save"]["inputs"]["images"]


def _pose(flow: Workflow, strength: float, end: float) -> None:
    flow["pose"] = _node("LoadImage", image="partnerai_pose.png")
    flow["net"] = _node("ControlNetLoader", control_net_name=CONTROL)
    flow["control"] = _node(
        "ControlNetApplyAdvanced", positive=["pos", 0], negative=["neg", 0],
        control_net=["net", 0], image=["pose", 0], strength=strength, start_percent=0.0,
        end_percent=end, vae=["ckpt", 2],
    )  # fmt: skip
    flow["paint"]["inputs"].update(positive=["control", 0], negative=["control", 1])


def _second_round(flow: Workflow, seed: int) -> None:
    flow["up"] = _node("ImageScaleBy", image=_shown(flow), upscale_method="lanczos", scale_by=1.25)
    flow["encode"] = _node("VAEEncode", pixels=["up", 0], vae=["ckpt", 2])
    first = flow["paint"]["inputs"]
    flow["touch"] = _node(
        "KSampler",
        **{**first, "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["encode", 0],
           "seed": seed, "steps": 10, "denoise": 0.38},
    )  # fmt: skip
    flow["final"] = _node(
        "VAEDecodeTiled", samples=["touch", 0], vae=["ckpt", 2], **DECODE_IN_TILES
    )
    flow["save"]["inputs"]["images"] = ["final", 0]


def _enlarge(flow: Workflow, size: tuple[int, int]) -> None:
    flow["sharp"] = _node("UpscaleModelLoader", model_name=ENLARGER)
    flow["x4"] = _node("ImageUpscaleWithModel", upscale_model=["sharp", 0], image=_shown(flow))
    flow["fit"] = _node(
        "ImageScale", image=["x4", 0], upscale_method="lanczos", width=size[0], height=size[1],
        crop="disabled",
    )  # fmt: skip
    flow["save"]["inputs"]["images"] = ["fit", 0]


def _inpaint(flow: Workflow, *, denoise: float, steps: int = 20) -> None:
    del flow["latent"]
    flow["base"] = _node("LoadImage", image="partnerai_base.png")
    flow["mask"] = _node("LoadImageMask", image="partnerai_mask.png", channel="red")
    flow["encode"] = _node("VAEEncode", pixels=["base", 0], vae=["ckpt", 2])
    flow["noise"] = _node("SetLatentNoiseMask", samples=["encode", 0], mask=["mask", 0])
    flow["paint"]["inputs"].update(latent_image=["noise", 0], denoise=denoise, steps=steps)


def config(drawing: Drawing, costume: str, seed: int) -> Document:
    return {
        "key": "partnerai",
        "generation": {
            "checkpoint": drawing.checkpoint,
            "loras": [{"name": name, "strength": strength} for name, strength in drawing.loras],
            "trigger": "",
            "identity": f"{drawing.who}, {drawing.body}",
            "sampler": {
                "steps": 30, "cfg": 6.0, "sampler": "euler_ancestral", "scheduler": "normal",
            },
            "costume": dressed(costume),
            "negative_extra": f"multiple views, {AGE_LOCK_ON_EVERY_PICTURE}",
            "pose": APOSE,
            "style": "anime illustration, detailed, soft shading, simple background",
            "negative_pose": NOT_APOSE.removeprefix(", "),
            "latent": list(DRAFT_SIZE),
            "seed": seed,
            "control": {"skeleton": POSE.name, "strength": 0.8, "end_percent": 0.7},
        },
        "seethrough": {"resolution": 1280, "steps": 30, "seed": 42, "offload": True},
        "assemble": {"rig_scale": 1.0},
    }  # fmt: skip


def pose() -> Document:
    document = json.loads(POSE.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def pose_picture(stands: Document) -> Image.Image:
    drawn, ends = picture(POSE_PICTURE), ("nose", "r_ankle", "l_wrist")
    here, there = (np.array([p["points"][e] for e in ends], np.float32) for p in (pose(), stands))
    size = (stands["width"], stands["height"])
    moved = cv2.warpAffine(np.asarray(drawn), cv2.getAffineTransform(here, there), size)
    return Image.fromarray(moved)
