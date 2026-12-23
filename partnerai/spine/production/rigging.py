"""C2 · From the corrected layers to a compiled skeleton. rig-c does the work, and here is asked
for less when it refuses something."""

import copy
import hashlib
import json
import re
import shutil
import sys

from ..build import CHEST, COMPILED, FILES, PACKED
from .anatomy import arm_joints, body, bust_points, keypoints, leg_joints, limbs, rims
from .rigc import CLOTH, NO_BUST, SECTIONS, fails, lift, slight, tail
from .stops import Blocked
from .work import MADE, Work

RIG = "work/rig"
PAINTING = ("--source", "painting.png")
LAYERS = (*PAINTING, "--full", "layers/clean")
MADE_BY_RIGC = FILES[:3]
PAGE = 4096
"""Every graphics card takes a texture of this size. rig-c alone begins a second page at 2048."""


def assemble(work: Work) -> None:
    if _unchanged(work):  # her bones too, which the next step would measure
        return
    # With the bones of an earlier round rig-c would cut the limbs before they are measured.
    work.config = {key: value for key, value in work.config.items() if key not in SECTIONS}
    work.corrected()
    said = work.rig("assemble", *LAYERS, "--config", MADE, "--out", "work")
    if "FAIL" in said or not (work.where / RIG / "parts.json").exists():
        raise RuntimeError(f"組不起來：{fails(said)}")


def propose(work: Work) -> None:
    """Bones, cloth and physics."""
    if _unchanged(work):
        return
    rig, pose = work.where / RIG, work.read("pose.json")
    settings = {key: value for key, value in work.config.items() if key not in SECTIONS}
    settings["cloth"] = copy.deepcopy(CLOTH)
    work.config = settings
    # The first time only to see where rig-c puts the hip.
    _ask(work, "--no-bust", NO_BUST)
    bones = work.read("work/proposal.json")["bones"]
    waist = next(bone["at"][1] for bone in bones if bone.get("name") == "hip")
    arms, legs = arm_joints(rig, pose), leg_joints(rig, waist, pose)
    bust = bust_points(rig, pose)
    if bust:
        work.write("bust.json", {side: bust[side] for side in ("apex_r", "apex_l")})
    for _ in range(len(CLOTH) + 4):
        work.config = settings
        work.write("keypoints.json", keypoints(rig, arms | legs))
        said = _ask(
            work, "--cloth", MADE, *(["--keypoints", "keypoints.json"] if arms or legs else []),
            *(["--bust-landmarks", "bust.json"] if bust else ["--no-bust", NO_BUST]),
        )  # fmt: skip
        refused = re.search(r'PROPOSE_CLOTH_DRAFTED: config\.cloth\."([^"]+)"', said)
        if refused:
            del settings["cloth"][refused[1]]
        elif bust and re.search(r"PROPOSE_BUST_|CONFIG_BUST_", said):
            _without("胸部物理", said)
            bust = None
        elif arms and "FAIL" in said and re.search(r"arm_|sleeve_|_elbow|_wrist", said):
            _without("手臂的關節", said)
            arms = {}
        elif legs and "FAIL" in said and re.search(r"KEYPOINTS_|leg_|ASSEMBLE_LIMB", said):
            _without("分開的雙腿", said)
            legs = {}
        else:
            break
    if "FAIL" in said:
        raise RuntimeError(f"提不出骨架：{fails(said)}")
    proposal = work.read("work/proposal.json")
    settings |= {key: proposal[key] for key in SECTIONS if key in proposal}
    body(settings, work.where, pose, bust)
    limbs(settings, rig)
    rims(settings, rig, work.where / "caps")
    if bust:
        work.write(CHEST.name, {"size": bust["size"], "radius": bust["radius"]})
    else:
        (work.where / CHEST).unlink(missing_ok=True)
    for _ in range(3):  # each link of a chain has to swing more than the one before
        if not lift(settings, said):
            break
        work.config = settings
        work.corrected()
        said = work.rig(
            "propose", "--parts", RIG, *PAINTING, "--out", "work", "--from-config", MADE
        )
    work.config = settings


def _ask(work: Work, *words: str) -> str:
    work.corrected()
    return work.rig("propose", "--parts", RIG, *LAYERS, "--out", "work", *words)


def _without(what: str, said: str) -> None:
    print(f"　這套不做{what}：{fails(said)}", file=sys.stderr)


def build(work: Work) -> None:
    compiled = work.where / COMPILED
    for name in MADE_BY_RIGC:  # the last round must not look like this one
        (compiled / name).unlink(missing_ok=True)
    if _unchanged(work) and _only_changes(work):
        return
    while True:
        work.corrected()
        said = work.rig("build", *LAYERS, "--config", MADE, "--out", "out", "--loop")
        settings = work.config
        joints = [s for limb in settings.get("limbs", {}).values() for s in limb["segments"]]
        capped = [segment for segment in joints if "cap" in segment]
        if "ASSEMBLE_LIMB_CAP_" not in said or not capped:
            break
        # rig-c measures some round joint one pixel differently. The outline there is not vital.
        for segment in capped:
            del segment["cap"]
        work.config = settings
    (work.where / "build.log").write_text(said, encoding="utf-8")
    if re.search(r"^build: PASS", said, re.M):
        work.job.check = "pass"
    elif slight(said):
        work.job.check = "review"
    else:
        raise RuntimeError(f"編譯檢查沒過：{fails(said)}")
    if missing := [name for name in MADE_BY_RIGC if not (compiled / name).exists()]:
        # Another painting would not help, because the check that stopped rig-c stays the same.
        raise Blocked(f"rig-c 停在檢查，沒寫出 {'、'.join(missing)}，要先把那一項改成 warning")
    work.job.checked = _body(work)


def _unchanged(work: Work) -> bool:
    work.corrected()
    return work.job.checked == _body(work)


def _body(work: Work) -> str:
    """All that the check of rig-c looks at. It wears nothing but what she was painted in."""
    made = work.read(MADE)
    made["assemble"].pop("alternates", None)
    digest = hashlib.sha256(json.dumps(made, sort_keys=True).encode())
    layers = (path for path in (work.where / "layers/clean").rglob("*") if path.is_file())
    for path in (work.where / "painting.png", *sorted(layers)):
        digest.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _only_changes(work: Work) -> bool:
    """The same skeleton as below, without eight minutes of measuring her joints once more.
    False when anything is missing. The long way then says why."""
    assembled = work.rig("assemble", *LAYERS, "--config", MADE, "--out", "work/final")
    if "FAIL" in assembled:
        return False
    shutil.rmtree(work.where / "out/rig", ignore_errors=True)
    rigged = work.rig(
        "rig", "--config", MADE, "--parts", "work/final/rig", "--out", "out/rig"
    )  # fmt: skip
    packed = work.pack(
        "build", "--rig", "out/rig/rig.json", "--motion", "out/rig/motion.json",
        "--out", COMPILED.as_posix(), "--profile", "rig-play", "--pack",
        "--page-edges", "free", "--pack-shape", "polygon",
    )  # fmt: skip
    (work.where / "build.log").write_text(assembled + rigged + packed, encoding="utf-8")
    return all((work.where / COMPILED / name).exists() for name in MADE_BY_RIGC)


def pack(work: Work) -> None:
    """More room between the parts on the texture. Drawn small, a part would otherwise show a
    thin line of its neighbour."""
    work.fresh(PACKED.as_posix())
    said = work.pack(
        "repack", COMPILED.as_posix(), "--out", PACKED.as_posix(), "--padding", 8,
        "--page-edges", "free", "--pack-shape", "polygon", "--page-size", PAGE,
    )  # fmt: skip
    pages = list((work.where / PACKED).glob("*.png"))
    if not pages:
        raise Blocked(f"貼圖重排失敗：{tail(said)}")
    if len(pages) > 1:
        raise Blocked("衣服和表情太多，一張貼圖放不下。要先從 config.json 的 alternates 拿掉幾套")
