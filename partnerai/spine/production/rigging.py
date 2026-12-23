import copy
import hashlib
import json
import re
import shutil
import sys

from ..build import COMPILED, FILES, MEASURED_CHEST, PACKED
from .anatomy import (
    arm_joints,
    bust_points,
    joint_outlines,
    keypoints,
    leg_joints,
    set_up_body,
    set_up_limbs,
)
from .rigc import (
    CLOTH_SETTINGS,
    PROPOSED_SECTIONS,
    SAYS_NO_TOP,
    failures,
    gap_is_invisible,
    raise_amplitudes,
    tail,
)
from .stops import Blocked
from .work import MADE, Work

RIG = "work/rig"
PAINTING = ("--source", "painting.png")
LAYERS = (*PAINTING, "--full", "layers/clean")
MADE_BY_RIGC = FILES[:3]
TEXTURE_SIDE = 4096


def assemble(work: Work) -> None:
    if _unchanged(work):
        return
    work.config = {key: value for key, value in work.config.items() if key not in PROPOSED_SECTIONS}
    work.corrected()
    said = work.rig("assemble", *LAYERS, "--config", MADE, "--out", "work")
    if "FAIL" in said or not (work.where / RIG / "parts.json").exists():
        raise RuntimeError(f"組不起來：{failures(said)}")


def propose(work: Work) -> None:
    if _unchanged(work):
        return
    rig, pose = work.where / RIG, work.read("pose.json")
    settings = {key: value for key, value in work.config.items() if key not in PROPOSED_SECTIONS}
    settings["cloth"] = copy.deepcopy(CLOTH_SETTINGS)
    work.config = settings
    _ask(work, "--no-bust", SAYS_NO_TOP)
    bones = work.read("work/proposal.json")["bones"]
    waist = next(bone["at"][1] for bone in bones if bone.get("name") == "hip")
    arms, legs = arm_joints(rig, pose), leg_joints(rig, waist, pose)
    bust = bust_points(rig, pose)
    if bust:
        work.write("bust.json", {side: bust[side] for side in ("apex_r", "apex_l")})
    for _ in range(len(CLOTH_SETTINGS) + 4):
        work.config = settings
        work.write("keypoints.json", keypoints(rig, arms | legs))
        said = _ask(
            work, "--cloth", MADE, *(["--keypoints", "keypoints.json"] if arms or legs else []),
            *(["--bust-landmarks", "bust.json"] if bust else ["--no-bust", SAYS_NO_TOP]),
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
        raise RuntimeError(f"提不出骨架：{failures(said)}")
    proposal = work.read("work/proposal.json")
    settings |= {key: proposal[key] for key in PROPOSED_SECTIONS if key in proposal}
    set_up_body(settings, work.where, pose, bust)
    set_up_limbs(settings, rig)
    joint_outlines(settings, rig, work.where / "caps")
    if bust:
        work.write(MEASURED_CHEST.name, {"size": bust["size"], "radius": bust["radius"]})
    else:
        (work.where / MEASURED_CHEST).unlink(missing_ok=True)
    for _ in range(3):
        if not raise_amplitudes(settings, said):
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
    print(f"　這套不做{what}：{failures(said)}", file=sys.stderr)


def build(work: Work) -> None:
    compiled = work.where / COMPILED
    for name in MADE_BY_RIGC:
        (compiled / name).unlink(missing_ok=True)
    if _unchanged(work) and _keep_measured_rig(work):
        return
    while True:
        work.corrected()
        said = work.rig("build", *LAYERS, "--config", MADE, "--out", "out", "--loop")
        settings = work.config
        joints = [s for limb in settings.get("limbs", {}).values() for s in limb["segments"]]
        capped = [segment for segment in joints if "cap" in segment]
        if "ASSEMBLE_LIMB_CAP_" not in said or not capped:
            break
        for segment in capped:
            del segment["cap"]
        work.config = settings
    (work.where / "build.log").write_text(said, encoding="utf-8")
    if re.search(r"^build: PASS", said, re.M):
        work.job.check = "pass"
    elif gap_is_invisible(said):
        work.job.check = "review"
    else:
        raise RuntimeError(f"編譯檢查沒過：{failures(said)}")
    if missing := [name for name in MADE_BY_RIGC if not (compiled / name).exists()]:
        raise Blocked(f"rig-c 停在檢查，沒寫出 {'、'.join(missing)}，要先把那一項改成 warning")
    work.job.checked = _what_the_check_sees(work)


def _unchanged(work: Work) -> bool:
    work.corrected()
    return work.job.checked == _what_the_check_sees(work)


def _what_the_check_sees(work: Work) -> str:
    made = work.read(MADE)
    made["assemble"].pop("alternates", None)
    digest = hashlib.sha256(json.dumps(made, sort_keys=True).encode())
    layers = (path for path in (work.where / "layers/clean").rglob("*") if path.is_file())
    for path in (work.where / "painting.png", *sorted(layers)):
        digest.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _keep_measured_rig(work: Work) -> bool:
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
    work.fresh(PACKED.as_posix())
    said = work.pack(
        "repack", COMPILED.as_posix(), "--out", PACKED.as_posix(), "--padding", 8,
        "--page-edges", "free", "--pack-shape", "polygon", "--page-size", TEXTURE_SIDE,
    )  # fmt: skip
    pages = list((work.where / PACKED).glob("*.png"))
    if not pages:
        raise Blocked(f"貼圖重排失敗：{tail(said)}")
    if len(pages) > 1:
        raise Blocked("衣服和表情太多，一張貼圖放不下。要先從 config.json 的 alternates 拿掉幾套")
