"""C2 · Compiler checks and the child process that runs rig-c."""

import os
import sys
from pathlib import Path

import pytest

from partnerai.spine.production.rigc import Runner, slight
from partnerai.spine.production.stops import Blocked


def test_a_few_changed_pixels_at_a_bent_joint_still_pass() -> None:
    bent = (
        '[check]   FAIL  CHECK_SEAM_OVER_RANGE: joint "elbow" (config.limbs.arm_r segment 1, '
        'part "forearm_r", bone "sleeve_r1") bent 15° — {} frame px over 40 (3 over 80) '
        "at frame scale 1.020323, mean |d| {}/255, against the same pose\n"
        "build: stopped at check; 1 bar(s) not met, so no loop was encoded and no artifact "
        "is reported"
    )
    assert slight(bent.format(36, 0.001))
    assert not slight(bent.format(400, 0.001))
    assert not slight(bent.format(36, 4))


def test_a_hairline_seam_while_shifting_weight_still_passes() -> None:
    seam = (
        '[check]   FAIL  CHECK_SEAM_OVER_MOTION: body-root seam "bottomwear|thigh_l" in "sway" '
        "— underGhost at frame 25 (t = 2.08s): {} cells, cell 0.99, world box "
        "[267, 1187, 270, 1199]; at most 14 cells, the unchanged one-cell floor, is required\n"
        "build: stopped at check; 1 bar(s) not met, so no loop was encoded and no artifact "
        "is reported"
    )
    assert slight(seam.format(21))  # A 3 by 12 px outline along the slit.
    assert not slight(seam.format(513))  # A large patch of thigh shows past the hem.
    assert not slight(seam.format(21).replace('"sway"', '"idle"'))  # No gap at rest.
    assert not slight(seam.format(21) + "\n[check]   FAIL  CHECK_TIP_OVER_ROOT: x")


def run_child(code: str) -> str:
    runner = Runner(Path.cwd(), lambda: False, None)
    return runner([sys.executable, "-c", code], 10)


def test_child_has_no_jsc_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "BUN_JSC_other"
    monkeypatch.setenv("BUN_JSC_useWebAssembly", "1")
    monkeypatch.setenv(key, "2")
    said = run_child("import os; print([k for k in os.environ if k.startswith('BUN_JSC_')])")
    assert said.strip() == "[]"
    assert os.environ[key] == "2"


def test_tool_folder_comes_first_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", os.defpath)
    said = run_child("import os; print(os.environ['PATH'])")
    assert said.strip() == str(Path(sys.executable).parent) + os.pathsep + os.defpath


def test_failed_check_returns_tool_output() -> None:
    output = "error: check failed\n  FAIL  CHECK_CHAIN_LAG: bone x\nFAIL  X"
    said = run_child(f"print({output!r}); raise SystemExit(1)")
    assert said == output + "\n"


def test_startup_error_blocks_job() -> None:
    first = "error: invalid JSC environment variable"
    with pytest.raises(Blocked) as caught:
        run_child(
            f"import sys; print({first!r}, file=sys.stderr); sys.exit('BUN_JSC_useWebAssembly=1')"
        )
    assert first in str(caught.value)
    assert "BUN_JSC_useWebAssembly" not in str(caught.value)


def test_zero_exit_returns_error_text() -> None:
    assert run_child("print('error: example')") == "error: example\n"
