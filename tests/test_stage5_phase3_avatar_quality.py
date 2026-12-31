"""
Stage 5 Phase 3: Avatar Motion Quality, Neutral Pose Calibration,
Bone Mapping Completeness, Finger/Wrist Validity, and Repeatable Final Pose Tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest

from backend.services.isl_motion_service import get_isl_motion_sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_JS_PATH = PROJECT_ROOT / "frontend" / "app.js"
NODE_EXE = shutil.which("node")

PHASE3_SIGNS = (
    "HELLO",
    "THANKYOU",
    "HOWAREYOU",
    "FOLLOW",
    "PLAN",
    "WATCH",
    "PROJECT",
    "CARE",
)
FINGER_DIGITS = ("thumb", "index", "middle", "ring", "pinky")


def _enable_stage4fg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_PROJECT_CARE", "1")
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_STAGE4G", "1")


def _run_node_script(js_code: str) -> Dict[str, Any]:
    if not NODE_EXE:
        pytest.skip("Node.js runtime not available on PATH")
    proc = subprocess.run(
        [NODE_EXE, "-e", js_code],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# 1. Bone Mapping & Neutral Pose Calibration Checks
# ---------------------------------------------------------------------------


def test_avatar_bone_mapping_and_symmetric_bind_pose_invariants() -> None:
    """Verify 5-finger bone mapping, symmetric neutral bind pose, and smooth Y-interpolation."""
    src = APP_JS_PATH.read_text(encoding="utf-8")

    for digit in FINGER_DIGITS:
        assert f"{digit}:" in src, f"Missing digit mapping for {digit}"

    # Symmetric standing neutral pose calibration
    for token in (
        "this._bindPose.lUX = 1.42;",
        "this._bindPose.rUX = 1.42;",
        "this._bindPose.lUZ = 0.05;",
        "this._bindPose.rUZ = -0.05;",
        "this._bindPose.lFZ = 0.22;",
        "this._bindPose.rFZ = -0.22;",
        "this._bindPose.lHZ = -0.08;",
        "this._bindPose.rHZ = 0.08;",
    ):
        assert token in src

    # Phase 3 neutral-pose smooth Y-rotation interpolation fix
    assert "curr.lUY * (1 - t) + (REST.lUY || 0) * t" in src
    assert "curr.rUY * (1 - t) + (REST.rUY || 0) * t" in src
    assert "curr.lFY * (1 - t) + (REST.lFY || 0) * t" in src
    assert "curr.rFY * (1 - t) + (REST.rFY || 0) * t" in src


def test_wrist_continuity_nan_guard_and_frame0_flip_fix_in_runtime() -> None:
    """Verify Phase 3 TahinHandPoseController rejects NaN vectors and uses prevTarget only."""
    src = APP_JS_PATH.read_text(encoding="utf-8")
    assert "if (!Number.isFinite(yAxis.lengthSq()) || yAxis.lengthSq() < 1e-8) return false;" in src
    assert "if (!Number.isFinite(zAxis.lengthSq()) || zAxis.lengthSq() < 1e-8) return false;" in src
    assert "const refQuat = wristState?.prevTarget || null;" in src

    # Execute actual TahinHandPoseController.applyWorldCompensatedWrist with minimal THREE stub in Node.js
    start = src.index("class TahinHandPoseController {")
    end = src.index("/* \u2550\u2550", start)
    ctrl_src = src[start:end]

    res = _run_node_script(
        f"""
        const THREE = {{
          MathUtils: {{ clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)) }},
          Euler: class {{ constructor(x=0,y=0,z=0,o='XYZ'){{this.x=x;this.y=y;this.z=z;this.o=o;}} set(x,y,z,o){{this.x=x;this.y=y;this.z=z;return this;}} }},
          Quaternion: class {{
            constructor(x=0,y=0,z=0,w=1){{this.x=x;this.y=y;this.z=z;this.w=w;}}
            clone(){{return new THREE.Quaternion(this.x,this.y,this.z,this.w);}}
            copy(q){{this.x=q.x;this.y=q.y;this.z=q.z;this.w=q.w;return this;}}
            normalize(){{return this;}}
            invert(){{return this;}}
            multiply(q){{return this;}}
            slerp(q,a){{return this;}}
            setFromEuler(e){{return this;}}
            setFromRotationMatrix(m){{return this;}}
            angleTo(q){{return 0;}}
          }},
          Vector3: class {{
            constructor(x=0,y=0,z=0){{this.x=x;this.y=y;this.z=z;}}
            lengthSq(){{return this.x*this.x+this.y*this.y+this.z*this.z;}}
            normalize(){{const l=Math.sqrt(this.lengthSq())||1;this.x/=l;this.y/=l;this.z/=l;return this;}}
            dot(v){{return this.x*v.x+this.y*v.y+this.z*v.z;}}
            clone(){{return new THREE.Vector3(this.x,this.y,this.z);}}
            negate(){{this.x=-this.x;this.y=-this.y;this.z=-this.z;return this;}}
            addScaledVector(v,s){{this.x+=v.x*s;this.y+=v.y*s;this.z+=v.z*s;return this;}}
            crossVectors(a,b){{this.x=a.y*b.z-a.z*b.y;this.y=a.z*b.x-a.x*b.z;this.z=a.x*b.y-a.y*b.x;return this;}}
          }},
          Matrix4: class {{ makeBasis(){{return this;}} }}
        }};
        {ctrl_src}
        const ctrl = new TahinHandPoseController();
        const bone = {{ quaternion: new THREE.Quaternion() }};
        const qBind = new THREE.Quaternion();
        const qFore = new THREE.Quaternion();
        const nanRes = ctrl.applyWorldCompensatedWrist(bone, qBind, qFore, [NaN, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], 0, 1);
        const validRes = ctrl.applyWorldCompensatedWrist(bone, qBind, qFore, [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], 0, 1);
        console.log(JSON.stringify({{ nanRes, validRes }}));
        """
    )
    assert res["nanRes"] is False
    assert res["validRes"] is True


# ---------------------------------------------------------------------------
# 2. Finger Joint Validity, Left/Right Separation & Wrist/Palm Finiteness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gloss", PHASE3_SIGNS)
def test_phase3_finger_wrist_palm_validity_and_hand_separation(
    monkeypatch: pytest.MonkeyPatch, gloss: str
) -> None:
    """Validate 5-finger curls, finite wrist/palm values, and distinct L/R hands across all 8 signs."""
    _enable_stage4fg(monkeypatch)
    seq = get_isl_motion_sequence(gloss)
    assert seq is not None, f"Missing sequence for {gloss}"
    assert seq["expert_validated"] is False
    assert len(seq["frames"]) > 0

    active_hand_frames = 0
    for fr in seq["frames"]:
        rt = fr.get("retargeting", {})
        has_l = bool(fr.get("has_left_hand"))
        has_r = bool(fr.get("has_right_hand"))
        if has_l or has_r:
            active_hand_frames += 1

        for side_flag, det_key in ((has_l, "left_hand_detail"), (has_r, "right_hand_detail")):
            if not side_flag:
                continue
            det = rt.get(det_key)
            assert isinstance(det, dict)
            for curl_key in ("mcp_curls", "pip_curls"):
                curls = det.get(curl_key)
                assert isinstance(curls, dict) and set(curls.keys()) == set(FINGER_DIGITS)
                for digit in FINGER_DIGITS:
                    val = float(curls[digit])
                    assert math.isfinite(val) and -0.5 <= val <= 3.5

            for scalar_key in ("thumb_abduction", "wrist_pitch", "wrist_yaw", "wrist_roll"):
                if det.get(scalar_key) is not None:
                    assert math.isfinite(float(det[scalar_key]))

            for vec_key in ("finger_dir", "palm_normal"):
                vec = det.get(vec_key)
                if vec is not None:
                    assert len(vec) == 3 and all(math.isfinite(float(x)) for x in vec)
                    norm = math.sqrt(sum(float(x) ** 2 for x in vec))
                    assert norm > 1e-4, f"Near-zero {vec_key} in {gloss}"

        if has_l and has_r:
            assert rt.get("left_hand_detail") != rt.get("right_hand_detail") or rt.get("left_arm") != rt.get("right_arm")

    assert active_hand_frames > 0


# ---------------------------------------------------------------------------
# 3. Repeatable Final Pose & Clean Neutral Restoration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gloss", PHASE3_SIGNS)
def test_repeatable_final_pose_across_consecutive_requests(
    monkeypatch: pytest.MonkeyPatch, gloss: str
) -> None:
    """Final frame of every sign must be 100% repeatable across repeated calls."""
    _enable_stage4fg(monkeypatch)
    final_sigs = []
    for _ in range(5):
        seq = get_isl_motion_sequence(gloss)
        assert seq is not None
        final_frame = seq["frames"][-1]
        sig = hashlib.sha256(
            json.dumps(final_frame, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        final_sigs.append(sig)
    assert len(set(final_sigs)) == 1
