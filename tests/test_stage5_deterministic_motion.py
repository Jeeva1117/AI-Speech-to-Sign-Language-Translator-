"""
Stage 5 Phase 1: Automated Deterministic Motion Signature, Sequence Contamination,
Hand Assignment, Negative Edge-Case, and Queue/Interruption Regression Tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_service import (
    _apply_palm_continuity_guard,
    get_bridgeconn_stage2b_index,
    get_isl_motion_sequence,
    get_isl_word_index,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_JS_PATH = PROJECT_ROOT / "frontend" / "app.js"

STAGE5_TARGET_SIGNS = ("FOLLOW", "PLAN", "WATCH", "PROJECT", "CARE")


def _canonical_motion_signature(seq: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 signature of canonical motion frames."""
    payload = json.dumps(
        seq["frames"],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _enable_stage4fg_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_PROJECT_CARE", "1")
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_STAGE4G", "1")


def _disable_stage4fg_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_PROJECT_CARE", "0")
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_STAGE4G", "0")


# ---------------------------------------------------------------------------
# 1. 20-Run Deterministic Motion Signatures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gloss", STAGE5_TARGET_SIGNS)
def test_20_run_deterministic_motion_signature(
    monkeypatch: pytest.MonkeyPatch, gloss: str
) -> None:
    """Same sign must produce identical SHA-256 motion signature across 20 runs."""
    _enable_stage4fg_flags(monkeypatch)

    signatures: List[str] = []
    frame_counts: List[int] = []
    durations: List[int] = []
    source_samples: List[str] = []
    both_hands_flags: List[bool] = []

    for _ in range(20):
        seq = get_isl_motion_sequence(gloss)
        assert seq is not None, f"Expected playable sequence for {gloss}"
        assert seq["expert_validated"] is False
        assert seq["total_frames"] == len(seq["frames"])
        assert seq["total_frames"] > 0
        assert seq["duration_ms"] > 0

        signatures.append(_canonical_motion_signature(seq))
        frame_counts.append(seq["total_frames"])
        durations.append(seq["duration_ms"])
        source_samples.append(seq["source_sample"])
        both_hands_flags.append(seq["requires_both_hands"])

    assert len(set(signatures)) == 1, f"Non-deterministic signatures for {gloss}: {set(signatures)}"
    assert len(set(frame_counts)) == 1
    assert len(set(durations)) == 1
    assert len(set(source_samples)) == 1
    assert len(set(both_hands_flags)) == 1


def test_asset_selection_is_deterministic_across_repeated_index_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage 2B index resolution must not depend on mutable state or random order."""
    _enable_stage4fg_flags(monkeypatch)
    baseline = {k: str(v) for k, v in get_bridgeconn_stage2b_index().items()}
    for _ in range(10):
        current = {k: str(v) for k, v in get_bridgeconn_stage2b_index().items()}
        assert current == baseline


# ---------------------------------------------------------------------------
# 2. Sequence Contamination Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sequence",
    [
        ("FOLLOW", "PLAN", "FOLLOW"),
        ("PLAN", "WATCH", "PLAN"),
        ("WATCH", "FOLLOW", "WATCH"),
        ("FOLLOW", "PLAN", "WATCH", "PROJECT", "CARE"),
    ],
)
def test_interleaved_sequences_have_zero_contamination(
    monkeypatch: pytest.MonkeyPatch, sequence: tuple[str, ...]
) -> None:
    """Playing other signs between repetitions must not alter motion signatures."""
    _enable_stage4fg_flags(monkeypatch)

    baseline_sigs = {
        gloss: _canonical_motion_signature(get_isl_motion_sequence(gloss))
        for gloss in set(sequence)
    }

    for gloss in sequence:
        seq = get_isl_motion_sequence(gloss)
        assert seq is not None
        assert _canonical_motion_signature(seq) == baseline_sigs[gloss]


# ---------------------------------------------------------------------------
# 3. Hand Assignment & Palm Continuity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gloss", STAGE5_TARGET_SIGNS)
def test_anatomical_hand_assignment_and_finite_landmarks(
    monkeypatch: pytest.MonkeyPatch, gloss: str
) -> None:
    """Verify valid left/right hand separation, finite retargeting, and valid palm normals."""
    _enable_stage4fg_flags(monkeypatch)
    seq = get_isl_motion_sequence(gloss)
    assert seq is not None

    lh_present_frames = 0
    rh_present_frames = 0
    both_present_identical_count = 0

    for frame in seq["frames"]:
        has_lh = bool(frame.get("has_left_hand"))
        has_rh = bool(frame.get("has_right_hand"))
        retargeting = frame.get("retargeting", {})
        lh_det = retargeting.get("left_hand_detail")
        rh_det = retargeting.get("right_hand_detail")

        if has_lh:
            lh_present_frames += 1
            assert isinstance(lh_det, dict)
            for curl_key in ("mcp_curls", "pip_curls"):
                curls = lh_det.get(curl_key)
                assert isinstance(curls, dict) and set(curls.keys()) == {"thumb", "index", "middle", "ring", "pinky"}
                assert all(math.isfinite(float(v)) for v in curls.values())
            if lh_det.get("palm_normal") is not None:
                pn = lh_det["palm_normal"]
                assert len(pn) == 3 and all(math.isfinite(float(v)) for v in pn)

        if has_rh:
            rh_present_frames += 1
            assert isinstance(rh_det, dict)
            for curl_key in ("mcp_curls", "pip_curls"):
                curls = rh_det.get(curl_key)
                assert isinstance(curls, dict) and set(curls.keys()) == {"thumb", "index", "middle", "ring", "pinky"}
                assert all(math.isfinite(float(v)) for v in curls.values())
            if rh_det.get("palm_normal") is not None:
                pn = rh_det["palm_normal"]
                assert len(pn) == 3 and all(math.isfinite(float(v)) for v in pn)

        if has_lh and has_rh and isinstance(lh_det, dict) and isinstance(rh_det, dict):
            # Left and right hand details + arm targets must not be identical copies
            if lh_det == rh_det and retargeting.get("left_arm") == retargeting.get("right_arm"):
                both_present_identical_count += 1

    assert (lh_present_frames + rh_present_frames) > 0
    assert both_present_identical_count == 0


def test_one_handed_palm_guard_does_not_bleed_opposite_hand() -> None:
    """One-handed frames must never copy or contaminate the missing opposite hand."""
    frames = [
        {
            "has_right_hand": True,
            "has_left_hand": False,
            "retargeting": {"right_hand_detail": {"palm_normal": [0.0, 0.0, 1.0]}},
        },
        {
            "has_right_hand": True,
            "has_left_hand": False,
            "retargeting": {"right_hand_detail": {"palm_normal": [0.0, 0.0, -1.0]}},
        },
        {
            "has_right_hand": True,
            "has_left_hand": False,
            "retargeting": {"right_hand_detail": {"palm_normal": [0.0, 0.0, 1.0]}},
        },
    ]
    guarded, interventions = _apply_palm_continuity_guard(frames)
    assert len(guarded) == 3
    assert interventions >= 1
    for fr in guarded:
        assert fr["has_left_hand"] is False
        assert "left_hand_detail" not in fr["retargeting"]
        pn = fr["retargeting"]["right_hand_detail"]["palm_normal"]
        assert all(math.isfinite(v) for v in pn)


def test_include_then_bridgeconn_has_no_cross_dataset_contamination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alternating INCLUDE (HELLO) and BridgeConn (FOLLOW) must remain isolated."""
    _enable_stage4fg_flags(monkeypatch)
    hello_base = _canonical_motion_signature(get_isl_motion_sequence("HELLO"))
    follow_base = _canonical_motion_signature(get_isl_motion_sequence("FOLLOW"))

    for _ in range(3):
        assert _canonical_motion_signature(get_isl_motion_sequence("HELLO")) == hello_base
        assert _canonical_motion_signature(get_isl_motion_sequence("FOLLOW")) == follow_base


# ---------------------------------------------------------------------------
# 4. Negative & Boundary Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unknown", ["NONEXISTENT_SIGN_XYZ_999", "", "   ", "UNKNOWN_CONCEPT_404"])
def test_unknown_concepts_return_none_and_stay_unsupported(unknown: str) -> None:
    """Unknown concepts must return None and never silently map to unrelated assets."""
    assert get_isl_motion_sequence(unknown) is None
    if unknown.strip():
        tok = unknown.strip().lower()
        plan = plan_isl_sequence(unknown.strip(), get_isl_word_index())
        assert plan["playable_gloss_tokens"] == []
        assert plan["sign_status"][tok] == "unsupported"
        assert tok in plan["unsupported_words"]


@pytest.mark.parametrize("gloss", STAGE5_TARGET_SIGNS)
def test_disabled_flags_keep_stage4fg_concepts_unavailable(
    monkeypatch: pytest.MonkeyPatch, gloss: str
) -> None:
    """When feature flags are 0, Stage 4F/4G concepts must not resolve."""
    _disable_stage4fg_flags(monkeypatch)
    idx = get_bridgeconn_stage2b_index()
    assert gloss.lower() not in idx
    assert get_isl_motion_sequence(gloss) is None


def test_palm_continuity_guard_handles_empty_and_malformed_frames() -> None:
    """Guard must safely handle empty lists, malformed dicts, and zero-norm palm normals."""
    guarded_empty, count_empty = _apply_palm_continuity_guard([])
    assert guarded_empty == []
    assert count_empty == 0

    malformed = [
        {},
        {"retargeting": {}},
        {"has_left_hand": False, "retargeting": {"left_hand_detail": None, "right_hand_detail": {}}},
        {"has_left_hand": False, "retargeting": {"left_hand_detail": {"palm_normal": [0.0, 0.0, 0.0]}}},
    ]
    guarded_malformed, count_malformed = _apply_palm_continuity_guard(malformed)
    assert len(guarded_malformed) == 4
    assert count_malformed == 0

    # Zero-norm palm normal after a valid frame is repaired from previous valid frame (>=3 frames)
    repair_seq = [
        {"has_left_hand": True, "retargeting": {"left_hand_detail": {"palm_normal": [0.0, 1.0, 0.0]}}},
        {"has_left_hand": True, "retargeting": {"left_hand_detail": {"palm_normal": [0.0, 0.0, 0.0]}}},
        {"has_left_hand": True, "retargeting": {"left_hand_detail": {"palm_normal": [0.0, 1.0, 0.0]}}},
    ]
    repaired, repair_count = _apply_palm_continuity_guard(repair_seq)
    assert repair_count == 1
    assert repaired[1]["retargeting"]["left_hand_detail"]["palm_normal"] == [0.0, 1.0, 0.0]


# ---------------------------------------------------------------------------
# 5. Frontend Queue & Interruption Lifecycle Regression Checks
# ---------------------------------------------------------------------------


def test_frontend_realtime_engine_and_play_lifecycle_invariants() -> None:
    """Verify RealtimeEngine preemption tokens, timers, and clean pose reset hooks."""
    src = APP_JS_PATH.read_text(encoding="utf-8")

    # playDatasetSign must increment _animToken, reset wristState, and resetPose when not coarticulated
    assert "const myToken = ++this._animToken;" in src
    assert "const wristState = { left: { prevTarget: null }, right: { prevTarget: null } };" in src
    assert "if (!coarticulateFromPrev) {\n            this.resetPose(true);\n        }" in src or (
        "if (!coarticulateFromPrev)" in src and "this.resetPose(true);" in src
    )

    # RealtimeEngine must define cancellation token, pending start clearer, and preemption methods
    required_engine_patterns = [
        r"this\._runToken\s*=\s*0;",
        r"_clearPendingStart\(\)\s*\{",
        r"load\(items,\s*autoPlay\s*=\s*true\)\s*\{[\s\S]*?this\._clearPendingStart\(\);[\s\S]*?this\._runToken\+\+;[\s\S]*?this\.avatar\.resetPose\(false\);",
        r"interrupt\(items\)\s*\{[\s\S]*?this\._clearPendingStart\(\);[\s\S]*?this\._runToken\+\+;[\s\S]*?this\.avatar\.resetPose\(true\);",
        r"append\(items\)\s*\{",
        r"pause\(\)\s*\{[\s\S]*?this\._clearPendingStart\(\);",
        r"replay\(\)\s*\{[\s\S]*?this\._clearPendingStart\(\);[\s\S]*?this\._runToken\+\+;[\s\S]*?this\.avatar\.resetPose\(true\);",
        r"stop\(\)\s*\{[\s\S]*?this\._clearPendingStart\(\);[\s\S]*?this\._runToken\+\+;",
    ]
    for pattern in required_engine_patterns:
        assert re.search(pattern, src), f"Missing RealtimeEngine lifecycle invariant: {pattern}"
