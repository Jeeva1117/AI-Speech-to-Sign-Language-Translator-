"""
Stage 6 Phase 2: Automated Tests for Vocabulary Gap Analysis,
Glass Ambiguity Safety, Readiness Classification, and Mic Trial Logger.
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_service import get_isl_word_index
from scripts.analyze_stage6_vocabulary_readiness import (
    READINESS_REPORT_PATH,
    build_readiness_report,
    log_microphone_trial,
)


def test_stage6_phase2_readiness_report_and_classifications() -> None:
    report = build_readiness_report(write_report=True)
    assert READINESS_REPORT_PATH.exists()
    loaded = json.loads(READINESS_REPORT_PATH.read_text(encoding="utf-8"))

    assert loaded["expert_validated"] is False
    assert loaded["physical_microphone_tested"] is False
    assert len(loaded["concept_readiness"]) == 20

    by_concept = {r["concept"]: r for r in loaded["concept_readiness"]}
    for missing in ("Line", "Medal", "Safety", "Charger"):
        assert by_concept[missing]["readiness"] == "UNSUPPORTED"
        assert by_concept[missing]["include_samples"] == 0

    # Photo has 14 INCLUDE 'photograph' related samples -> NEEDS EXPERT REVIEW
    assert by_concept["Photo"]["readiness"] == "NEEDS EXPERT REVIEW"
    assert any(c["label"] == "photograph" and c["samples"] == 14 for c in by_concept["Photo"]["related_candidates"])

    # Glass ambiguity must be preserved and never mapped to CUP
    assert by_concept["Glass"]["readiness"] == "NEEDS EXPERT REVIEW"
    assert loaded["glass_ambiguity_investigation"]["silently_mapped_to_cup"] is False


def test_missing_and_glass_remain_unsupported_in_runtime_planner() -> None:
    inc = get_isl_word_index()
    for word in ("line", "medal", "safety", "photo", "charger", "glass"):
        plan = plan_isl_sequence(word, inc, fingerspell_oov=False)
        assert word in plan["unsupported_words"]
    glass_plan = plan_isl_sequence("glass", inc, fingerspell_oov=False)
    assert "cup" not in glass_plan["gloss_tokens"]


def test_microphone_trial_logger_records_all_required_fields(tmp_path: Path) -> None:
    log_file = tmp_path / "mic_trials.jsonl"
    entry = log_microphone_trial(
        reference_sentence="Hello, where is my charger",
        recognized_transcription="Hello where is my charger",
        processing_latency_ms=412.5,
        failure_reason="charger unsupported",
        log_path=log_file,
    )
    assert log_file.exists()
    recorded = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert recorded == entry
    assert recorded["wer"] == 0.0
    assert recorded["processing_latency_ms"] == 412.5
    assert "charger" in recorded["unsupported_words"]
    assert recorded["motion_availability"]["hello"] is True
    assert recorded["motion_availability"]["charger"] is False
    assert recorded["failure_reason"] == "charger unsupported"
