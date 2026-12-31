"""
Stage 6 Phase 1: Automated Tests for Real-World Accuracy Baseline & Evaluation Framework.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.evaluate_stage6_baseline import (
    EVALUATION_CONCEPTS,
    REPORT_PATH,
    compute_wer,
    run_baseline_evaluation,
)


def test_wer_calculation_exact_and_substitution() -> None:
    wer0, edits0, n0 = compute_wer("Good morning", "good morning.")
    assert wer0 == 0.0 and edits0 == 0 and n0 == 2

    wer1, edits1, n1 = compute_wer("thank you", "thank")
    assert wer1 == 0.5 and edits1 == 1 and n1 == 2


def test_stage6_baseline_evaluation_metrics_are_separate_and_honest() -> None:
    report = run_baseline_evaluation(write_report=True)
    assert REPORT_PATH.exists()
    loaded = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert loaded["expert_validated"] is False
    assert loaded["physical_microphone_tested"] is False
    assert len(loaded["concept_results"]) == len(EVALUATION_CONCEPTS) == 20

    m = loaded["metrics"]
    # Verify separate metrics exist and are bounded [0, 1]
    for key in (
        "vocabulary_recognition_accuracy",
        "unsupported_word_detection_accuracy",
        "translation_concept_accuracy",
        "motion_asset_retrieval_accuracy",
        "e2e_text_to_motion_success_rate",
        "e2e_wav_to_motion_success_rate",
    ):
        assert 0.0 <= m[key] <= 1.0

    # Verify the 5 missing everyday concepts are honestly reported
    assert set(loaded["missing_concepts"]) == {"Line", "Medal", "Safety", "Photo", "Charger"}
    assert "Glass" in loaded["ambiguous_excluded_concepts"]
    assert m["unsupported_word_detection_accuracy"] == 1.0
