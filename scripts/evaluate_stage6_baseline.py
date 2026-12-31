"""
Stage 6 Phase 1: Reproducible Real-World Accuracy Baseline Evaluation Framework.

Measures 7 separate metrics (never combined into a single misleading score):
1. Speech transcription accuracy (WER on prerecorded WAV fixtures)
2. Vocabulary recognition accuracy
3. Unsupported-word detection
4. Translation concept accuracy
5. Motion asset retrieval accuracy
6. End-to-end pipeline success rate (text-to-motion & WAV-to-motion separately)
7. Per-stage and end-to-end latency
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_service import (
    get_bridgeconn_stage2b_index,
    get_isl_motion_sequence,
    get_isl_word_index,
    is_bridgeconn_project_care_enabled,
    is_bridgeconn_stage4g_enabled,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "stage6_phase1_accuracy_baseline.json"
AUDIO_FIXTURES_DIR = PROJECT_ROOT / "scratch" / "audio_fixtures"

EVALUATION_CONCEPTS: List[Dict[str, str]] = [
    # Existing core greeting/conversation signs (4)
    {"concept": "Hello", "category": "existing", "expected_gloss": "hello"},
    {"concept": "Good morning", "category": "existing", "expected_gloss": "goodmorning"},
    {"concept": "Thank you", "category": "existing", "expected_gloss": "thankyou"},
    {"concept": "How are you", "category": "existing", "expected_gloss": "howareyou"},
    # Everyday vocabulary requested for evaluation (16)
    {"concept": "Sorry", "category": "everyday", "expected_gloss": "sorry"},
    {"concept": "Line", "category": "everyday", "expected_gloss": "line"},
    {"concept": "News", "category": "everyday", "expected_gloss": "news"},
    {"concept": "Plate", "category": "everyday", "expected_gloss": "plate"},
    {"concept": "Glass", "category": "everyday", "expected_gloss": "glass"},
    {"concept": "Cup", "category": "everyday", "expected_gloss": "cup"},
    {"concept": "Box", "category": "everyday", "expected_gloss": "box"},
    {"concept": "TV", "category": "everyday", "expected_gloss": "television"},
    {"concept": "Medal", "category": "everyday", "expected_gloss": "medal"},
    {"concept": "Safety", "category": "everyday", "expected_gloss": "safety"},
    {"concept": "Photo", "category": "everyday", "expected_gloss": "photo"},
    {"concept": "Window", "category": "everyday", "expected_gloss": "window"},
    {"concept": "Charger", "category": "everyday", "expected_gloss": "charger"},
    {"concept": "Light", "category": "everyday", "expected_gloss": "light"},
    {"concept": "Fan", "category": "everyday", "expected_gloss": "fan"},
    {"concept": "Floor", "category": "everyday", "expected_gloss": "floor"},
]

WAV_FIXTURES: List[Dict[str, Any]] = [
    {"filename": "hello.wav", "reference": "hello", "expected_glosses": ["hello"]},
    {"filename": "good_morning.wav", "reference": "good morning", "expected_glosses": ["goodmorning"]},
    {"filename": "thank_you.wav", "reference": "thank you", "expected_glosses": ["thankyou"]},
    {"filename": "you.wav", "reference": "you", "expected_glosses": ["you"]},
    {"filename": "hello_and_you.wav", "reference": "hello and you", "expected_glosses": ["hello", "you"]},
]


def _normalize_words(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return [w for w in cleaned.split() if w]


def compute_wer(reference: str, hypothesis: str) -> Tuple[float, int, int]:
    """Compute Word Error Rate (edit_distance / ref_word_count)."""
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return (0.0 if not hyp else 1.0), len(hyp), 0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    edits = dp[len(ref)][len(hyp)]
    return round(edits / len(ref), 4), edits, len(ref)


def run_baseline_evaluation(write_report: bool = True) -> Dict[str, Any]:
    inc_index = get_isl_word_index()
    bc_index = get_bridgeconn_stage2b_index()
    client = TestClient(app)

    concept_results: List[Dict[str, Any]] = []
    vocab_recognized = 0
    translation_correct = 0
    motion_retrieved = 0
    e2e_text_success = 0
    expected_unsupported = {"line", "glass", "medal", "safety", "photo", "charger"}
    unsupported_detected_correctly = 0

    for item in EVALUATION_CONCEPTS:
        concept = item["concept"]
        expected_gloss = item["expected_gloss"]

        t0 = time.perf_counter()
        plan = plan_isl_sequence(concept, inc_index, fingerspell_oov=False)
        trans_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        gloss_tokens = plan.get("gloss_tokens", [])
        unsupported = plan.get("unsupported_words", [])
        in_vocab = (expected_gloss in inc_index) or (expected_gloss in bc_index)
        if in_vocab:
            vocab_recognized += 1

        trans_ok = expected_gloss in gloss_tokens
        if trans_ok:
            translation_correct += 1

        t1 = time.perf_counter()
        # Safe behavior: ambiguous/unsupported concepts must not be played as verified signs
        is_flagged_unsupported = expected_gloss in unsupported or len(unsupported) > 0
        seq = None if is_flagged_unsupported else get_isl_motion_sequence(expected_gloss)
        motion_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        motion_ok = seq is not None and len(seq.get("frames", [])) > 0
        if motion_ok:
            motion_retrieved += 1

        if expected_gloss in expected_unsupported:
            if is_flagged_unsupported and not motion_ok:
                unsupported_detected_correctly += 1

        e2e_ok = trans_ok and motion_ok and not is_flagged_unsupported
        if e2e_ok:
            e2e_text_success += 1

        inc_samples = len(inc_index.get(expected_gloss, [])) if expected_gloss in inc_index else 0
        bc_samples = 1 if expected_gloss in bc_index else 0

        concept_results.append(
            {
                "concept": concept,
                "category": item["category"],
                "expected_gloss": expected_gloss,
                "in_runtime_vocab": in_vocab,
                "include_samples": inc_samples,
                "bridgeconn_2b_samples": bc_samples,
                "generated_gloss_tokens": gloss_tokens,
                "unsupported_words": unsupported,
                "translation_concept_match": trans_ok,
                "motion_retrieved": motion_ok,
                "motion_source": seq.get("source_dataset") if seq else None,
                "motion_frames": seq.get("total_frames") if seq else 0,
                "expert_validated": seq.get("expert_validated", False) if seq else False,
                "e2e_text_to_motion_success": e2e_ok,
                "translation_ms": trans_ms,
                "motion_retrieval_ms": motion_ms,
            }
        )

    # Prerecorded WAV fixture evaluation (separate from physical microphone)
    wav_results: List[Dict[str, Any]] = []
    total_edits = 0
    total_ref_words = 0
    wav_e2e_success = 0

    for idx, fx in enumerate(WAV_FIXTURES):
        wav_path = AUDIO_FIXTURES_DIR / fx["filename"]
        if not wav_path.exists():
            wav_results.append({"filename": fx["filename"], "present": False})
            continue

        t_aud = time.perf_counter()
        with open(wav_path, "rb") as fh:
            resp = client.post(
                "/v3/process-audio",
                files={"file": (fx["filename"], fh, "audio/wav")},
                data={
                    "request_id": f"stage6_eval_{idx+1:04d}",
                    "session_id": "stage6_phase1_baseline",
                    "target_language": "ISL",
                },
            )
        aud_ms = round((time.perf_counter() - t_aud) * 1000.0, 2)
        payload = resp.json() if resp.status_code == 200 else {}
        transcript = payload.get("transcript") or payload.get("raw_transcript") or ""
        wer, edits, ref_len = compute_wer(fx["reference"], transcript)
        total_edits += edits
        total_ref_words += ref_len

        plan = plan_isl_sequence(transcript, inc_index, fingerspell_oov=False) if transcript else {"gloss_tokens": [], "unsupported_words": []}
        gloss_tokens = plan.get("gloss_tokens", [])
        all_motions_ok = all(get_isl_motion_sequence(g) is not None for g in fx["expected_glosses"]) and all(
            g in gloss_tokens for g in fx["expected_glosses"]
        )
        if resp.status_code == 200 and all_motions_ok:
            wav_e2e_success += 1

        wav_results.append(
            {
                "filename": fx["filename"],
                "present": True,
                "http_status": resp.status_code,
                "reference": fx["reference"],
                "transcript": transcript,
                "wer": wer,
                "edits": edits,
                "ref_words": ref_len,
                "expected_glosses": fx["expected_glosses"],
                "generated_gloss_tokens": gloss_tokens,
                "e2e_wav_to_motion_success": resp.status_code == 200 and all_motions_ok,
                "asr_latency_ms": aud_ms,
            }
        )

    corpus_wer = round(total_edits / total_ref_words, 4) if total_ref_words else None
    report: Dict[str, Any] = {
        "stage": "Stage 6 Phase 1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "expert_validated": False,
        "physical_microphone_tested": False,
        "feature_flags": {
            "ISL_ENABLE_BRIDGECONN_PROJECT_CARE": is_bridgeconn_project_care_enabled(),
            "ISL_ENABLE_BRIDGECONN_STAGE4G": is_bridgeconn_stage4g_enabled(),
        },
        "metrics": {
            "speech_transcription_wer_prerecorded_wav": corpus_wer,
            "vocabulary_recognition_accuracy": round(vocab_recognized / len(EVALUATION_CONCEPTS), 4),
            "vocabulary_recognized_count": vocab_recognized,
            "vocabulary_total_count": len(EVALUATION_CONCEPTS),
            "unsupported_word_detection_accuracy": round(unsupported_detected_correctly / len(expected_unsupported), 4),
            "unsupported_detected_count": unsupported_detected_correctly,
            "unsupported_expected_count": len(expected_unsupported),
            "translation_concept_accuracy": round(translation_correct / len(EVALUATION_CONCEPTS), 4),
            "translation_correct_count": translation_correct,
            "motion_asset_retrieval_accuracy": round(motion_retrieved / len(EVALUATION_CONCEPTS), 4),
            "motion_retrieved_count": motion_retrieved,
            "e2e_text_to_motion_success_rate": round(e2e_text_success / len(EVALUATION_CONCEPTS), 4),
            "e2e_text_success_count": e2e_text_success,
            "e2e_wav_to_motion_success_rate": round(wav_e2e_success / len(WAV_FIXTURES), 4),
            "e2e_wav_success_count": wav_e2e_success,
            "e2e_wav_total_count": len(WAV_FIXTURES),
            "mean_translation_ms": round(sum(r["translation_ms"] for r in concept_results) / len(concept_results), 2),
            "mean_motion_retrieval_ms": round(sum(r["motion_retrieval_ms"] for r in concept_results) / len(concept_results), 2),
            "mean_asr_wav_ms": round(
                sum(r["asr_latency_ms"] for r in wav_results if "asr_latency_ms" in r) / max(1, len([r for r in wav_results if "asr_latency_ms" in r])),
                2,
            ),
        },
        "missing_concepts": [r["concept"] for r in concept_results if not r["in_runtime_vocab"]],
        "ambiguous_excluded_concepts": [r["concept"] for r in concept_results if r["in_runtime_vocab"] and not r["e2e_text_to_motion_success"]],
        "concept_results": concept_results,
        "wav_fixture_results": wav_results,
    }

    if write_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    out = run_baseline_evaluation(write_report=True)
    print(json.dumps(out["metrics"], indent=2))
