"""
Stage 6 Phase 2: Vocabulary Gap Analysis, Dataset Expansion Readiness,
Glass Ambiguity Audit, and Physical Microphone Trial Logger.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_service import (
    get_bridgeconn_stage2b_index,
    get_isl_motion_sequence,
    get_isl_word_index,
)
from scripts.evaluate_stage6_baseline import EVALUATION_CONCEPTS, compute_wer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
READINESS_REPORT_PATH = PROJECT_ROOT / "reports" / "stage6_phase2_vocabulary_readiness.json"
DEFAULT_MIC_LOG_PATH = PROJECT_ROOT / "reports" / "microphone_trials.jsonl"

# Verified deep-search evidence from INCLUDE, BridgeConn_ISL (7 tar shards + Stage 2B),
# ISL-CSLTR, ISL500, and Unified Tahin Motion.
DEEP_SEARCH_EVIDENCE: Dict[str, Dict[str, Any]] = {
    "line": {
        "exact_matches": {},
        "related_candidates": [],
        "classification": "UNSUPPORTED",
        "rationale": "No isolated or equivalent sign found in INCLUDE, BridgeConn_ISL, ISL-CSLTR, or ISL500.",
    },
    "medal": {
        "exact_matches": {},
        "related_candidates": [
            {"dataset": "BridgeConn_ISL", "label": "award & reward (1)", "source": "shard_00007-train.tar/820.json"},
            {"dataset": "BridgeConn_ISL", "label": "award & reward (2)", "source": "shard_00006-train.tar/44.json"},
        ],
        "classification": "UNSUPPORTED",
        "rationale": "No exact 'medal' sign; BridgeConn contains compound 'award & reward' clips requiring expert semantic review.",
    },
    "safety": {
        "exact_matches": {},
        "related_candidates": [
            {"dataset": "BridgeConn_ISL", "label": "safe", "source": "shard_00004-train.tar/2418.json"},
        ],
        "classification": "UNSUPPORTED",
        "rationale": "No exact 'safety' sign; single BridgeConn 'safe' clip is a distinct adjective/homograph.",
    },
    "photo": {
        "exact_matches": {},
        "related_candidates": [
            {"dataset": "INCLUDE", "label": "photograph", "samples": 14, "category": "home", "license": "CC-BY-4.0"},
            {"dataset": "INCLUDE", "label": "camera", "samples": 14, "category": "electronics", "license": "CC-BY-4.0"},
        ],
        "classification": "NEEDS EXPERT REVIEW",
        "rationale": "Runtime token 'photo' is unmapped, but INCLUDE contains 14 isolated 'photograph' samples (unknown signer diversity) needing expert alias review.",
    },
    "charger": {
        "exact_matches": {},
        "related_candidates": [
            {"dataset": "BridgeConn_ISL", "label": "charge 1", "source": "shard_00002-train.tar/1748.json"},
            {"dataset": "BridgeConn_ISL", "label": "charge 2", "source": "shard_00005-train.tar/2974.json"},
        ],
        "classification": "UNSUPPORTED",
        "rationale": "No exact 'charger' sign; BridgeConn 'charge 1'/'charge 2' are ambiguous numbered homographs.",
    },
    "glass": {
        "exact_matches": {"BridgeConn_ISL": 1},
        "related_candidates": [
            {"dataset": "BridgeConn_ISL", "label": "glass", "source": "BC_shard_00003-train_2205.parquet", "frames": 115},
            {"dataset": "ISL-CSLTR", "label": "pour some more water into the glass (continuous sentence)", "samples": 1},
        ],
        "classification": "NEEDS EXPERT REVIEW",
        "rationale": "Single BridgeConn clip has ambiguous English gloss (drinking vessel vs spectacles/material) and limited hand detection (LH 37.0%, RH 62.5%); held out as UNSUPPORTED_AMBIGUOUS and never mapped to CUP.",
    },
}


def build_readiness_report(write_report: bool = True) -> Dict[str, Any]:
    inc_index = get_isl_word_index()
    bc_index = get_bridgeconn_stage2b_index()

    concept_readiness: List[Dict[str, Any]] = []
    counts_by_class: Dict[str, int] = {
        "READY FOR TRAINING": 0,
        "NEEDS MORE DATA": 0,
        "NEEDS EXPERT REVIEW": 0,
        "UNSUPPORTED": 0,
    }

    for item in EVALUATION_CONCEPTS:
        concept = item["concept"]
        gloss = item["expected_gloss"]
        key_low = concept.lower().replace(" ", "")

        inc_samples = len(inc_index.get(gloss, [])) if gloss in inc_index else 0
        bc_samples = 1 if gloss in bc_index else 0
        seq = get_isl_motion_sequence(gloss)

        if key_low in DEEP_SEARCH_EVIDENCE:
            ev = DEEP_SEARCH_EVIDENCE[key_low]
            readiness = ev["classification"]
            rationale = ev["rationale"]
            related = ev["related_candidates"]
        elif inc_samples >= 8 and seq is not None:
            readiness = "NEEDS MORE DATA"
            rationale = (
                f"Playable INCLUDE motion ({inc_samples} samples, {seq['total_frames']} frames), "
                "but signer IDs are unavailable in Parquet metadata and expert_validated=False."
            )
            related = []
        elif bc_samples == 1 and seq is not None:
            readiness = "NEEDS MORE DATA"
            rationale = (
                f"Single BridgeConn_ISL Stage 2B clip ({seq['total_frames']} frames, CC BY-SA 4.0); "
                "insufficient sample count (n=1) for training and expert_validated=False."
            )
            related = []
        else:
            readiness = "UNSUPPORTED"
            rationale = "No verified dataset evidence."
            related = []

        counts_by_class[readiness] += 1
        concept_readiness.append(
            {
                "concept": concept,
                "category": item["category"],
                "target_gloss": gloss,
                "readiness": readiness,
                "include_samples": inc_samples,
                "bridgeconn_2b_samples": bc_samples,
                "frames": seq["total_frames"] if seq else 0,
                "license": seq["license"] if seq else None,
                "signer_diversity": "Unknown (signer IDs unavailable in dataset metadata)",
                "expert_validated": False,
                "related_candidates": related,
                "rationale": rationale,
            }
        )

    report: Dict[str, Any] = {
        "stage": "Stage 6 Phase 2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "expert_validated": False,
        "physical_microphone_tested": False,
        "phase1_metric_audit": {
            "why_translation_100_while_motion_70": (
                "plan_isl_sequence preserves OOV/unsupported single-word tokens in gloss_tokens "
                "(e.g. ['line'], ['medal']) while simultaneously listing them in unsupported_words. "
                "Phase 1 translation_concept_accuracy checked gloss-token preservation (20/20 = 100%), "
                "whereas motion_asset_retrieval_accuracy excluded unsupported/ambiguous concepts (14/20 = 70%)."
            ),
        },
        "readiness_summary": counts_by_class,
        "glass_ambiguity_investigation": {
            "runtime_status": "UNSUPPORTED_AMBIGUOUS",
            "bridgeconn_sample": "BC_shard_00003-train_2205.parquet",
            "frames": 115,
            "duration_ms": 3833,
            "hand_detection": {"left_hand_pct": 37.0, "right_hand_pct": 62.5},
            "meanings": ["drinking vessel (tumbler)", "eyeglass / spectacles", "glass material"],
            "silently_mapped_to_cup": False,
            "decision": "Keep unsupported / needs expert review until sense-disambiguated isolated recordings exist.",
        },
        "data_collection_plan": {
            "target_concepts": ["LINE", "MEDAL", "SAFETY", "PHOTO", "CHARGER", "GLASS (drinking vessel)", "GLASS (material)"],
            "min_samples_per_concept": 30,
            "min_signers_per_concept": 5,
            "camera_spec": "1080p @ 30 FPS, front-facing upper-body framing (head to hips), neutral background, even lighting",
            "hand_visibility_threshold": ">= 90% valid left/right hand landmarks during active sign window",
            "annotation_and_review": "Word-level gloss + sense tag + certified ISL linguist review before expert_validated=True",
            "consent_and_license": "Written participant consent required; CC BY 4.0 or CC BY-SA 4.0 compatible; no auto-publishing.",
        },
        "concept_readiness": concept_readiness,
    }

    if write_report:
        READINESS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        READINESS_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def log_microphone_trial(
    *,
    reference_sentence: str,
    recognized_transcription: str,
    processing_latency_ms: float,
    failure_reason: Optional[str] = None,
    log_path: Path = DEFAULT_MIC_LOG_PATH,
) -> Dict[str, Any]:
    """
    Record a single physical microphone trial with WER, concept sequence,
    motion availability, latency, and failure reason.
    """
    inc_index = get_isl_word_index()
    wer, edits, ref_words = compute_wer(reference_sentence, recognized_transcription)
    plan = plan_isl_sequence(recognized_transcription, inc_index, fingerspell_oov=False) if recognized_transcription.strip() else {
        "gloss_tokens": [],
        "unsupported_words": [],
    }
    gloss_tokens = plan.get("gloss_tokens", [])
    unsupported = set(plan.get("unsupported_words", []))

    motion_availability = {
        tok: (tok not in unsupported and get_isl_motion_sequence(tok) is not None)
        for tok in gloss_tokens
    }

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "physical_microphone_tested": True,
        "expert_validated": False,
        "reference_sentence": reference_sentence,
        "recognized_transcription": recognized_transcription,
        "wer": wer,
        "edits": edits,
        "ref_words": ref_words,
        "processing_latency_ms": round(float(processing_latency_ms), 2),
        "final_concept_sequence": gloss_tokens,
        "unsupported_words": sorted(unsupported),
        "motion_availability": motion_availability,
        "failure_reason": failure_reason,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


if __name__ == "__main__":
    out = build_readiness_report(write_report=True)
    print(json.dumps(out["readiness_summary"], indent=2))
