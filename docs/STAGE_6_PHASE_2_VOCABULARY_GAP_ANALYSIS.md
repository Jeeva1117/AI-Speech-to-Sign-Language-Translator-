# Stage 6 — Phase 2: Vocabulary Gap Analysis & Dataset Expansion Readiness

**Date:** 2026-12-31  
**Project:** `D:\ISL_Project_2026`  
**Branch:** `main` (previous commit: `d4e8606`)  
**Machine-Readable Report:** [reports/stage6_phase2_vocabulary_readiness.json](file:///D:/ISL_Project_2026/reports/stage6_phase2_vocabulary_readiness.json)  
**Analysis & Mic Logger Script:** [scripts/analyze_stage6_vocabulary_readiness.py](file:///D:/ISL_Project_2026/scripts/analyze_stage6_vocabulary_readiness.py)  
**Automated Tests:** [tests/test_stage6_phase2_readiness.py](file:///D:/ISL_Project_2026/tests/test_stage6_phase2_readiness.py)  
**Status:** COMPLETE (`expert_validated = False`; `physical_microphone_tested = False`)

---

## 1. Phase 1 Baseline Metric Audit

- **`translation_concept_accuracy = 100%` (`20/20`) vs `motion_asset_retrieval_accuracy = 70%` (`14/20`):**
  - `plan_isl_sequence` intentionally preserves OOV/unsupported single-word tokens inside `gloss_tokens` (e.g., `['line']`, `['medal']`, `['glass']`) while simultaneously recording them in `unsupported_words`.
  - Therefore, Phase 1 `translation_concept_accuracy` measured **gloss-token preservation**, NOT linguistic translation correctness or playable motion availability (`14/20`).
- **`vocabulary_recognition_accuracy = 75%` (`15/20`):** Counts concepts present in `INCLUDE` (`9`) or `BridgeConn_2B` (`6`, including `glass`).
- **`unsupported_word_detection_accuracy = 100%` (`6/6`):** Verifies the 5 missing concepts + `glass` are flagged in `unsupported_words` and do not play.
- **`e2e_wav_to_motion_success_rate = 100%` (`5/5`):** Covers only the 5 clean prerecorded SAPI5 WAV fixtures (`hello`, `good morning`, `thank you`, `you`, `hello and you`), all INCLUDE-backed.

---

## 2. Deep Dataset Search & Glass Ambiguity Findings

Searched **INCLUDE**, **BridgeConn_ISL** (all 7 tar shards + Stage 2B), **ISL-CSLTR**, **ISL500**, and **Unified Tahin Motion**:

| Concept | Exact Isolated Match | Related / Candidate Evidence | Readiness Classification |
|---|---|---|---|
| **LINE** | None (`0`) | None across INCLUDE, BridgeConn_ISL, ISL-CSLTR, ISL500 | **UNSUPPORTED** |
| **MEDAL** | None (`0`) | BridgeConn `award & reward (1)` (`shard_00007-train.tar/820.json`), `award & reward (2)` (`shard_00006-train.tar/44.json`) — compound near-synonym | **UNSUPPORTED** |
| **SAFETY** | None (`0`) | BridgeConn `safe` (`shard_00004-train.tar/2418.json`) — distinct adjective/homograph | **UNSUPPORTED** |
| **PHOTO** | None (`0` for `photo`) | INCLUDE `photograph` (`14` samples, `home`, `CC-BY-4.0`) and `camera` (`14` samples, `electronics`); unaliased in runtime | **NEEDS EXPERT REVIEW** |
| **CHARGER** | None (`0`) | BridgeConn `charge 1` (`shard_00002-train.tar/1748.json`), `charge 2` (`shard_00005-train.tar/2974.json`) — ambiguous numbered homographs | **UNSUPPORTED** |
| **GLASS** | BridgeConn `glass` (`1` clip, `115` frames, `3833 ms`) | `BC_shard_00003-train_2205.parquet` (`PASS_WITH_LIMITATIONS`, LH `37.0%`, RH `62.5%`); ISL-CSLTR sentence `"pour some more water into the glass"` (not isolated) | **NEEDS EXPERT REVIEW** |

### Glass Ambiguity Decision
- `glass` in English maps to distinct ISL concepts (**drinking vessel/tumbler**, **eyeglass/spectacles**, **glass material**).
- The single BridgeConn clip has limited hand visibility (`LH 37.0%`, `RH 62.5%`) and no sense tag.
- **Decision:** Keep `glass` excluded as `UNSUPPORTED_AMBIGUOUS`; never silently map `glass` to `CUP`.

---

## 3. Training Readiness Summary (All 20 Concepts)

- **READY FOR TRAINING:** `0` (all INCLUDE concepts lack signer IDs in Parquet metadata and have `expert_validated=False`; BridgeConn concepts have `n=1` sample).
- **NEEDS MORE DATA:** `14` (`9` INCLUDE concepts with `8–21` samples + unknown signer diversity; `5` BridgeConn concepts `Sorry`, `News`, `Plate`, `Cup`, `Floor` with `n=1` clip each).
- **NEEDS EXPERT REVIEW:** `2` (`Photo` via INCLUDE `photograph` 14-sample alias candidate; `Glass` ambiguity).
- **UNSUPPORTED:** `4` (`Line`, `Medal`, `Safety`, `Charger`).

---

## 4. Data Collection Specification (Insufficient Concepts)

For `LINE`, `MEDAL`, `SAFETY`, `PHOTO`, `CHARGER`, and sense-disambiguated `GLASS` (`drinking vessel` vs `material`):
- **Volume & Diversity:** ≥ 30 recordings per concept across ≥ 5 distinct signers.
- **Camera & Framing:** 1080p @ 30 FPS, front-facing upper-body framing (head to hips), neutral background, even lighting.
- **Hand Visibility:** ≥ 90% valid left/right hand landmarks during the active sign window; zero truncated fingers.
- **Annotation & Review:** Word-level gloss + sense tag + certified ISL linguist review before `expert_validated=True`.
- **Consent & Licensing:** Written participant consent; `CC BY 4.0` or `CC BY-SA 4.0` compatible; no automated collection or publishing of personal recordings.

---

## 5. Physical Microphone Evaluation Readiness (NOT YET EXECUTED)

Added `log_microphone_trial(...)` in [scripts/analyze_stage6_vocabulary_readiness.py](file:///D:/ISL_Project_2026/scripts/analyze_stage6_vocabulary_readiness.py) to record `reference_sentence`, `recognized_transcription`, `wer`, `processing_latency_ms`, `final_concept_sequence`, `motion_availability`, and `failure_reason` to `reports/microphone_trials.jsonl`. Physical microphone testing remains unexecuted until a human speaker performs live trials.

---

## 6. Regression Test Results

- **Stage 6 (Phase 1 + Phase 2) + Stage 5 (Phases 1–3) + Core Regression:** **`96 passed, 2 warnings in 91.70s`** (`test_stage6_phase2_readiness.py`: 3; `test_stage6_phase1_baseline.py`: 2; `test_stage5_deterministic_motion.py`: 28; `test_stage5_phase2_runtime_playback.py`: 10; `test_stage5_phase3_avatar_quality.py`: 18; `test_isl_translation_accuracy.py`, `test_api.py`, `test_regression.py`, `test_avatar_signing_space.py`: 35).
- **Full Repository Suite (`pytest -q`):** **`293 passed, 6 failed, 2 warnings in 279.72s`** (all 6 failures are the documented pre-existing Stage 4C grammar/pluralization mismatches in `test_mwe_clause_parsing.py`, `test_task14_context_grammar.py` x2, `test_task15_linguistic_quality.py`, `test_task33_classification_consistency.py`, and `test_task34_vocabulary_expansion.py`).
