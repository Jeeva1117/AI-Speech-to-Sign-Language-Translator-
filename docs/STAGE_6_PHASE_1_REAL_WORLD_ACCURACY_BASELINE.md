# Stage 6 — Phase 1: Real-World Accuracy Baseline & Evaluation Framework

**Date:** 2026-12-31  
**Project:** `D:\ISL_Project_2026`  
**Branch:** `main` (previous commit: `1133ddd`)  
**Machine-Readable Report:** [reports/stage6_phase1_accuracy_baseline.json](file:///D:/ISL_Project_2026/reports/stage6_phase1_accuracy_baseline.json)  
**Evaluation Script:** [scripts/evaluate_stage6_baseline.py](file:///D:/ISL_Project_2026/scripts/evaluate_stage6_baseline.py)  
**Automated Tests:** [tests/test_stage6_phase1_baseline.py](file:///D:/ISL_Project_2026/tests/test_stage6_phase1_baseline.py)  
**Status:** COMPLETE (`expert_validated = False`; `physical_microphone_tested = False`)

---

## 1. Pipeline Audit Findings

Full path audited: `Audio → Whisper ASR → TrueText Normalization → Vocabulary Recognition → English-to-ISL Translation → Motion Retrieval → Avatar Playback`.

| Stage | Implementation | Observed Failure / Risk Mode |
|---|---|---|
| **Audio Capture** | `frontend/app.js` (`getUserMedia`, 16 kHz `AudioContext`, `ScriptProcessorNode`, PCM upload to `/v3/process-audio`) | Browser mic permission denial/timeout, background noise, or WebSocket boot delay; mitigated with 6s timeout and file-upload fallback. |
| **Speech Recognition (ASR)** | Whisper ASR (`backend/v3/audio_routes.py`) | `0.0` WER on 5 clean prerecorded SAPI5 WAV fixtures (`mean 1646.32 ms`); real noisy/accented speech not yet measured. |
| **Text Normalization** | `backend/services/truetext_service.py` | Cleanly preserves multi-word expressions (`Good morning`, `Thank you`, `How are you`) and maps `TV` → `television`. |
| **Vocabulary & Translation** | `backend/services/isl_grammar.py` (`plan_isl_sequence`) | 5/20 everyday concepts (`Line`, `Medal`, `Safety`, `Photo`, `Charger`) have no runtime motion asset and are flagged in `unsupported_words`; `Glass` is intentionally held back as `UNSUPPORTED_AMBIGUOUS`; 6 pre-existing Stage 4C grammar/pluralization test mismatches (`and` omission, `fruits`→`fruit`). |
| **Motion Retrieval** | `backend/services/isl_motion_service.py` (`get_isl_motion_sequence`) | `get_isl_motion_sequence` expects normalized keys (`goodmorning`, `thankyou`, `howareyou`, `television`) — `plan_isl_sequence` supplies these, whereas raw spaced strings (`"Good morning"`) passed directly to `get_isl_motion_sequence` return `None`. |
| **Avatar Playback** | `frontend/app.js` (`RealtimeEngine`, `TahinAvatar`, `TahinHandPoseController`) | Deterministic playback, async-fetch preemption, and neutral-pose restoration verified in Stage 5; Tahin GLTF has 0 facial morph targets (NMMs are HUD-only). |

---

## 2. Evaluation Vocabulary & Dataset Coverage (20 Concepts)

| Concept | Category | Target Gloss | INCLUDE Samples | BridgeConn 2B | Runtime Playable | Status / Notes |
|---|---|---|---|---|---|---|
| **Hello** | Existing | `hello` | 21 | 0 | Yes (`27` frames) | `verified_isl_include` (`INCLUDE`, CC-BY-4.0) |
| **Good morning** | Existing | `goodmorning` | 21 | 0 | Yes (`36` frames) | `verified_isl_include` |
| **Thank you** | Existing | `thankyou` | 21 | 0 | Yes (`32` frames) | `verified_isl_include` |
| **How are you** | Existing | `howareyou` | 21 | 0 | Yes (`47` frames) | `verified_isl_include` |
| **Sorry** | Everyday | `sorry` | 0 | 1 | Yes (`71` frames) | `bridgeconn_isl_unreviewed` (CC BY-SA 4.0) |
| **Line** | Everyday | `line` | 0 | 0 | **No** | Missing (`unsupported_words: ['line']`) |
| **News** | Everyday | `news` | 0 | 1 | Yes (`99` frames) | `bridgeconn_isl_unreviewed` |
| **Plate** | Everyday | `plate` | 0 | 1 | Yes (`88` frames) | `bridgeconn_isl_unreviewed` |
| **Glass** | Everyday | `glass` | 0 | 1 | **Excluded** (`115` frames raw) | `UNSUPPORTED_AMBIGUOUS` in `plan_isl_sequence` |
| **Cup** | Everyday | `cup` | 0 | 1 | Yes (`93` frames) | `bridgeconn_isl_unreviewed` |
| **Box** | Everyday | `box` | 14 | 0 | Yes (`65` frames) | `verified_isl_include` |
| **TV** | Everyday | `television` | 14 | 0 | Yes (`37` frames) | `verified_isl_include` (via `tv` → `television`) |
| **Medal** | Everyday | `medal` | 0 | 0 | **No** | Missing (`unsupported_words: ['medal']`) |
| **Safety** | Everyday | `safety` | 0 | 0 | **No** | Missing (`unsupported_words: ['safety']`) |
| **Photo** | Everyday | `photo` | 0 | 0 | **No** | Missing (`unsupported_words: ['photo']`) |
| **Window** | Everyday | `window` | 14 | 0 | Yes (`64` frames) | `verified_isl_include` |
| **Charger** | Everyday | `charger` | 0 | 0 | **No** | Missing (`unsupported_words: ['charger']`) |
| **Light** | Everyday | `light` | 8 | 0 | Yes (`32` frames) | `verified_isl_include` |
| **Fan** | Everyday | `fan` | 15 | 0 | Yes (`41` frames) | `verified_isl_include` |
| **Floor** | Everyday | `floor` | 0 | 1 | Yes (`86` frames) | `bridgeconn_isl_unreviewed` |

### Local Dataset Summary
- **INCLUDE (`D:\ISL_Project_2026\data\include_landmarks_kaggle`):** 262 runtime classes; 8–21 samples per evaluated concept; Holistic Parquet landmarks; **signer diversity unknown** (no signer IDs in Parquet metadata); usable for isolated-sign training (`CC-BY-4.0`).
- **BridgeConn_ISL (`D:\ISL_Research_2026\datasets\bridgeconn_isl`):** 219 default Stage 2B runtime concepts (`1` extracted clip per concept); **signer diversity unknown**; `CC BY-SA 4.0`; suitable for isolated playback (`expert_validated=False`), insufficient per-class sample count (`n=1`) for standalone classifier training.
- **ISL-CSLTR (`D:\ISL_Research_2026\datasets\isl_csltr`):** Continuous sentence corpus (687 videos / 101 sentence entries), not isolated word classes for these 20 concepts.
- **ISL500 (`D:\ISL_Research_2026\datasets\isl500`):** 69,507 rows in `PersonDependentTrain.csv`; external research corpus, not integrated into runtime motion retrieval.
- **Unified Tahin Motion (`D:\ISL_Project_2026\data\unified_tahin_motion_v1`):** Contains `canonical_loader.py`, `manifest.json`, and `motions/` helper schema.

---

## 3. Baseline Accuracy Metrics (Strictly Separate)

From `reports/stage6_phase1_accuracy_baseline.json` (default flags `0`):
1. **Speech Transcription WER (5 prerecorded WAV fixtures):** **`0.0`** (`0` edits / `7` reference words)
2. **Vocabulary Recognition Accuracy (20 concepts):** **`75.0%` (`15/20`)**
3. **Unsupported-Word Detection Accuracy (5 missing + `Glass`):** **`100.0%` (`6/6`)**
4. **Translation Concept Accuracy (20 concepts):** **`100.0%` (`20/20`)**
5. **Motion Asset Retrieval Accuracy (20 concepts, excluding `Glass`):** **`70.0%` (`14/20`)**
6. **End-to-End Pipeline Success Rate:**
   - **Text-to-Motion (20 concepts):** **`70.0%` (`14/20`)**
   - **WAV-to-Motion (5 prerecorded fixtures):** **`100.0%` (`5/5`)**
7. **Mean Latency:**
   - Translation: **`2.67 ms`**
   - Motion Retrieval: **`65.97 ms`**
   - Prerecorded WAV ASR (`/v3/process-audio`): **`1646.32 ms`**

---

## 4. Physical Microphone Evaluation Procedure (Prepared — NOT YET EXECUTED)

1. Open `http://127.0.0.1:8000/` in Chrome and grant microphone permission (`16 kHz` `AudioContext`, `echoCancellation=true`, `noiseSuppression=true`, `autoGainControl=false`).
2. Test each condition across **3 repeated trials** per utterance and record transcript, WER, gloss output, and avatar completion:
   - **Quiet environment, normal speaking speed:** `"Hello"`, `"Good morning"`, `"Thank you"`, `"How are you"`, `"Sorry, I need a cup of water"`.
   - **Speaking speed variation (slow vs fast):** `"Please open the window and turn on the light"`.
   - **Short vs long multi-clause sentences:** `"Box"` vs `"Good morning, please put the cup and plate on the floor near the window"`.
   - **Unsupported-word handling via mic:** `"Where is my phone charger?"`, `"I won a medal"`.
   - **Noisy environment (ambient fan/room noise):** Repeat the 4 core greetings and record Whisper WER degradation and VAD segmentation behavior.
3. Do not mark `physical_microphone_tested = true` until a human speaker executes all conditions live.

---

## 5. Regression Validation Results

- **Stage 6 + Stage 5 Phases 1–3 + Core Regression:** **`93 passed, 2 warnings in 41.25s`** (`test_stage6_phase1_baseline.py`: 2; `test_stage5_deterministic_motion.py`: 28; `test_stage5_phase2_runtime_playback.py`: 10; `test_stage5_phase3_avatar_quality.py`: 18; `test_isl_translation_accuracy.py`, `test_api.py`, `test_regression.py`, `test_avatar_signing_space.py`: 35).
- **Full Repository Suite (`pytest -q`):** **`290 passed, 6 failed, 2 warnings`** (all 6 failures are the documented pre-existing Stage 4C grammar/pluralization mismatches in `test_mwe_clause_parsing.py`, `test_task14_context_grammar.py` x2, `test_task15_linguistic_quality.py`, `test_task33_classification_consistency.py`, and `test_task34_vocabulary_expansion.py`).
