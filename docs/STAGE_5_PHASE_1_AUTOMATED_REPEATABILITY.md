# Stage 5 — Phase 1: Automated Deterministic Motion Signature & Queue Preemption

**Date:** 2026-12-30  
**Project:** `D:\ISL_Project_2026`  
**Branch:** `main` (previous verified commit: `cdd15b6`)  
**Status:** COMPLETE (`expert_validated = False` preserved; production code unmodified)

---

## 1. Objective

Convert the Stage 5 Phase 0 repeatability, sequence-isolation, hand-assignment, negative-handling, and queue-preemption guarantees into permanent automated regression tests in [tests/test_stage5_deterministic_motion.py](file:///D:/ISL_Project_2026/tests/test_stage5_deterministic_motion.py), without modifying production avatar or motion-service code.

---

## 2. Automated Test Coverage Added

File: `tests/test_stage5_deterministic_motion.py` (**28 tests**)

1. **20-Run Deterministic Motion Signatures (5 parameterized tests + 1 index determinism test)**
   - Signs covered: `FOLLOW`, `PLAN`, `WATCH`, `PROJECT`, `CARE` (under `ISL_ENABLE_BRIDGECONN_PROJECT_CARE=1` and `ISL_ENABLE_BRIDGECONN_STAGE4G=1` via `monkeypatch`).
   - Each sign is retrieved 20 consecutive times via `get_isl_motion_sequence(gloss)` and hashed with canonical SHA-256 over `json.dumps(seq["frames"], sort_keys=True, separators=(",", ":"), allow_nan=False)`.
   - Verifies 1 unique SHA-256 signature, identical `total_frames`, `duration_ms`, `source_sample`, `requires_both_hands`, and `expert_validated is False` across all 20 repetitions.
   - Verifies `get_bridgeconn_stage2b_index()` resolves identical paths across 10 consecutive calls.

2. **Sequence Contamination Tests (4 parameterized tests)**
   - Interleaved sequences tested against standalone baseline signatures:
     - `FOLLOW → PLAN → FOLLOW`
     - `PLAN → WATCH → PLAN`
     - `WATCH → FOLLOW → WATCH`
     - `FOLLOW → PLAN → WATCH → PROJECT → CARE`
   - Confirms zero cross-sign state contamination.

3. **Hand Assignment & Palm Continuity Guard Tests (7 tests)**
   - Parameterized anatomical check across `FOLLOW`, `PLAN`, `WATCH`, `PROJECT`, `CARE`: verifies `has_left_hand` / `has_right_hand` presence, 5-finger `mcp_curls` and `pip_curls` (`thumb`, `index`, `middle`, `ring`, `pinky`) with finite floats, finite `palm_normal` vectors, and distinct left/right retargeting targets when both hands are active.
   - One-handed `_apply_palm_continuity_guard` test confirms missing opposite hand (`has_left_hand=False`) is never populated or contaminated from the active hand.
   - Cross-dataset isolation test confirms alternating `HELLO` (INCLUDE) and `FOLLOW` (BridgeConn) preserves exact baseline signatures.

4. **Negative & Boundary Tests (10 tests)**
   - Unknown/empty inputs (`NONEXISTENT_SIGN_XYZ_999`, `""`, `"   "`, `UNKNOWN_CONCEPT_404`) return `None` from `get_isl_motion_sequence` and remain `unsupported` in `plan_isl_sequence` with `playable_gloss_tokens == []`.
   - Disabled feature flags (`ISL_ENABLE_BRIDGECONN_PROJECT_CARE=0`, `ISL_ENABLE_BRIDGECONN_STAGE4G=0`) exclude `FOLLOW`, `PLAN`, `WATCH`, `PROJECT`, `CARE` from `get_bridgeconn_stage2b_index()` and return `None` from `get_isl_motion_sequence`.
   - `_apply_palm_continuity_guard` safely handles `[]`, malformed frame dicts, and repairs zero-norm `palm_normal` vectors from the previous valid frame when `len(frames) >= 3`.

5. **Frontend Queue & Interruption Lifecycle Regression Check (1 test)**
   - Verifies `frontend/app.js` preserves `playDatasetSign` (`++this._animToken`, fresh `wristState`, `resetPose(true)` when `!coarticulateFromPrev`) and `RealtimeEngine` preemption invariants (`_runToken++`, `_clearPendingStart()`, `load`, `interrupt`, `append`, `pause`, `replay`, `stop`).

---

## 3. Test Execution Results

### Targeted Stage 5 + Core Regression Run
Command:
```powershell
pytest -q tests\test_stage5_deterministic_motion.py tests\test_isl_translation_accuracy.py tests\test_api.py tests\test_regression.py tests\test_avatar_signing_space.py
```
Result: **`63 passed, 2 warnings in 61.92s`** (28 new Stage 5 tests + 35 core regression tests).

### Full Repository Suite Run
Command:
```powershell
pytest -q
```
Result: **`260 passed, 6 failed, 2 warnings in 340.49s`**.
- The 6 failures are all pre-existing Stage 4C grammar/pluralization assertions unrelated to Stage 5 motion repeatability:
  - `tests/test_mwe_clause_parsing.py::TestMWEClauseParsing::test_machine_learning_does_not_split_on_and`
  - `tests/test_task14_context_grammar.py::test_task14_leave_and_listen_sov_ordering`
  - `tests/test_task14_context_grammar.py::test_task14_verb_series_not_reversed`
  - `tests/test_task15_linguistic_quality.py::test_task15_verb_series_with_stand_and_speak_preserved`
  - `tests/test_task33_classification_consistency.py::test_task33_unsupported_and_ambiguous_glass_excluded`
  - `tests/test_task34_vocabulary_expansion.py::test_task34_retargeting_issue_concepts_not_registered`

---

## 4. Chrome Browser Rapid Interruption Validation

- **Target:** `http://127.0.0.1:8000/` (temporary run with `ISL_ENABLE_BRIDGECONN_PROJECT_CARE=1` and `ISL_ENABLE_BRIDGECONN_STAGE4G=1`, then restored to `0` afterwards).
- **Sequence:** Rapidly submitted `follow` → `plan` → `watch` (~400ms intervals).
- **Observed Behavior:**
  - `follow` was superseded before starting engine playback.
  - `plan` started (`GET /api/isl/sign-motion/plan [200]`) and was cleanly preempted by `watch` (`GET /api/isl/sign-motion/watch [200]`).
  - `watch` completed cleanly (`✅ Verified ISL sign played: 'watch'`, `1 / 1`) with no overlapping or frozen limbs from `follow` or `plan`, and returned to neutral posture.
- **Network / Console Errors:** `0` failed HTTP requests (`39/39` `200 OK`); `0` console errors during or after the interruption sequence (`2` initial WebSocket boot retries before connection).

---

## 5. Limitations & Notes

- `expert_validated` remains `False` for all BridgeConn and INCLUDE signs; these tests verify deterministic repeatability, schema/hand integrity, and preemption behavior rather than linguistic sign accuracy.
- Production runtime flags remain `ISL_ENABLE_BRIDGECONN_PROJECT_CARE=0` and `ISL_ENABLE_BRIDGECONN_STAGE4G=0` by default.
