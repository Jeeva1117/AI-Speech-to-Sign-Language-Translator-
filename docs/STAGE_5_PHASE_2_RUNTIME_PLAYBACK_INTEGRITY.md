# Stage 5 — Phase 2: Runtime Playback Integrity & Avatar Stability

**Date:** 2026-12-30  
**Project:** `D:\ISL_Project_2026`  
**Branch:** `main` (previous commit: `a5a4ad0`)  
**Status:** COMPLETE (`expert_validated = False` preserved; Stage 4F/4G flags restored to `0`)

---

## 1. Phase 1 Baseline Verification

- Inspected `git` branch (`main` at `a5a4ad0`) and `tests/test_stage5_deterministic_motion.py` (**28 tests**):
  - **27 runtime behavioural tests**: 20-run canonical SHA-256 signatures (`FOLLOW`, `PLAN`, `WATCH`, `PROJECT`, `CARE`), 10-run `get_bridgeconn_stage2b_index()` determinism, 4 interleaved sequence contamination checks, 5 anatomical hand/finger/palm-normal checks, 1 one-handed `_apply_palm_continuity_guard` isolation check, 1 INCLUDE/BridgeConn isolation check, and 10 negative/boundary checks.
  - **1 source-inspection-only test**: `test_frontend_realtime_engine_and_play_lifecycle_invariants` (regex-checks `frontend/app.js` without executing JS).
- All 28 Phase 1 tests were preserved unmodified.

---

## 2. Investigation of the Six Full-Suite Failures

Reproduced all 6 failures (`pytest -q tests\test_mwe_clause_parsing.py tests\test_task14_context_grammar.py tests\test_task15_linguistic_quality.py tests\test_task33_classification_consistency.py tests\test_task34_vocabulary_expansion.py` → `6 failed, 11 passed, 2 warnings in 22.76s`) and compared `backend/services/isl_grammar.py` across `git diff 1620f1e cdd15b6`:

1. **Conjunction `'and'` omission (4 tests):**
   - Commit `cdd15b6` (Stage 4C) introduced `elif wl == "and": rules.append("Omitted structural conjunction 'and' from sign tokens")`.
   - Affected tests still expecting `'and'` in `gloss_tokens`:
     - `tests/test_mwe_clause_parsing.py::TestMWEClauseParsing::test_machine_learning_does_not_split_on_and`
     - `tests/test_task14_context_grammar.py::test_task14_leave_and_listen_sov_ordering`
     - `tests/test_task14_context_grammar.py::test_task14_verb_series_not_reversed`
     - `tests/test_task15_linguistic_quality.py::test_task15_verb_series_with_stand_and_speak_preserved`
2. **Plural-to-singular normalization (2 tests):**
   - Commit `cdd15b6` (Stage 4C) introduced deterministic regular plural-to-singular normalization, mapping `'fruits'` → `'fruit'`.
   - Affected tests still asserting `'fruits' in unsupported_words` (actual output `'fruit'`):
     - `tests/test_task33_classification_consistency.py::test_task33_unsupported_and_ambiguous_glass_excluded`
     - `tests/test_task34_vocabulary_expansion.py::test_task34_retargeting_issue_concepts_not_registered`

Per Phase 2 scope, Stage 4C grammar behaviour was not modified.

---

## 3. Root Cause Found & Fix Applied (`frontend/app.js`)

### Root Cause: Async-Fetch Preemption Race in `_playLandmarkSign`
- **Symptom:** `_playLandmarkSign` in `frontend/app.js` checked `this._animToken !== myToken` inside `tick()`, **after** `await fetch(path)` completed and **after** calling `this.resetPose(true)` and incrementing `++this._animToken`.
- **Reproduction:** If `stop()`, `pause()`, `load()`, or `interrupt()` was called while `await fetch(path)` was still in flight (e.g., a slow backend Parquet load followed by a cached `interrupt()` sign), the stale `_playLandmarkSign` resolved after `fetch()`, did not check whether `this._animToken` had changed during the `await`, and started playing the superseded sign.
- **Fix:** Captured `const entryAnimToken = this._animToken;` at entry to `_playLandmarkSign` and added `if (this._animToken !== entryAnimToken) return 'preempted';` immediately after the `fetch` loop before `resetPose(true)` or starting `tick()`.
- **Note on `RealtimeEngine.load()` 30ms timer:** `_clearPendingStart()` + `_runToken++` already prevents stale `load()`/`interrupt()`/`replay()` timers from firing; no race was observed in `RealtimeEngine.load()` once `_playLandmarkSign` guarded `await fetch()`.

### Before / After
- **Before:** Stale in-flight `fetch()` in `_playLandmarkSign` could bypass `_animToken` preemption and start zombie playback after `interrupt()`/`stop()`.
- **After:** Stale in-flight `fetch()` returns `'preempted'` immediately when `this._animToken !== entryAnimToken`, verified by `test_runtime_async_fetch_preemption_prevents_stale_zombie_playback`.

---

## 4. Automated Phase 2 Test Coverage & Results

Added [tests/test_stage5_phase2_runtime_playback.py](file:///D:/ISL_Project_2026/tests/test_stage5_phase2_runtime_playback.py) (**10 tests**):
- **5 real Node.js (`v24.20.0`) runtime tests** executing `RealtimeEngine` extracted from `frontend/app.js`:
  - `FOLLOW → PLAN → WATCH` sequential completion & neutral restoration
  - `FOLLOW → interrupt → PLAN` and `PLAN → interrupt → WATCH`
  - Rapid repeated `FOLLOW` x3 and rapid 5-sign burst (`FOLLOW, PLAN, WATCH, PROJECT, CARE`)
  - `stop()` during active playback + `replay()` after interruption
  - Async-fetch preemption regression (`FOLLOW` 80ms fetch interrupted at 45ms by `PLAN` 5ms fetch)
- **5 FastAPI `TestClient` checks** on `/api/isl/sign-motion/{gloss}` for `FOLLOW`, `PLAN`, `WATCH`, `PROJECT`, `CARE` (`200 OK`, deterministic frames, `expert_validated=False`).

### Test Runs
- **Phase 2 (`tests/test_stage5_phase2_runtime_playback.py`):** `10 passed, 2 warnings in 39.91s`
- **Combined (Phase 2 + Phase 1 + core regression):** `73 passed, 2 warnings in 105.97s`
- **Full Repository Suite (`pytest -q`):** `270 passed, 6 failed, 2 warnings in 535.93s` (the 6 failures are the documented pre-existing Stage 4C grammar/pluralization tests).

---

## 5. Chrome Browser Validation & Avatar Stability (`http://127.0.0.1:8000/`)

Executed in Chrome (cache disabled, temporary Stage 4F/4G flags `1`, restored to `0` afterwards):
- **Rig & Hand/Finger Mapping:** 74 bones mapped (`Tahin 3D Avatar Ready! ✨`, `AnalyticIK` active); `LeftShoulder_012 → LeftArm_013 → LeftForeArm_014 → LeftHand_017` and `RightShoulder_038 → RightArm_039 → RightForeArm_040 → RightHand_043`; 20 finger bones per hand (`thumb:4, index:4, middle:4, ring:4, pinky:4` on both sides).
- **8/8 Runtime Scenarios PASS:**
  1. `FOLLOW → PLAN → WATCH` (`1/3` → `2/3` → `3/3` → `Completed`)
  2. `FOLLOW → interrupt → PLAN`
  3. `PLAN → interrupt → WATCH`
  4. Rapid repeated `FOLLOW` x3
  5. Rapid 5-sign burst (`FOLLOW, PLAN, WATCH, PROJECT, CARE`)
  6. `Stop` during active animation (`Stopped / Cancelled`, `Ready`, `0/3`, neutral restored, no residual movement)
  7. `Replay` after interruption (`1/3` → `3/3` `Completed`)
  8. Playback completion followed by symmetric neutral-pose restoration
- **Stability:** Smooth finger curl/splay, continuous wrist orientation, no sudden hand flipping or unexpected arm displacement.
- **Console & Network:** `0` console errors, `0` console warnings, `0` failed network requests (`42/42` HTTP `200`).
- **Evidence:** Active playback, interruption transition, post-`Stop` neutral pose, and post-`Completed` neutral pose screenshots + session recording captured in browser validation artifacts.

---

## 6. Remaining Limitations

- `expert_validated` remains `False` for all signs; this phase validates runtime playback integrity and avatar stability rather than linguistic expert approval.
- The 6 pre-existing Stage 4C grammar/pluralization test mismatches remain unresolved by design until Stage 4C tests or grammar rules are reconciled.
- Pre-existing unrelated modified/untracked files in the working tree were left untouched and excluded from the Phase 2 commit.
