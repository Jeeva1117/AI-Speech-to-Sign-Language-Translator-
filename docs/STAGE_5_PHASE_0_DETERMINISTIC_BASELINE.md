# Stage 5 — Phase 0: Deterministic Motion Baseline Audit

**Project:** `D:\ISL_Project_2026`  
**Audit Date:** 2026-12-30  
**Scope:** Read-only baseline audit of Stage 4G (`FOLLOW`, `PLAN`, `WATCH`), `isl_motion_service.py`, and `frontend/app.js` prior to Stage 5 implementation.

---

## 1. Code & State Audit (Tasks 1–10)

1. **Stage 4G Palm Continuity Guard ([isl_motion_service.py](file:///D:/ISL_Project_2026/backend/services/isl_motion_service.py)):**
   - `_apply_palm_continuity_guard` repairs invalid/near-zero `palm_normal` vectors, isolated 1-frame spikes (`>90°` when neighbors agree `<60°`), and cross-product sign flips (`>120°` with `<45°` finger change). Applied when `in_test_scope` or `is_bridgeconn_stage4g_enabled()` and `clean in _BRIDGECONN_STAGE4G_MAP`.
2. **Asset Index & Feature Flag (`get_bridgeconn_stage2b_index()`, `ISL_ENABLE_BRIDGECONN_STAGE4G`):**
   - `ISL_ENABLE_BRIDGECONN_STAGE4G` defaults to `"0"`. `_BRIDGECONN_STAGE4G_MAP` maps `"follow"`, `"plan"`, and `"watch"` to fixed filenames (`BC_shard_00001-train_1423.parquet`, `BC_shard_00003-train_2154.parquet`, `BC_shard_00003-train_2083.parquet`).
   - Asset selection is deterministic (fixed dict lookup; no filesystem-order non-determinism, no random selection, no mutable cross-request state).
3. **Avatar State Initialization, Reset & Interruption ([app.js](file:///D:/ISL_Project_2026/frontend/app.js)):**
   - `playDatasetSign()` creates a fresh per-invocation `wristState = { left: { prevTarget: null }, right: { prevTarget: null } }`, increments `++this._animToken`, and calls `this.resetPose(true)` when `!coarticulateFromPrev`.
   - `RealtimeEngine.load()` increments `_runToken`, sets `_stop = true`, calls `avatar.resetPose(false)` (`280ms` async transition), and schedules `_run()` after `30ms` via `_startTimer` (cancelling any stale `resetPose` tick via `++_animToken`).
   - **Observed Edge Case:** `RealtimeEngine.load()` uses a `30ms` `setTimeout` after `resetPose(false)`, whereas `interrupt()` uses `resetPose(true)` + `20ms`. Making `load()` cancel any active `playDatasetSign` synchronously with `resetPose(true)` (or explicit `await` cancellation) would eliminate the `30ms` async `resetPose(false)` window.
4. **Left/Right Hand Assignment:**
   - `_assign_hands_by_pose_wrists` maps detections to anatomical `left_hand` (`pose[15]`) and `right_hand` (`pose[16]`) consistently; Stage 4G signs show `lh_frames == total_frames` and `rh_frames == total_frames`.

---

## 2. Baseline Experiments (A–F)

*(Experiments A–E ran with `ISL_ENABLE_BRIDGECONN_STAGE4G=1` in read-only Python; Experiment F ran in Chrome at `http://127.0.0.1:8000/`.)*

| Experiment | Repetitions / Sequence | Unique Motion Signatures | Frames | Duration | Max Palm Δ (L, R) | Status |
|---|---|---|---:|---:|---|---|
| **A** | `20× ['follow', 'follow', 'follow']` (`60` calls) | `{'follow': 1}` (`07d8c175a129e18f`) | `67` | `2200 ms` | `(16.73°, 31.98°)` | **PASS** (`100%` deterministic) |
| **B** | `20× ['plan', 'plan', 'plan']` (`60` calls) | `{'plan': 1}` (`4af42ac415eccbe3`) | `94` | `3100 ms` | `(79.80°, 89.60°)` | **PASS** (`100%` deterministic) |
| **C** | `20× ['watch', 'watch', 'watch']` (`60` calls) | `{'watch': 1}` (`213587dac89b6de3`) | `55` | `1800 ms` | `(82.09°, 44.65°)` | **PASS** (`100%` deterministic) |
| **D** | `20× ['follow', 'plan', 'watch', 'follow']` (`80` calls) | `1` per gloss | `67 / 94 / 55` | `2200 / 3100 / 1800 ms` | Same as A–C | **PASS** (zero cross-sign leakage) |
| **E** | `20× ['follow', 'plan', 'follow']` (`60` calls) | `{'follow': 1, 'plan': 1}` | `67 / 94` | `2200 / 3100 ms` | Same as A–B | **PASS** (both `FOLLOW` outputs identical) |
| **F** | Chrome: interrupt `FOLLOW` → immediate `PLAN` | N/A (browser) | `67` (preempted) → `94` | N/A | N/A | **PASS** (`0` console/network errors, clean neutral reset) |

> **Honest Distinction:** Deterministic motion output and clean playback do **not** establish ISL linguistic accuracy; all signs remain `expert_validated = False` pending qualified ISL expert review.

---

## 3. Missing Validation & Recommended First Stage 5 Task
- **Missing Validation:** Live physical microphone speech-to-sign repeatability for `FOLLOW`, `PLAN`, `WATCH` (blocked by lack of automated physical mic input in headless/automated runs) and formal Deaf/ISL linguist review (`expert_validated = False`).
- **Recommended First Stage 5 Implementation Task:** Add a lightweight **deterministic playback & preemption unit/integration test** (plus synchronous `resetPose(true)` in `RealtimeEngine.load()` if needed, and automated API determinism assertions for `FOLLOW`, `PLAN`, `WATCH`, `PROJECT`, `CARE` under `pytest`) so motion determinism and queue-preemption regressions are caught automatically on every commit.
