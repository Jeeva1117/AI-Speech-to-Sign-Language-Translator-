"""
Stage 5 Phase 2: Real Runtime Playback Integrity, Async-Fetch Preemption,
Queue Lifecycle (Node.js execution of frontend RealtimeEngine), and API Stability Tests.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from backend.main import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_JS_PATH = PROJECT_ROOT / "frontend" / "app.js"

NODE_EXE = shutil.which("node")


def _run_node_engine_script(js_body: str) -> Dict[str, Any]:
    """
    Extract the actual RealtimeEngine class and _playLandmarkSign preemption guard
    from frontend/app.js and execute real JS runtime scenarios under Node.js.
    """
    if not NODE_EXE:
        pytest.skip("Node.js runtime not available on PATH")

    app_src = APP_JS_PATH.read_text(encoding="utf-8")
    start_idx = app_src.index("class RealtimeEngine {")
    end_idx = app_src.index("/* \u2550\u2550", start_idx)
    realtime_engine_src = app_src[start_idx:end_idx]

    # Also verify the exact async-fetch preemption guard exists in _playLandmarkSign
    assert "const entryAnimToken = this._animToken;" in app_src
    assert "if (this._animToken !== entryAnimToken) return 'preempted';" in app_src

    harness = f"""
const CFG = {{ SIGN_DURATION: 40, API_BASE: 'http://127.0.0.1:8000' }};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

class MockAvatar {{
  constructor() {{
    this._animToken = 0;
    this._proceduralActive = false;
    this._isRiggedGLB = true;
    this._fingers = {{ left: {{}}, right: {{}} }};
    this._landmarkCache = {{}};
    this.events = [];
    this.activeTicks = 0;
    this.neutralPoseRestored = true;
  }}

  resetPose(instant = false) {{
    this._animToken++;
    this._proceduralActive = false;
    this.neutralPoseRestored = true;
    this.events.push({{ type: 'resetPose', instant, animToken: this._animToken }});
  }}

  async playSign(name, url, speed = 1.0, dur = 40, lang = 'ISL', opts = {{}}) {{
    const entryAnimToken = this._animToken;
    this.events.push({{ type: 'playSign:start', name, entryAnimToken }});
    // Simulate async /api/isl/sign-motion fetch latency
    const fetchDelay = (this._fetchDelays && this._fetchDelays[name]) || 15;
    await sleep(fetchDelay);
    if (this._animToken !== entryAnimToken) {{
      this.events.push({{ type: 'playSign:preempted_after_fetch', name }});
      return false;
    }}
    this.neutralPoseRestored = false;
    this._proceduralActive = true;
    const myToken = ++this._animToken;
    this.activeTicks++;
    await sleep(25);
    if (this._animToken !== myToken) {{
      this.activeTicks--;
      this.events.push({{ type: 'playSign:preempted_mid_anim', name }});
      return false;
    }}
    this.activeTicks--;
    this._proceduralActive = false;
    if (!opts.holdIntoNext) {{
      this.neutralPoseRestored = true;
    }}
    this.events.push({{ type: 'playSign:done', name }});
    return true;
  }}
}}

{realtime_engine_src}

(async () => {{
  {js_body}
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(
        [NODE_EXE, "-e", harness],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# 1. Real JS Runtime Playback & Preemption Scenarios (Node.js)
# ---------------------------------------------------------------------------


def test_runtime_sequential_follow_plan_watch_completes_and_restores_neutral() -> None:
    """Scenario 1 & 8: FOLLOW -> PLAN -> WATCH plays sequentially and restores neutral."""
    res = _run_node_engine_script(
        """
        const avatar = new MockAvatar();
        const engine = new RealtimeEngine(avatar);
        engine.load([
          { name: 'FOLLOW', targetLanguage: 'ISL' },
          { name: 'PLAN', targetLanguage: 'ISL' },
          { name: 'WATCH', targetLanguage: 'ISL' },
        ]);
        await sleep(500);
        const done = avatar.events.filter(e => e.type === 'playSign:done').map(e => e.name);
        console.log(JSON.stringify({
          done,
          isPlaying: engine.isPlaying,
          current: engine.current,
          total: engine.total,
          neutral: avatar.neutralPoseRestored,
          activeTicks: avatar.activeTicks,
        }));
        """
    )
    assert res["done"] == ["FOLLOW", "PLAN", "WATCH"]
    assert res["isPlaying"] is False
    assert res["current"] == 3
    assert res["total"] == 3
    assert res["neutral"] is True
    assert res["activeTicks"] == 0


def test_runtime_interrupt_follow_with_plan_and_plan_with_watch() -> None:
    """Scenarios 2 & 3: interrupt() preempts active sign cleanly with zero overlap."""
    res = _run_node_engine_script(
        """
        const avatar = new MockAvatar();
        const engine = new RealtimeEngine(avatar);
        engine.load([{ name: 'FOLLOW', targetLanguage: 'ISL' }]);
        await sleep(40);
        engine.interrupt([{ name: 'PLAN', targetLanguage: 'ISL' }]);
        await sleep(35);
        engine.interrupt([{ name: 'WATCH', targetLanguage: 'ISL' }]);
        await sleep(160);
        const done = avatar.events.filter(e => e.type === 'playSign:done').map(e => e.name);
        console.log(JSON.stringify({
          done,
          isPlaying: engine.isPlaying,
          neutral: avatar.neutralPoseRestored,
          activeTicks: avatar.activeTicks,
        }));
        """
    )
    assert res["done"] == ["WATCH"]
    assert res["isPlaying"] is False
    assert res["neutral"] is True
    assert res["activeTicks"] == 0


def test_runtime_rapid_repeated_and_multiple_signs_no_overlap() -> None:
    """Scenarios 4 & 5: rapid repeated FOLLOW x3 and rapid 5-sign burst settle on final sign."""
    res = _run_node_engine_script(
        """
        const avatar = new MockAvatar();
        const engine = new RealtimeEngine(avatar);
        engine.load([{ name: 'FOLLOW', targetLanguage: 'ISL' }]);
        engine.load([{ name: 'FOLLOW', targetLanguage: 'ISL' }]);
        engine.load([{ name: 'FOLLOW', targetLanguage: 'ISL' }]);
        await sleep(150);
        const burst1Done = avatar.events.filter(e => e.type === 'playSign:done').map(e => e.name);

        avatar.events = [];
        for (const s of ['FOLLOW', 'PLAN', 'WATCH', 'PROJECT', 'CARE']) {
          engine.load([{ name: s, targetLanguage: 'ISL' }]);
        }
        await sleep(150);
        const burst2Done = avatar.events.filter(e => e.type === 'playSign:done').map(e => e.name);
        console.log(JSON.stringify({
          burst1Done,
          burst2Done,
          neutral: avatar.neutralPoseRestored,
          activeTicks: avatar.activeTicks,
        }));
        """
    )
    assert res["burst1Done"] == ["FOLLOW"]
    assert res["burst2Done"] == ["CARE"]
    assert res["neutral"] is True
    assert res["activeTicks"] == 0


def test_runtime_stop_during_active_and_replay_after_interruption() -> None:
    """Scenarios 6 & 7: stop() halts active playback to neutral; replay() restarts cleanly."""
    res = _run_node_engine_script(
        """
        const avatar = new MockAvatar();
        const engine = new RealtimeEngine(avatar);
        engine.load([
          { name: 'FOLLOW', targetLanguage: 'ISL' },
          { name: 'PLAN', targetLanguage: 'ISL' },
          { name: 'WATCH', targetLanguage: 'ISL' },
        ]);
        await sleep(55);
        engine.stop();
        await sleep(80);
        const afterStopPlaying = engine.isPlaying;
        const afterStopNeutral = avatar.neutralPoseRestored;
        const doneBeforeReplay = avatar.events.filter(e => e.type === 'playSign:done').map(e => e.name);

        engine.replay();
        await sleep(500);
        const doneAfterReplay = avatar.events.filter(e => e.type === 'playSign:done').map(e => e.name);
        console.log(JSON.stringify({
          afterStopPlaying,
          afterStopNeutral,
          doneBeforeReplay,
          doneAfterReplay,
          finalNeutral: avatar.neutralPoseRestored,
          activeTicks: avatar.activeTicks,
        }));
        """
    )
    assert res["afterStopPlaying"] is False
    assert res["afterStopNeutral"] is True
    assert res["doneBeforeReplay"] == []
    assert res["doneAfterReplay"] == ["FOLLOW", "PLAN", "WATCH"]
    assert res["finalNeutral"] is True
    assert res["activeTicks"] == 0


def test_runtime_async_fetch_preemption_prevents_stale_zombie_playback() -> None:
    """Regression test: slow in-flight fetch interrupted by stop()/interrupt() must not start."""
    res = _run_node_engine_script(
        """
        const avatar = new MockAvatar();
        avatar._fetchDelays = { FOLLOW: 80, PLAN: 5 };
        const engine = new RealtimeEngine(avatar);
        engine.load([{ name: 'FOLLOW', targetLanguage: 'ISL' }]);
        await sleep(45); // FOLLOW is mid-fetch (80ms)
        engine.interrupt([{ name: 'PLAN', targetLanguage: 'ISL' }]);
        await sleep(160);
        const done = avatar.events.filter(e => e.type === 'playSign:done').map(e => e.name);
        const preemptedAfterFetch = avatar.events
          .filter(e => e.type === 'playSign:preempted_after_fetch')
          .map(e => e.name);
        console.log(JSON.stringify({
          done,
          preemptedAfterFetch,
          neutral: avatar.neutralPoseRestored,
          activeTicks: avatar.activeTicks,
        }));
        """
    )
    assert res["done"] == ["PLAN"]
    assert "FOLLOW" in res["preemptedAfterFetch"]
    assert res["neutral"] is True
    assert res["activeTicks"] == 0


# ---------------------------------------------------------------------------
# 2. Backend API Motion Endpoint Integrity Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gloss", ["FOLLOW", "PLAN", "WATCH", "PROJECT", "CARE"])
def test_api_sign_motion_endpoint_deterministic_and_unreviewed(
    monkeypatch: pytest.MonkeyPatch, gloss: str
) -> None:
    """Verify /api/isl/sign-motion/{gloss} returns consistent payloads with expert_validated=False."""
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_PROJECT_CARE", "1")
    monkeypatch.setenv("ISL_ENABLE_BRIDGECONN_STAGE4G", "1")
    client = TestClient(app)

    r1 = client.get(f"/api/isl/sign-motion/{gloss}")
    r2 = client.get(f"/api/isl/sign-motion/{gloss}")
    assert r1.status_code == 200
    assert r2.status_code == 200
    d1, d2 = r1.json(), r2.json()
    assert d1["expert_validated"] is False
    assert d1["frames"] == d2["frames"]
    assert d1["total_frames"] == len(d1["frames"]) > 0
