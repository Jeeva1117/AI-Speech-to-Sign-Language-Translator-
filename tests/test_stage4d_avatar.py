"""Stage 4D Avatar Rig, Analytic IK, HandPoseController, Signing Space & Playback Tests."""

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app

ROOT = Path(__file__).resolve().parent.parent
APP_JS = ROOT / "frontend" / "app.js"
GLTF_PATH = ROOT / "assets" / "tahin_avatar" / "scene.gltf"


class TestStage4DAvatar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.app_src = APP_JS.read_text(encoding="utf-8")

    def test_01_gltf_rig_hierarchy_and_zero_morphs(self):
        g = json.loads(GLTF_PATH.read_text(encoding="utf-8"))
        nodes = g.get("nodes", [])
        meshes = g.get("meshes", [])
        skins = g.get("skins", [])
        morphs = sum(len(p.get("targets", [])) for m in meshes for p in m.get("primitives", []))
        joints = sum(len(s.get("joints", [])) for s in skins)
        fingers = [n["name"] for n in nodes if any(k in n.get("name", "") for k in ("Thumb", "Index", "Middle", "Ring", "Pinky"))]

        self.assertEqual(len(nodes), 93)
        self.assertEqual(len(meshes), 14)
        self.assertEqual(joints, 74)
        self.assertEqual(len(fingers), 40)
        self.assertEqual(morphs, 0)

    def test_02_ik_hand_controller_and_diagnostics_present(self):
        for symbol in (
            "class TahinAnalyticTwoBoneIK",
            "class TahinHandPoseController",
            "applyWristSlerp",
            "applyHandPose",
            "getIKDiagnostics()",
            "getSigningSpaceDiagnostics()",
            "getFacialCapability()",
            "morphTargetCount: 0",
        ):
            self.assertIn(symbol, self.app_src)

    def test_03_motion_and_fingerspell_endpoints_and_v3_playback(self):
        r_hello = self.client.get("/api/isl/sign-motion/hello")
        self.assertEqual(r_hello.status_code, 200)
        self.assertEqual(r_hello.json()["language"], "ISL")

        r_fs = self.client.get("/api/isl/fingerspell/a")
        self.assertEqual(r_fs.status_code, 200)

        r_v3 = self.client.post(
            "/v3/process-text",
            json={
                "schema_version": "3C.1.0",
                "request_id": "req_4d_play_01",
                "session_id": "sess_4d_play",
                "text": "Hello student",
                "language": "en-IN",
                "options": {"target_language": "ISL", "translation_mode": "ISL_GRAMMATICAL", "fingerspell_oov": True},
            },
        )
        self.assertEqual(r_v3.status_code, 200)
        body = r_v3.json()
        self.assertEqual(body["gloss_sequence"], ["hello", "student"])
        self.assertFalse(body["expert_validated"])

    def test_04_browser_visual_and_ik_diagnostics_verified(self):
        res_path = Path(r"D:\ISL_Research_2026\experiments\stage_4D\stage4d_browser_results.json")
        self.assertTrue(res_path.exists())
        d = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(d["console_errors"], [])
        self.assertEqual(d["js_exceptions"], [])
        self.assertEqual(d["facial_capability"]["morphTargetCount"], 0)
        active_right = [t for t in d["tests"] if t["ik"]["right"] is not None]
        self.assertGreaterEqual(len(active_right), 5)
        for t in active_right:
            self.assertEqual(t["ik"]["right"]["wristErrMm"], 0)
            if t["ik"]["left"] is not None:
                self.assertEqual(t["ik"]["left"]["wristErrMm"], 0)
