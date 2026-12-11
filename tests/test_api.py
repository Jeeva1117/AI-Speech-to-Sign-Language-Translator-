"""
Comprehensive Backend API & Integration Test Suite
==================================================
Tests all REST endpoints, WebSocket streaming, and health checks.
Run:
    pytest tests/test_api.py -v
or
    python tests/test_api.py
"""

import sys
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure project root and backend are on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app

class TestSignAIAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_health_check(self):
        """Verify GET /health reports OK status and dataset metrics."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "ok")
        stats = data.get("stats", {})
        self.assertGreaterEqual(stats.get("phrases", 0), 80)
        self.assertGreaterEqual(stats.get("words", 0), 100)
        self.assertGreaterEqual(stats.get("alphabet", 0), 26)

    def test_02_generate_gloss_basic(self):
        """Verify POST /generate-gloss converts English sentence to ASL gloss."""
        resp = self.client.post("/generate-gloss", json={"sentence": "I am going to school"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("gloss"), "ME GO SCHOOL")
        self.assertIn("GO", data.get("tokens", []))

    def test_03_generate_gloss_question(self):
        """Verify WH-question glossing."""
        resp = self.client.post("/generate-gloss", json={"sentence": "Where is the hospital?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("HOSPITAL", data.get("tokens", []))
        self.assertIn("WHERE", data.get("tokens", []))

    def test_04_process_text_hybrid(self):
        """Verify POST /process-text returns animations, urls, and facial NMS."""
        resp = self.client.post("/process-text", json={"text": "I need water"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("animations", data)
        self.assertIn("urls", data)
        self.assertIn("facial", data)
        self.assertGreater(data.get("count", 0), 0)
        self.assertTrue(any("water.glb" in a for a in data["animations"]))

    def test_05_unsupported_words_fingerspell(self):
        """Verify unknown words fallback cleanly to fingerspelled tokens without 500 error."""
        resp = self.client.post("/process-text", json={"text": "quantum"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        # 'quantum' should fingerspell letters
        anims = data.get("animations", [])
        self.assertIn("q.glb", anims)
        self.assertIn("u.glb", anims)

    def test_06_websocket_realtime(self):
        """Verify WebSocket /ws/realtime streams animations for input text."""
        with self.client.websocket_connect("/ws/realtime") as ws:
            ws.send_text('{"type": "text", "text": "hello"}')
            msg = ws.receive_json()
            self.assertEqual(msg.get("type"), "animations")
            self.assertEqual(msg.get("sentence"), "hello")
            self.assertTrue(len(msg.get("animations", [])) > 0)

    def test_07_empty_and_special_characters(self):
        """Verify robust handling of empty input and special characters."""
        resp = self.client.post("/process-text", json={"text": "   !@#$%^   "})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsInstance(data.get("animations"), list)

    def test_08_dataset_static_mount(self):
        """Verify GET /dataset serves landmark static files."""
        resp = self.client.get("/dataset/WLASL/landmarks/hello_27173.json")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        frames = data.get("frames", data) if isinstance(data, dict) else data
        self.assertIsInstance(frames, list)
        self.assertGreater(len(frames), 0)

    def test_09_avatar_assets_mount(self):
        """Verify GET /assets serves Tahin avatar gltf and bin files."""
        resp_gltf = self.client.get("/assets/tahin_avatar/scene.gltf")
        self.assertEqual(resp_gltf.status_code, 200)
        data = resp_gltf.json()
        self.assertIn("asset", data)
        self.assertIn("nodes", data)

        resp_bin = self.client.get("/assets/tahin_avatar/ene.bin")
        self.assertEqual(resp_bin.status_code, 200)
        self.assertGreater(len(resp_bin.content), 7000000)

    def test_10_sign_motion_verified_and_unsupported(self):
        """Verify GET /api/sign-motion returns verified WLASL motion or unsupported status."""
        resp_school = self.client.get("/api/sign-motion/school")
        self.assertEqual(resp_school.status_code, 200)
        d_school = resp_school.json()
        self.assertEqual(d_school.get("status"), "verified_wlasl")
        self.assertGreater(d_school.get("total_frames", 0), 0)
        self.assertIsInstance(d_school.get("frames"), list)

        resp_fake = self.client.get("/api/sign-motion/nonexistent_xyz_word")
        self.assertEqual(resp_fake.status_code, 200)
        d_fake = resp_fake.json()
        self.assertEqual(d_fake.get("status"), "unsupported")

    def test_11_dataset_dashboard_endpoint(self):
        """Verify GET /api/dataset-dashboard returns live counts, categories, licenses, and training readiness."""
        resp = self.client.get("/api/dataset-dashboard")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "ready")
        self.assertEqual(data.get("total_verified_videos"), 74)
        self.assertEqual(data.get("unique_vocabulary_labels"), 61)
        self.assertEqual(data.get("total_categories"), 14)
        self.assertIn("A_Greetings", data.get("videos_per_category", {}))
        self.assertIn("training_readiness", data)
        self.assertEqual(data["training_readiness"]["num_classes"], 61)
        self.assertEqual(data.get("duplicate_count"), 0)
        self.assertGreater(len(data.get("licenses", [])), 0)

    def test_12_dataset_registry_endpoint(self):
        """Verify GET /api/dataset-registry returns verified repositories and conditions."""
        resp = self.client.get("/api/dataset-registry")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("datasets", data)
        self.assertTrue(any("WLASL" in d.get("name", "") for d in data["datasets"]))


if __name__ == "__main__":
    unittest.main()



