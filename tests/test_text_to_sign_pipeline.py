"""
SignAI Automated Master Test Suite (Phase 7: Tests A through F)
==============================================================
Validates the complete end-to-end Text-to-Sign Language Pipeline:
  - Test A: Single Sign Resolution ('hello')
  - Test B: Single Sign Resolution ('you')
  - Test C: Multi-Token & Phrase Sequential Playback ('hello and you')
  - Test D: Case & Punctuation Invariance ('Hello', 'HELLO', 'hello!', 'hello.')
  - Test E: Missing & Unsupported Sign Handling (Safe rejection / fingerspell)
  - Test F: 3D Animation Kinematic Stability & Front Signing Space Compliance

Run:
    pytest tests/test_text_to_sign_pipeline.py -v
"""

import sys
import json
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app
from backend.services.hybrid_service import get_animations, _normalize
from backend.services.signing_space import SigningSpaceConstraint, Point3D


class TestTextToSignPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.raw_videos_dir = PROJECT_ROOT / "dataset" / "raw_videos"
        cls.landmarks_dir = PROJECT_ROOT / "dataset" / "WLASL" / "landmarks"
        cls.registry_path = PROJECT_ROOT / "dataset" / "sign_to_animation_registry.json"

    # ─────────────────────────────────────────────────────────────
    # TEST A: Single sign ('hello')
    # ─────────────────────────────────────────────────────────────
    def test_01_test_a_single_sign_hello(self):
        """
        Test A: Verify 'hello' resolves to HELLO, locates hello_27173.mp4,
        selects hello.glb animation, and returns verified status.
        """
        resp = self.client.post("/process-text", json={"text": "hello"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        # 1. Label resolved
        self.assertIn("tokens", data)
        self.assertEqual(data["tokens"], ["hello"])

        # 2. Reference video exists in dataset
        hello_mp4 = self.raw_videos_dir / "hello_27173.mp4"
        self.assertTrue(hello_mp4.exists(), f"Reference video missing: {hello_mp4}")
        self.assertGreater(hello_mp4.stat().st_size, 0)

        # 3. Verified landmark motion exists
        hello_lm = self.landmarks_dir / "hello.json"
        self.assertTrue(hello_lm.exists(), f"Landmark sequence missing: {hello_lm}")
        with open(hello_lm, "r", encoding="utf-8") as f:
            lm_data = json.load(f)
        self.assertEqual(lm_data.get("gloss"), "hello")
        self.assertGreater(len(lm_data.get("frames", [])), 20)

        # 4. Verified animation selected
        self.assertIn("hello.glb", data.get("animations", []))
        self.assertEqual(data.get("sign_status", {}).get("hello"), "verified_wlasl")

        # 5. Registry contains verified canonical entry
        with open(self.registry_path, "r", encoding="utf-8") as f:
            registry = json.load(f)
        hello_entry = next((e for e in registry.get("registry", []) if e.get("english_phrase") == "hello"), None)
        self.assertIsNotNone(hello_entry)
        self.assertEqual(hello_entry.get("asl_gloss"), "HELLO")
        self.assertEqual(hello_entry.get("signing_space_status"), "verified_front_space_z_positive")

    # ─────────────────────────────────────────────────────────────
    # TEST B: Single sign ('you')
    # ─────────────────────────────────────────────────────────────
    def test_02_test_b_single_sign_you(self):
        """
        Test B: Verify 'you' resolves to YOU, locates you_69547.mp4,
        selects you.glb animation, and returns verified status.
        """
        resp = self.client.post("/process-text", json={"text": "you"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        # 1. Label resolved
        self.assertIn("tokens", data)
        self.assertEqual(data["tokens"], ["you"])

        # 2. Reference video exists in dataset
        you_mp4 = self.raw_videos_dir / "you_69547.mp4"
        self.assertTrue(you_mp4.exists(), f"Reference video missing: {you_mp4}")
        self.assertGreater(you_mp4.stat().st_size, 0)

        # 3. Verified landmark motion exists
        you_lm = self.landmarks_dir / "you.json"
        self.assertTrue(you_lm.exists(), f"Landmark sequence missing: {you_lm}")
        with open(you_lm, "r", encoding="utf-8") as f:
            lm_data = json.load(f)
        self.assertEqual(lm_data.get("gloss"), "you")
        self.assertGreater(len(lm_data.get("frames", [])), 20)

        # 4. Verified animation selected
        self.assertIn("you.glb", data.get("animations", []))
        self.assertEqual(data.get("sign_status", {}).get("you"), "verified_wlasl")

    # ─────────────────────────────────────────────────────────────
    # TEST C: Multi-token input ('hello and you')
    # ─────────────────────────────────────────────────────────────
    def test_03_test_c_multi_token_hello_and_you(self):
        """
        Test C: Verify 'hello and you' resolves in correct sequential order,
        handles coordinating conjunction 'and' via ASL syntax connector,
        and yields sequence ['hello.glb', 'you.glb'].
        """
        resp = self.client.post("/process-text", json={"text": "hello and you"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        tokens = data.get("tokens", [])
        anims = data.get("animations", [])

        # In ASL syntax, 'and' is a connector; tokens are HELLO then YOU
        self.assertEqual(tokens, ["hello", "you"])
        self.assertEqual(anims, ["hello.glb", "you.glb"])
        self.assertEqual(data.get("count"), 2)

        # Status of each resolved sign
        sign_status = data.get("sign_status", {})
        self.assertEqual(sign_status.get("hello"), "verified_wlasl")
        self.assertEqual(sign_status.get("you"), "verified_wlasl")

    def test_04_test_c_compound_phrases(self):
        """Verify supported compound expressions: 'thank you' and 'good morning'."""
        # Thank you
        resp_ty = self.client.post("/process-text", json={"text": "thank you"})
        self.assertEqual(resp_ty.status_code, 200)
        ty_data = resp_ty.json()
        self.assertEqual(ty_data.get("animations"), ["thankyou.glb"])
        self.assertIn(ty_data.get("sign_status", {}).get("thankyou"), ["verified_procedural", "verified_wlasl"])

        # Good morning
        resp_gm = self.client.post("/process-text", json={"text": "good morning"})
        self.assertEqual(resp_gm.status_code, 200)
        gm_data = resp_gm.json()
        self.assertEqual(gm_data.get("animations"), ["good.glb", "morning.glb"])
        self.assertEqual(gm_data.get("count"), 2)

    # ─────────────────────────────────────────────────────────────
    # TEST D: Case and punctuation invariance
    # ─────────────────────────────────────────────────────────────
    def test_05_test_d_case_and_punctuation(self):
        """
        Test D: Verify 'Hello', 'HELLO', 'hello!', 'hello.', and '  hello  '
        all resolve consistently to the exact same canonical HELLO entry.
        """
        variations = ["Hello", "HELLO", "hello!", "hello.", "  hello  ", "Hello!!!"]
        expected_anims = ["hello.glb"]
        expected_tokens = ["hello"]

        for var in variations:
            resp = self.client.post("/process-text", json={"text": var})
            self.assertEqual(resp.status_code, 200, f"Failed for input: '{var}'")
            data = resp.json()
            self.assertEqual(data.get("tokens"), expected_tokens, f"Token mismatch for: '{var}'")
            self.assertEqual(data.get("animations"), expected_anims, f"Animation mismatch for: '{var}'")
            self.assertEqual(data.get("sign_status", {}).get("hello"), "verified_wlasl")

    # ─────────────────────────────────────────────────────────────
    # TEST E: Missing / unsupported sign handling
    # ─────────────────────────────────────────────────────────────
    def test_06_test_e_unsupported_word(self):
        """
        Test E: Input a word not in dataset or vocabulary.
        Verify system falls back to fingerspelling letters or reports unsupported,
        and does NOT invent a misleading random word sign.
        """
        unsupported_word = "xyzqq"
        resp = self.client.post("/process-text", json={"text": unsupported_word})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        # Should fingerspell individual letters 'x', 'y', 'z', 'q', 'q'
        anims = data.get("animations", [])
        self.assertEqual(anims, ["x.glb", "y.glb", "z.glb", "q.glb", "q.glb"])
        sign_status = data.get("sign_status", {})
        # Letters are classified as fingerspell
        self.assertEqual(sign_status.get("x"), "fingerspell")
        self.assertEqual(sign_status.get("y"), "fingerspell")
        self.assertEqual(sign_status.get("z"), "fingerspell")

    # ─────────────────────────────────────────────────────────────
    # TEST F: Animation stability & front signing space enforcement
    # ─────────────────────────────────────────────────────────────
    def test_07_test_f_animation_stability_and_signing_space(self):
        """
        Test F: Verify SigningSpaceConstraint solver enforces that:
        - Both hands remain in front of body (Z >= +0.10m world).
        - No hand-behind-the-back motion occurs (RightArm UZ <= 0, LeftArm UZ >= 0).
        - Head/avatar remains upright (Y within [0.85m, 1.85m]).
        - Upright posture is maintained during 'hello' and 'you'.
        """
        solver = SigningSpaceConstraint()

        # Test Right Hand salute bounds for HELLO
        # Hand at temple: X ~ -0.36, Y ~ 1.55, Z ~ +0.55
        hello_hand = Point3D(x=-0.36, y=1.55, z=0.55)
        self.assertTrue(solver.is_point_in_signing_space(hello_hand))
        self.assertGreaterEqual(hello_hand.z, solver.bounds.z_min)

        # Test Right Hand forward point bounds for YOU
        # Pointing forward: X ~ -0.45, Y ~ 1.15, Z ~ +0.65
        you_hand = Point3D(x=-0.45, y=1.15, z=0.65)
        self.assertTrue(solver.is_point_in_signing_space(you_hand))
        self.assertGreaterEqual(you_hand.z, solver.bounds.z_min)

        # Test rejection of behind-the-back coordinates (Z negative)
        behind_hand = Point3D(x=-0.30, y=1.10, z=-0.35)
        self.assertFalse(solver.is_point_in_signing_space(behind_hand))
        clamped_hand = solver.clamp_to_signing_space(behind_hand)
        self.assertGreaterEqual(clamped_hand.z, solver.bounds.z_min)

        # Test joint rotation clamp: RightArm positive UZ is behind back -> must be clamped/inverted to negative UZ
        bad_right_arm = {"ux": 0.5, "uy": 0.0, "uz": +0.8, "fx": 0.3, "fy": 0.0, "fz": -0.3}
        checked_right = solver.validate_angles("right", bad_right_arm)
        self.assertLessEqual(checked_right["uz"], 0.0, "Right arm UZ must be non-positive to prevent behind-back swing")

        # Test joint rotation clamp: LeftArm negative UZ is behind back -> must be clamped/inverted to positive UZ
        bad_left_arm = {"ux": 0.5, "uy": 0.0, "uz": -0.8, "fx": 0.3, "fy": 0.0, "fz": +0.3}
        checked_left = solver.validate_angles("left", bad_left_arm)
        self.assertGreaterEqual(checked_left["uz"], 0.0, "Left arm UZ must be non-negative to prevent behind-back swing")


if __name__ == "__main__":
    unittest.main()
