"""
ISL Pipeline, Dataset, Recognition & Deployment Integration Tests
=================================================================
Verifies:
1. ISL SOV grammar rules & separation from ASL grammar
2. INCLUDE ISL motion extraction & digit/word distinctness
3. /process-text for target_language="ISL" vs "ASL" across core prompts
4. /api/isl/status & /api/isl/sign-motion/{gloss}
5. /api/isl/recognize validation, real Parquet inference, and unknown rejection
"""

import io
import json
import sys
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app
from backend.services.isl_grammar import english_to_isl_gloss
from backend.services.isl_motion_service import (
    get_isl_word_index,
    get_isl_motion_sequence,
    load_isl_classifier,
)


class TestISLPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_isl_grammar_sov_and_wh(self):
        tokens_stmt, _ = english_to_isl_gloss("Tomorrow I will help you")
        self.assertEqual(tokens_stmt[0], "TOMORROW")
        self.assertIn("HELP", tokens_stmt)

        tokens_wh, _ = english_to_isl_gloss("What is your name")
        self.assertEqual(tokens_wh[-1], "WHAT")

        tokens_neg, _ = english_to_isl_gloss("I do not eat")
        self.assertEqual(tokens_neg[-1], "NOT")

    def test_02_isl_dataset_index_loaded(self):
        idx = get_isl_word_index()
        if not idx:
            self.skipTest("INCLUDE ISL dataset not present on disk")
        self.assertGreaterEqual(len(idx), 260)
        for required_word in ("hello", "you", "good", "morning"):
            self.assertIn(required_word, idx)

    def test_03_isl_sign_motion_and_distinct_digits(self):
        idx = get_isl_word_index()
        if not idx:
            self.skipTest("INCLUDE ISL dataset not present on disk")
        hello = self.client.get("/api/isl/sign-motion/hello").json()
        self.assertEqual(hello["status"], "verified_isl_include")
        self.assertEqual(hello["language"], "ISL")
        self.assertGreater(hello["total_frames"], 10)
        self.assertIn("wrist_rel_nose_y", hello["frames"][0]["retargeting"]["right_arm"])

        d1 = get_isl_motion_sequence("1")
        d5 = get_isl_motion_sequence("5")
        if d1 and d5:
            # Digit 1 and Digit 5 must have distinct hand curl profiles, never identical loops
            c1 = d1["frames"][len(d1["frames"]) // 2]["retargeting"]["right_fingers"]
            c5 = d5["frames"][len(d5["frames"]) // 2]["retargeting"]["right_fingers"]
            self.assertNotEqual(c1, c5)

    def test_04_process_text_isl_and_asl_samples(self):
        prompts = ["Hello", "You", "Help", "Good morning", "Hello and you"]
        for lang in ("ISL", "ASL"):
            for text in prompts:
                resp = self.client.post(
                    "/process-text",
                    json={"text": text, "target_language": lang, "translation_mode": "ASL_GRAMMATICAL"},
                )
                self.assertEqual(resp.status_code, 200, f"Failed {lang} {text}: {resp.text}")
                data = resp.json()
                self.assertEqual(data["target_language"], lang)
                self.assertTrue(len(data["all_tokens"]) >= 1)
                self.assertEqual(len(data["urls"]), len(data["animations"]))

    def test_05_isl_status_endpoint(self):
        resp = self.client.get("/api/isl/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["language"], "ISL")
        self.assertIn("vocab_count", data)
        self.assertIn("classifier_ready", data)

    def test_06_isl_recognize_validation_and_inference(self):
        # Unsupported file type -> 400
        bad = self.client.post(
            "/api/isl/recognize",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad.status_code, 400)

        # Empty file -> 400
        empty = self.client.post(
            "/api/isl/recognize",
            files={"file": ("empty.parquet", b"", "application/octet-stream")},
        )
        self.assertEqual(empty.status_code, 400)

        bundle = load_isl_classifier()
        splits_path = PROJECT_ROOT / "dataset" / "isl" / "processed" / "isl_splits.json"
        if bundle is None or not splits_path.exists():
            self.skipTest("Trained ISL classifier checkpoint not present yet")

        with open(splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
        # Pick 3 distinct held-out test samples across different classes
        seen_words = {}
        for item in splits["test"]:
            if item["word"] not in seen_words and len(seen_words) < 3:
                seen_words[item["word"]] = item
        test_preds = set()
        for word, item in seen_words.items():
            pq_path = PROJECT_ROOT / "dataset" / "isl" / "include_holistic" / item["rel_path"]
            self.assertTrue(pq_path.exists(), f"Missing held-out file: {pq_path}")
            with open(pq_path, "rb") as f:
                resp = self.client.post(
                    "/api/isl/recognize?confidence_threshold=0.2",
                    files={"file": (pq_path.name, f.read(), "application/octet-stream")},
                )
            self.assertEqual(resp.status_code, 200, resp.text)
            res = resp.json()
            self.assertEqual(res["language"], "ISL")
            self.assertIn("predicted_sign", res)
            self.assertEqual(len(res["top_5"]), 5)
            test_preds.add(res["raw_top_sign"])
        self.assertGreaterEqual(len(test_preds), 2, "Classifier returned repetitive identical signs across distinct classes")

        # Unreasonably high confidence threshold (>1.0) forces UNKNOWN rejection
        first_pq = PROJECT_ROOT / "dataset" / "isl" / "include_holistic" / next(iter(seen_words.values()))["rel_path"]
        with open(first_pq, "rb") as f:
            uncertain = self.client.post(
                "/api/isl/recognize?confidence_threshold=1.01",
                files={"file": (first_pq.name, f.read(), "application/octet-stream")},
            )
        self.assertEqual(uncertain.status_code, 200)
        u_data = uncertain.json()
        self.assertTrue(u_data["is_uncertain"])
        self.assertEqual(u_data["predicted_sign"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
