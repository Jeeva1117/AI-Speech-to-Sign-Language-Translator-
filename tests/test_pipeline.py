"""
SignAI Advanced Engineering Task - Comprehensive Verification Suite
===================================================================
Tests all deliverables from Phase B through Phase H:
- Dataset discovery & manifest generation
- Metadata-to-video matching
- Corrupted or missing video handling
- Landmark sequence validation & kinematics retargeting
- Label-to-animation lookup & unsupported sign handling
- Coordinate transformation & joint angle constraints
- Signer-disjoint split integrity (0% signer leakage)
- Speech-to-gloss-to-animation API integration
- Trained temporal classifier checkpoint integrity

Run:
    python -m pytest tests/test_pipeline.py -v
"""

import json
import math
import sys
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app
from backend.services.dataset_manager import (
    verify_video_decodable,
    load_wlasl_metadata,
    calculate_sha256,
    MANIFEST_PATH,
)
from backend.services.landmark_extractor import (
    angle_between_3_points,
    compute_finger_curl,
    LANDMARKS_DIR,
    RAW_VIDEOS_DIR,
)
from training.train_sign_model import (
    SignTemporalClassifier,
    FEATURE_DIM,
    MODELS_DIR,
)

class TestSignAIPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_dataset_manifest_and_discovery(self):
        """Verify master manifest exists, contains required schema, and lists valid decodable videos."""
        self.assertTrue(MANIFEST_PATH.exists(), f"Manifest missing at {MANIFEST_PATH}")
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.assertEqual(manifest.get("dataset_name"), "WLASL (World-Level American Sign Language)")
        self.assertIn("summary", manifest)
        summary = manifest["summary"]
        self.assertGreaterEqual(summary.get("total_videos_present", 0), 20)
        self.assertGreaterEqual(summary.get("decodable_videos", 0), 20)
        self.assertEqual(summary.get("corrupt_videos", 0), 0)
        self.assertGreaterEqual(summary.get("unique_glosses_with_video", 0), 10)
        self.assertIn("school", manifest.get("supported_signs", []))
        self.assertIn("hello", manifest.get("supported_signs", []))

    def test_02_metadata_to_video_matching(self):
        """Verify WLASL metadata correctly indexes video samples with signer IDs."""
        meta = load_wlasl_metadata()
        by_vid = meta["by_video_id"]
        by_gloss = meta["by_gloss"]

        self.assertIn("school", by_gloss)
        self.assertIn("hello", by_gloss)
        # Verify school instance 69455
        self.assertIn("69455", by_vid)
        inst = by_vid["69455"]
        self.assertEqual(inst["gloss"], "school")
        self.assertEqual(inst["source"], "aslbrick")
        self.assertIn("url", inst)

    def test_03_corrupted_or_missing_video_handling(self):
        """Verify video verification handles missing, empty, or unreadable files gracefully without crashing."""
        fake_path = RAW_VIDEOS_DIR / "non_existent_video_999999.mp4"
        decodable, frames, fps, w, h = verify_video_decodable(fake_path)
        self.assertFalse(decodable)
        self.assertEqual(frames, 0)

        # Empty file test
        empty_path = RAW_VIDEOS_DIR / "temp_empty_test.mp4"
        empty_path.write_bytes(b"")
        try:
            decodable_empty, _, _, _, _ = verify_video_decodable(empty_path)
            self.assertFalse(decodable_empty)
        finally:
            if empty_path.exists():
                empty_path.unlink()

    def test_04_landmark_sequence_validation(self):
        """Verify extracted canonical landmark sequence conforms to documented schema and contains retargeting data."""
        school_json = LANDMARKS_DIR / "school.json"
        self.assertTrue(school_json.exists(), f"school.json missing in {LANDMARKS_DIR}")
        with open(school_json, "r", encoding="utf-8") as f:
            seq = json.load(f)

        self.assertEqual(seq.get("gloss"), "school")
        self.assertEqual(seq.get("validation_status"), "verified_wlasl")
        self.assertGreater(seq.get("total_frames", 0), 30)
        frames = seq.get("frames", [])
        self.assertEqual(len(frames), seq["total_frames"])

        # Check first frame with detected pose/hands
        sample_frame = next((f for f in frames if f.get("retargeting")), frames[0])
        ret = sample_frame["retargeting"]
        self.assertIn("right_arm", ret)
        self.assertIn("left_arm", ret)
        self.assertIn("right_fingers", ret)
        self.assertIn("left_fingers", ret)
        # Right arm joint limits
        self.assertIn("elevation", ret["right_arm"])
        self.assertIn("elbow_flex", ret["right_arm"])
        self.assertGreaterEqual(ret["right_arm"]["elbow_flex"], 0.0)

    def test_05_label_to_animation_lookup(self):
        """Verify verified signs have canonical landmark motion files."""
        required_signs = ["school", "hello", "good", "day", "morning", "money", "computer", "eat", "drink", "help", "want", "book"]
        for sign in required_signs:
            sign_file = LANDMARKS_DIR / f"{sign}.json"
            self.assertTrue(sign_file.exists(), f"Missing canonical motion sequence for '{sign}'")

    def test_06_missing_sign_handling(self):
        """Verify API correctly distinguishes verified signs from unsupported signs."""
        # Verified sign
        resp_ok = self.client.get("/api/sign-motion/school")
        self.assertEqual(resp_ok.status_code, 200)
        self.assertEqual(resp_ok.json().get("status"), "verified_wlasl")

        # Unsupported sign
        resp_unsupported = self.client.get("/api/sign-motion/quantum_superposition")
        self.assertEqual(resp_unsupported.status_code, 200)
        self.assertEqual(resp_unsupported.json().get("status"), "unsupported")

    def test_07_coordinate_transformation_and_retargeting(self):
        """Verify 3D angle and finger curl kinematics functions compute correct geometry."""
        # Orthogonal vectors: (0,1,0) and (1,0,0) around (0,0,0) -> 90 degrees (pi/2 radians)
        p0 = {"x": 0.0, "y": 1.0, "z": 0.0}
        p1 = {"x": 0.0, "y": 0.0, "z": 0.0}
        p2 = {"x": 1.0, "y": 0.0, "z": 0.0}
        ang = angle_between_3_points(p0, p1, p2)
        self.assertAlmostEqual(ang, math.pi / 2, places=4)

        # Straight collinear vectors: angle ~ pi
        p_straight = {"x": 0.0, "y": -1.0, "z": 0.0}
        ang_straight = angle_between_3_points(p0, p1, p_straight)
        self.assertAlmostEqual(ang_straight, math.pi, places=4)

        # Finger curl: extended finger (all aligned) gives curl near 0
        w = {"x": 0.0, "y": 0.0, "z": 0.0}
        m = {"x": 0.0, "y": 0.2, "z": 0.0}
        p = {"x": 0.0, "y": 0.4, "z": 0.0}
        d = {"x": 0.0, "y": 0.6, "z": 0.0}
        t = {"x": 0.0, "y": 0.8, "z": 0.0}
        curl_extended = compute_finger_curl(w, m, p, d, t)
        self.assertLess(curl_extended, 0.2)

    def test_08_signer_disjoint_splits(self):
        """Verify splits.json has 0% signer leakage across train, val, and test splits."""
        splits_path = PROJECT_ROOT / "dataset" / "splits.json"
        self.assertTrue(splits_path.exists())
        with open(splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)

        train_signers = set(s["signer_id"] for s in splits["train"])
        val_signers = set(s["signer_id"] for s in splits["val"])
        test_signers = set(s["signer_id"] for s in splits["test"])

        # Check disjoint sets
        self.assertEqual(len(train_signers.intersection(val_signers)), 0, "Signer leakage between train and val!")
        self.assertEqual(len(train_signers.intersection(test_signers)), 0, "Signer leakage between train and test!")
        self.assertEqual(len(val_signers.intersection(test_signers)), 0, "Signer leakage between val and test!")

    def test_09_speech_to_gloss_to_animation_integration(self):
        """Verify full pipeline: text/speech input -> ASL gloss -> verified animation status & URLs."""
        # 1. School sign test
        resp = self.client.post("/process-text", json={"text": "I am going to school"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("school", [t.lower() for t in data.get("tokens", [])])
        sign_status = data.get("sign_status", {})
        self.assertEqual(sign_status.get("school"), "verified_wlasl")

        # 2. Unsupported token fallback test
        resp_mix = self.client.post("/process-text", json={"text": "School and zebra"})
        self.assertEqual(resp_mix.status_code, 200)
        d_mix = resp_mix.json()
        # 'zebra' fingerspells: 'z', 'e', 'b', 'r', 'a'
        tokens = [t.lower() for t in d_mix.get("tokens", [])]
        self.assertIn("school", tokens)
        self.assertIn("z", tokens)
        self.assertEqual(d_mix.get("sign_status", {}).get("z"), "fingerspell")

    def test_10_temporal_model_checkpoint_integrity(self):
        """Verify the trained temporal classifier checkpoint and config load without tensor mismatches."""
        ckpt_path = MODELS_DIR / "checkpoint.pt"
        cfg_path = MODELS_DIR / "config.json"
        lbl_path = MODELS_DIR / "label_map.json"

        self.assertTrue(ckpt_path.exists(), f"Model checkpoint missing at {ckpt_path}")
        self.assertTrue(cfg_path.exists())
        self.assertTrue(lbl_path.exists())

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        model = SignTemporalClassifier(
            in_features=cfg["feature_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_classes=cfg["num_classes"],
        )
        state_dict = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict)
        model.eval()

        # Test forward pass with dummy tensor (batch=2, seq_len=60, dim=16)
        dummy_input = torch.randn(2, 60, FEATURE_DIM)
        logits = model(dummy_input)
        self.assertEqual(logits.shape, (2, cfg["num_classes"]))

    def test_11_dataset_registry_and_coverage_endpoints(self):
        """Verify dataset registry, coverage summary, and manifest endpoints return valid schemas."""
        resp_reg = self.client.get("/api/dataset-registry")
        self.assertEqual(resp_reg.status_code, 200)
        reg = resp_reg.json()
        self.assertIn("datasets", reg)
        dataset_ids = [d["id"] for d in reg["datasets"]]
        self.assertIn("wlasl_v0.3", dataset_ids)
        self.assertIn("how2sign", dataset_ids)
        self.assertIn("isl_corpus", dataset_ids)

        resp_cov = self.client.get("/api/coverage-summary")
        self.assertEqual(resp_cov.status_code, 200)
        cov = resp_cov.json()
        self.assertIn("metadata", cov)
        self.assertGreater(cov["metadata"]["total_indexed_entries"], 100)

        resp_man = self.client.get("/api/dataset-manifest")
        self.assertEqual(resp_man.status_code, 200)
        man = resp_man.json()
        self.assertIn("videos", man)

    def test_12_isl_target_language_separation(self):
        """Verify linguistic separation between ASL and ISL in sentence translation."""
        # ASL Request
        resp_asl = self.client.post("/process-text", json={"text": "I am going to school", "target_language": "ASL"})
        self.assertEqual(resp_asl.status_code, 200)
        d_asl = resp_asl.json()
        self.assertEqual(d_asl["target_language"], "ASL")
        self.assertIn("school", [t.lower() for t in d_asl["tokens"]])

        # ISL Request (querying ISL parallel corpus)
        resp_isl = self.client.post("/process-text", json={"text": "I am going to school", "target_language": "ISL"})
        self.assertEqual(resp_isl.status_code, 200)
        d_isl = resp_isl.json()
        self.assertEqual(d_isl["target_language"], "ISL")
        # In ISL parallel corpus, output is "I GO SCHOOL"
        self.assertEqual([t.upper() for t in d_isl["tokens"]], ["I", "GO", "SCHOOL"])

    def test_13_landmark_quality_audit_report(self):
        """Verify the landmark quality report exists and confirms high pass rate (>90%)."""
        quality_path = PROJECT_ROOT / "dataset" / "landmark_quality_report.json"
        self.assertTrue(quality_path.exists(), f"Quality report missing at {quality_path}")
        with open(quality_path, "r", encoding="utf-8") as f:
            q_data = json.load(f)
        meta = q_data.get("metadata", {})
        self.assertGreater(meta.get("pass_rate_percent", 0), 90.0)

    def test_14_standardized_sign_language_directory_structure(self):
        """Verify standardized dataset/sign_language/ hierarchy exists and contains expected files."""
        sl_dir = PROJECT_ROOT / "dataset" / "sign_language"
        self.assertTrue(sl_dir.exists())
        self.assertTrue((sl_dir / "raw").exists())
        self.assertTrue((sl_dir / "metadata" / "normalized_annotations.json").exists())
        self.assertTrue((sl_dir / "landmarks" / "hands").exists())
        self.assertTrue((sl_dir / "landmarks" / "body").exists())
        self.assertTrue((sl_dir / "splits" / "splits.json").exists())

        raw_count = len(list((sl_dir / "raw").glob("*.mp4")))
        self.assertGreaterEqual(raw_count, 30)

    def test_15_task_manifests_integrity(self):
        """Verify separate training task manifests exist and contain valid structures."""
        splits_dir = PROJECT_ROOT / "dataset" / "sign_language" / "splits"
        t1 = splits_dir / "task1_word_recognition_splits.json"
        t2 = splits_dir / "task2_phrase_recognition_splits.json"
        t3 = splits_dir / "task3_continuous_sentence_splits.json"
        t5 = splits_dir / "task5_motion_retrieval_manifest.json"

        for p in (t1, t2, t3, t5):
            self.assertTrue(p.exists(), f"Task manifest missing: {p}")
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.assertIn("task_name", d)


if __name__ == "__main__":
    unittest.main()
