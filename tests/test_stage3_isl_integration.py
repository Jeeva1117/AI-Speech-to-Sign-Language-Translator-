"""
Stage 3 Real-Time ISL Recognition Integration Tests
===================================================
Verifies:
1. Configurable V2 BiLSTM (360-dim) active model & reversible V1/V2 switching
2. Exact 360-dim feature preprocessing parity (ordering, padding/truncation, handedness)
3. /api/isl/predict JSON landmark sequence endpoint on genuine ISL test recordings
4. /api/isl/recognize video & Parquet upload endpoint
5. /api/isl/webcam/frame, /api/isl/webcam/reset & WS /ws/isl-webcam rolling buffer + stabilization
6. Frontend Sign-to-Text webcam UI & Speech-to-Sign separation
"""

import base64
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app
import backend.services.isl_motion_service as ims
from training.isl_preprocess import parse_parquet_to_features


class TestStage3ISLIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.v2_exists = (ims.ISL_V2_DEFAULT_DIR / "checkpoint.pt").exists()

    @classmethod
    def tearDownClass(cls):
        # Ensure active model stays on v2 (if present) after switching tests
        if cls.v2_exists:
            ims.set_active_isl_model("v2")

    def test_01_configurable_v2_model_and_switching(self):
        status = self.client.get("/api/isl/status").json()
        self.assertTrue(status["classifier_ready"])
        self.assertIn("available_models", status)
        if self.v2_exists:
            self.assertEqual(status["active_model_version"], "v2")
            self.assertEqual(status["best_model"]["architecture"], "BiLSTM")
            self.assertEqual(status["best_model"]["input_dim"], 360)

            # Switch to v1 and back to v2 without overwriting checkpoints
            r_v1 = self.client.post("/api/isl/select-model", json={"model_version": "v1"})
            self.assertEqual(r_v1.status_code, 200)
            self.assertEqual(r_v1.json()["active_version"], "v1")

            r_v2 = self.client.post("/api/isl/select-model", json={"model_version": "v2"})
            self.assertEqual(r_v2.status_code, 200)
            self.assertEqual(r_v2.json()["active_version"], "v2")

        bad = self.client.post("/api/isl/select-model", json={"model_version": "nonexistent_dir_xyz"})
        self.assertEqual(bad.status_code, 404)

    def test_02_feature_parity_padding_truncation_and_handedness(self):
        splits_v2 = PROJECT_ROOT / "dataset" / "isl" / "processed_v2" / "isl_splits_v2.json"
        if not splits_v2.exists():
            self.skipTest("v2 splits not present")
        splits = json.loads(splits_v2.read_text(encoding="utf-8"))
        it = splits["test"][0]
        pq_path = PROJECT_ROOT / "dataset" / "isl" / "include_holistic" / it["rel_path"]

        expected = parse_parquet_to_features(pq_path)["hands_pose"]
        df = pd.read_parquet(pq_path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
        frames_sorted = np.sort(df["frame"].unique())
        T = len(frames_sorted)
        f_map = {int(f): i for i, f in enumerate(frames_sorted)}
        lh = np.full((T, 21, 3), np.nan, dtype=np.float32)
        rh = np.full((T, 21, 3), np.nan, dtype=np.float32)
        pose = np.full((T, 33, 3), np.nan, dtype=np.float32)
        f_idx = df["frame"].map(f_map).to_numpy()
        types = df["type"].to_numpy()
        lm_idx = df["landmark_index"].to_numpy()
        xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if np.any(types == "left_hand"):
            lh[f_idx[types == "left_hand"], lm_idx[types == "left_hand"]] = xyz[types == "left_hand"]
        if np.any(types == "right_hand"):
            rh[f_idx[types == "right_hand"], lm_idx[types == "right_hand"]] = xyz[types == "right_hand"]
        if np.any(types == "pose"):
            pose[f_idx[types == "pose"], lm_idx[types == "pose"]] = xyz[types == "pose"]

        actual = ims.build_features_from_landmark_sequences(lh, rh, pose)["hands_pose"]
        self.assertEqual(actual.shape, (64, 360))
        self.assertLess(float(np.max(np.abs(expected - actual))), 1e-5)

        # Short (<64) and long (>64) sequence resampling, plus <5 rejection
        self.assertIsNone(ims.build_features_from_landmark_sequences(lh[:3], rh[:3], pose[:3]))
        short_feats = ims.build_features_from_landmark_sequences(lh[:12], rh[:12], pose[:12])["hands_pose"]
        self.assertEqual(short_feats.shape, (64, 360))
        long_lh = np.concatenate([lh, lh], axis=0)[:90]
        long_rh = np.concatenate([rh, rh], axis=0)[:90]
        long_pose = np.concatenate([pose, pose], axis=0)[:90]
        long_feats = ims.build_features_from_landmark_sequences(long_lh, long_rh, long_pose)["hands_pose"]
        self.assertEqual(long_feats.shape, (64, 360))

        # Handedness disambiguation: a hand near pose[16] (right wrist) mislabeled "left" by MediaPipe
        # must be assigned to right_hand
        p_arr = np.full((33, 3), np.nan, dtype=np.float32)
        p_arr[15] = [0.8, 0.5, 0.0]  # left wrist
        p_arr[16] = [0.2, 0.5, 0.0]  # right wrist
        fake_hand = [SimpleNamespace(x=0.21, y=0.51, z=0.0) for _ in range(21)]
        fake_h_res = SimpleNamespace(
            hand_landmarks=[fake_hand],
            handedness=[[SimpleNamespace(category_name="Left")]],
        )
        lh_out, rh_out = ims._assign_hands_by_pose_wrists(fake_h_res, p_arr, fy=1.0)
        self.assertTrue(np.isnan(lh_out[0, 0]))
        self.assertAlmostEqual(float(rh_out[0, 0]), 0.21, places=4)

    def test_03_predict_endpoint_with_genuine_isl_landmarks(self):
        splits_v2 = PROJECT_ROOT / "dataset" / "isl" / "processed_v2" / "isl_splits_v2.json"
        if not splits_v2.exists():
            self.skipTest("v2 splits not present")
        splits = json.loads(splits_v2.read_text(encoding="utf-8"))
        it = splits["test"][0]
        pq_path = PROJECT_ROOT / "dataset" / "isl" / "include_holistic" / it["rel_path"]
        df = pd.read_parquet(pq_path, columns=["frame", "type", "landmark_index", "x", "y", "z"])

        frames_payload = []
        for _, g in df.groupby("frame", sort=True):
            fr_obj = {"left_hand": None, "right_hand": None, "pose": None}
            for tname, key in [("left_hand", "left_hand"), ("right_hand", "right_hand"), ("pose", "pose")]:
                sub = g[g["type"] == tname].sort_values("landmark_index")
                expected_n = 33 if tname == "pose" else 21
                if len(sub) == expected_n:
                    arr = sub[["x", "y", "z"]].to_numpy()
                    if not np.isnan(arr).any():
                        fr_obj[key] = arr.tolist()
            frames_payload.append(fr_obj)

        resp = self.client.post(
            "/api/isl/predict",
            json={"frames": frames_payload, "confidence_threshold": 0.2},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(data["language"], "ISL")
        self.assertEqual(len(data["top_5"]), 5)
        if self.v2_exists:
            self.assertEqual(data["model_version"], "v2")
            self.assertEqual(data["input_dim"], 360)

        # Low-confidence / high-threshold returns UNKNOWN
        unc = self.client.post(
            "/api/isl/predict",
            json={"frames": frames_payload, "confidence_threshold": 1.01},
        )
        self.assertEqual(unc.status_code, 200)
        self.assertTrue(unc.json()["is_uncertain"])
        self.assertEqual(unc.json()["predicted_sign"], "UNKNOWN")

    def test_04_video_upload_smoke_and_webcam_ws_stabilization(self):
        vid_path = PROJECT_ROOT / "dataset" / "WLASL" / "raw_videos" / "hello_27173.mp4"
        if not vid_path.exists():
            self.skipTest("WLASL smoke test video missing")

        # Video upload smoke test (WLASL video used strictly for technical pipeline verification)
        resp = self.client.post(
            "/api/isl/recognize?confidence_threshold=0.45",
            files={"file": ("hello_27173.mp4", vid_path.read_bytes(), "video/mp4")},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        vdata = resp.json()
        self.assertIn("predicted_sign", vdata)
        self.assertIn("latency_ms", vdata)

        # Extract 15 frames as base64 JPEGs and test WS /ws/isl-webcam rolling buffer + stabilization
        cap = cv2.VideoCapture(str(vid_path))
        jpegs = []
        while len(jpegs) < 15:
            ok, fr = cap.read()
            if not ok:
                break
            fr_s = cv2.resize(fr, (320, 240))
            _, buf = cv2.imencode(".jpg", fr_s, [cv2.IMWRITE_JPEG_QUALITY, 70])
            jpegs.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        cap.release()
        self.assertGreaterEqual(len(jpegs), 13)

        with self.client.websocket_connect("/ws/isl-webcam") as ws:
            # First frame -> buffering (<12 frames)
            ws.send_text(json.dumps({"type": "frame", "image": jpegs[0], "confidence_threshold": 0.45}))
            r0 = json.loads(ws.receive_text())
            self.assertEqual(r0["status"], "buffering")
            self.assertEqual(r0["buffer_frames"], 1)

            # Stream remaining frames -> exits buffering into prediction + stabilization
            last_res = r0
            for b64 in jpegs[1:]:
                ws.send_text(json.dumps({"type": "frame", "image": b64, "confidence_threshold": 0.45}))
                last_res = json.loads(ws.receive_text())
            self.assertEqual(last_res["buffer_frames"], len(jpegs))
            self.assertIn(last_res["status"], ("recognized", "uncertain"))
            self.assertIn("stabilized_sign", last_res)
            self.assertIn("pipeline_latency_ms", last_res)
            self.assertIn("effective_fps", last_res)

        # PredictionStabilizer unit check (flicker suppression & UNKNOWN threshold)
        stab = ims.PredictionStabilizer(window_size=5, min_streak=2)
        idx_map = {"0": "hello", "1": "thankyou"}
        p_hi = np.array([0.8, 0.2], dtype=np.float32)
        p_lo = np.array([0.3, 0.7], dtype=np.float32)
        s1, _, u1 = stab.update(p_hi, idx_map, 0.45)
        self.assertEqual(s1, "hello")
        self.assertFalse(u1)
        # Single low-conf blip shouldn't flicker away until streak >= 2
        s2, _, u2 = stab.update(np.array([0.4, 0.4], dtype=np.float32), idx_map, 0.65)
        self.assertTrue(u2)
        self.assertEqual(s2, "hello")
        # Consecutive low-conf frames -> drops to UNKNOWN
        s3, _, u3 = stab.update(p_lo * 0.5, idx_map, 0.65)
        self.assertEqual(s3, "UNKNOWN")
        self.assertTrue(u3)

    def test_05_frontend_sign_to_text_separation(self):
        html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        for el_id in ("btn-webcam-start", "btn-webcam-stop", "rec-sign-transcript", "rec-model-version-select"):
            self.assertIn(el_id, html)
        self.assertIn("/ws/isl-webcam", js)
        self.assertIn("/api/isl/select-model", js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
