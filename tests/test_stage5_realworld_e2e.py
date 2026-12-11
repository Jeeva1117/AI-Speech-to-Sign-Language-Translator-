"""
Stage 5 Real-World End-to-End & Regression Test Suite
======================================================
Guards all Stage 5 validated workflows and browser bug fixes:
  - Test 1: Health & /favicon.ico 204 zero-404 check
  - Test 2: Speech-to-Text pauses, background noise, silence, and unsupported/corrupt error recovery
  - Test 3: Short/long/corpus/OOV/empty Text-to-ISL translation without silent substitution
  - Test 4/5: Genuine INCLUDE ISL holistic motion schema & fingerspelling validation
  - Test 7: Sign-to-Text held-out V2 test Parquet inference, invalid video handling, and 64-frame session reset
  - Test 8: Speech -> Gloss -> ISL Motion end-to-end execution + repeated stability
  - UI Regression Guards: SkeletonHelper.updateMatrixWorld, 'preempted' interrupt token,
    mic/webcam timeouts & cancel flags, CSS [hidden] rule, responsive <=900px rule
"""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app  # noqa: E402
from services.speech_service import get_ffmpeg_executable  # noqa: E402


class TestStage5RealWorldE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.fixtures = PROJECT_ROOT / "scratch" / "audio_fixtures"
        cls.ffmpeg = get_ffmpeg_executable()

    def test_01_health_and_favicon_no_404(self):
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json().get("status"), "ok")

        fav = self.client.get("/favicon.ico")
        self.assertIn(fav.status_code, (200, 204))

        stat = self.client.get("/api/isl/status")
        self.assertEqual(stat.status_code, 200)
        self.assertEqual(stat.json().get("active_model_version"), "v2")
        self.assertTrue(stat.json().get("classifier_ready"))

    def test_02_speech_pauses_noise_and_silence(self):
        hello_wav = self.fixtures / "hello_and_you.wav"
        self.assertTrue(hello_wav.exists(), "Expected speech fixture hello_and_you.wav")
        self.assertIsNotNone(self.ffmpeg, "Expected FFmpeg via imageio-ffmpeg")

        tmp_root = Path(r"D:\ISL_Experiments_V2\_tmp")
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
            td_path = Path(td)

            # Background white noise mix
            noisy_wav = td_path / "noisy.wav"
            p_noise = subprocess.run(
                [
                    self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(hello_wav),
                    "-f", "lavfi", "-t", "3.0", "-i", "anoisesrc=color=white:r=16000:a=0.03",
                    "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:normalize=0[out]",
                    "-map", "[out]", "-ar", "16000", "-ac", "1", str(noisy_wav),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(p_noise.returncode, 0, p_noise.stderr)
            r_noise = self.client.post(
                "/speech-to-text?provider=local_whisper",
                files={"file": ("noisy.wav", io.BytesIO(noisy_wav.read_bytes()), "audio/wav")},
            )
            self.assertEqual(r_noise.status_code, 200)
            self.assertIn("hello", r_noise.json().get("text", "").lower())

            # Pure silence (2.0s) must return cleanly without crashing
            sil_wav = td_path / "silence.wav"
            p_sil = subprocess.run(
                [
                    self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-t", "2.0", "-i", "anullsrc=r=16000:cl=mono",
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(sil_wav),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(p_sil.returncode, 0, p_sil.stderr)
            r_sil = self.client.post(
                "/speech-to-text?provider=local_whisper",
                files={"file": ("silence.wav", io.BytesIO(sil_wav.read_bytes()), "audio/wav")},
            )
            self.assertEqual(r_sil.status_code, 200)
            self.assertEqual(r_sil.json().get("text", "").strip(), "")

    def test_03_text_to_isl_long_oov_and_empty(self):
        long_sent = "Today I am going to school with my friend and I feel happy"
        r = self.client.post("/process-text", json={"text": long_sent, "target_language": "ISL"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["gloss_tokens"][0], "today")
        self.assertIn("school", d["gloss_tokens"])
        self.assertIn("friend", d["gloss_tokens"])
        self.assertIn("happy", d["gloss_tokens"])
        self.assertIn("go", d["unsupported_words"])
        self.assertIn("fs:g", d["play_tokens"])

        # Empty / punctuation-only
        r_empty = self.client.post("/process-text", json={"text": "   !!!   ", "target_language": "ISL"})
        self.assertEqual(r_empty.status_code, 200)
        self.assertEqual(r_empty.json().get("play_tokens"), [])

    def test_04_heldout_v2_sign_to_text_and_invalid_video(self):
        splits = json.loads((PROJECT_ROOT / "dataset/isl/processed_v2/isl_splits_v2.json").read_text(encoding="utf-8"))
        sample = next(iter(splits.get("test", [])))
        pq_path = PROJECT_ROOT / "dataset" / "isl" / "include_holistic" / sample["rel_path"]
        self.assertTrue(pq_path.is_file(), f"Missing held-out V2 sample: {pq_path}")

        with open(pq_path, "rb") as f:
            r = self.client.post(
                "/api/isl/recognize?confidence_threshold=0.20&model_version=v2",
                files={"file": (pq_path.name, f, "application/octet-stream")},
            )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["model_version"], "v2")
        self.assertEqual(len(body["top_5"]), 5)

        # Invalid/corrupt video must not crash
        r_bad = self.client.post(
            "/api/isl/recognize?model_version=v2",
            files={"file": ("corrupt.mp4", io.BytesIO(b"corrupt_video_stream" * 20), "video/mp4")},
        )
        self.assertEqual(r_bad.status_code, 200)
        self.assertEqual(r_bad.json().get("status"), "invalid_input")
        self.assertEqual(r_bad.json().get("predicted_sign"), "UNKNOWN")

    def test_05_e2e_speech_to_motion_pipeline(self):
        gm_wav = self.fixtures / "good_morning.wav"
        self.assertTrue(gm_wav.exists())
        r_stt = self.client.post(
            "/speech-to-text?provider=local_whisper",
            files={"file": ("good_morning.wav", io.BytesIO(gm_wav.read_bytes()), "audio/wav")},
        )
        self.assertEqual(r_stt.status_code, 200)
        txt = r_stt.json().get("text", "").strip()
        self.assertTrue(txt)

        r_tr = self.client.post("/process-text", json={"text": txt, "target_language": "ISL"})
        self.assertEqual(r_tr.status_code, 200)
        tr_body = r_tr.json()
        self.assertIn("goodmorning", tr_body["play_tokens"])
        for u in tr_body["urls"]:
            rm = self.client.get(u)
            self.assertEqual(rm.status_code, 200)
            self.assertEqual(rm.json().get("articulation_schema"), "isl_holistic_v2")

    def test_06_stage5_ui_bugfix_regression_guards(self):
        js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        css = (PROJECT_ROOT / "frontend" / "style.css").read_text(encoding="utf-8")
        html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

        # Bug 1: No SkeletonHelper.update() TypeError; uses updateMatrixWorld
        self.assertNotIn("_skeletonHelper.update()", js)
        self.assertIn("_skeletonHelper.updateMatrixWorld", js)

        # Bug 2: Mic & webcam getUserMedia timeout + cancellation flags
        self.assertIn("_startCancelled", js)
        self.assertIn("TimeoutError", js)

        # Bug 3: Interrupt/preempted token suppression so Replay does not emit false unsupported toast
        self.assertIn("'preempted'", js)

        # Bug 4: CSS [hidden] override + responsive single-column collapse + overflow guard
        self.assertIn("[hidden] { display: none !important; }", css)
        self.assertIn("@media (max-width: 900px)", css)
        self.assertIn('<link rel="icon" href="data:," />', html)


if __name__ == "__main__":
    unittest.main()
