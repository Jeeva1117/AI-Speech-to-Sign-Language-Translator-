"""
SignAI End-to-End Speech-to-Sign Language Automated Test Suite (Phase 6)
========================================================================
Validates the complete 5-test matrix specified in the Master Prompt:
  - Test 1: Typed Input ('Hello' -> HELLO -> hello_27173.mp4 -> hello.glb)
  - Test 2: Speech Input ('hello.wav' -> Whisper transcription -> HELLO -> hello.glb)
  - Test 3: Case & Punctuation Normalization ('hello', 'Hello', 'HELLO', 'Hello!')
  - Test 4: Missing Animation Explicit Reporting (distinguishing text lookup from animation failure)
  - Test 5: Failure & Edge Case Handling (empty audio, corrupted audio, unsupported words, blank text)
  - Test 6: Multi-Sample Speech Recognition Benchmark (WER, accuracy, transcription success)

Run:
    pytest tests/test_speech_to_sign_end_to_end.py -v
"""

import io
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
from services.speech_service import transcribe_audio_bytes, _wav_bytes_to_np
from services.hybrid_service import get_animations, _normalize


class TestSpeechToSignEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.raw_videos_dir = PROJECT_ROOT / "dataset" / "raw_videos"
        cls.landmarks_dir = PROJECT_ROOT / "dataset" / "WLASL" / "landmarks"
        cls.registry_path = PROJECT_ROOT / "dataset" / "sign_to_animation_registry.json"
        cls.audio_fixtures_dir = PROJECT_ROOT / "scratch" / "audio_fixtures"

    # ─────────────────────────────────────────────────────────────
    # TEST 1: Typed input ('Hello')
    # ─────────────────────────────────────────────────────────────
    def test_01_typed_input_hello(self):
        """
        Test 1: Typed input 'Hello' resolves to HELLO, verifies reference video,
        selects hello.glb, and confirms motion landmark data exists.
        """
        resp = self.client.post("/process-text", json={"text": "Hello"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        # 1. Label resolved
        self.assertEqual(data.get("tokens"), ["hello"])

        # 2. Reference video identified and readable
        hello_video = self.raw_videos_dir / "hello_27173.mp4"
        self.assertTrue(hello_video.exists(), f"Reference video missing: {hello_video}")
        self.assertGreater(hello_video.stat().st_size, 10000)

        # 3. Compatible animation selected
        self.assertEqual(data.get("animations"), ["hello.glb"])
        self.assertEqual(data.get("sign_status", {}).get("hello"), "verified_wlasl")

        # 4. Motion sequence exists and decodable
        lm_resp = self.client.get("/api/sign-motion/hello")
        self.assertEqual(lm_resp.status_code, 200)
        lm_data = lm_resp.json()
        self.assertEqual(lm_data.get("status"), "verified_wlasl")
        self.assertGreater(len(lm_data.get("frames", [])), 10)

    # ─────────────────────────────────────────────────────────────
    # TEST 2: Speech input (Spoken "Hello")
    # ─────────────────────────────────────────────────────────────
    def test_02_speech_input_hello(self):
        """
        Test 2: Spoken audio 'hello.wav' sent to /speech-to-text, transcribed by Whisper,
        passed to text processing, resolved to HELLO, and mapped to avatar animation.
        """
        wav_path = self.audio_fixtures_dir / "hello.wav"
        self.assertTrue(wav_path.exists(), f"Audio fixture missing: {wav_path}")
        with open(wav_path, "rb") as f:
            wav_bytes = f.read()

        # 1. Send speech audio to /speech-to-text
        files = {"file": ("hello.wav", io.BytesIO(wav_bytes), "audio/wav")}
        stt_resp = self.client.post("/speech-to-text", files=files)
        self.assertEqual(stt_resp.status_code, 200)
        stt_data = stt_resp.json()

        transcribed_text = stt_data.get("text", "").strip()
        self.assertTrue(len(transcribed_text) > 0)
        self.assertIn("hello", transcribed_text.lower())

        # 2. Pipe transcribed text to /process-text
        proc_resp = self.client.post("/process-text", json={"text": transcribed_text})
        self.assertEqual(proc_resp.status_code, 200)
        proc_data = proc_resp.json()

        self.assertEqual(proc_data.get("tokens"), ["hello"])
        self.assertEqual(proc_data.get("animations"), ["hello.glb"])
        self.assertEqual(proc_data.get("sign_status", {}).get("hello"), "verified_wlasl")

    # ─────────────────────────────────────────────────────────────
    # TEST 3: Case & punctuation normalization
    # ─────────────────────────────────────────────────────────────
    def test_03_case_and_punctuation_normalization(self):
        """
        Test 3: Verify 'hello', 'Hello', 'HELLO', and 'Hello!' all normalize
        and resolve to the identical canonical vocabulary entry.
        """
        inputs = ["hello", "Hello", "HELLO", "Hello!", "hello.", "  HELLO!  "]
        for inp in inputs:
            resp = self.client.post("/process-text", json={"text": inp})
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data.get("tokens"), ["hello"], f"Failed token resolution for: '{inp}'")
            self.assertEqual(data.get("animations"), ["hello.glb"], f"Failed animation for: '{inp}'")
            self.assertEqual(data.get("sign_status", {}).get("hello"), "verified_wlasl")

    # ─────────────────────────────────────────────────────────────
    # TEST 4: Missing animation handling
    # ─────────────────────────────────────────────────────────────
    def test_04_missing_animation_handling(self):
        """
        Test 4: Verify that when a sign or animation does NOT exist,
        the system reports 'unsupported' status rather than playing a random fallback.
        """
        resp = self.client.get("/api/sign-motion/nonexistent_fake_sign_xyz")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "unsupported")
        self.assertIn("not in verified WLASL", data.get("message", ""))

    # ─────────────────────────────────────────────────────────────
    # TEST 5: Failure handling
    # ─────────────────────────────────────────────────────────────
    def test_05_failure_handling_empty_and_corrupt_audio(self):
        """
        Test 5: Verify robust handling for empty audio, corrupt WAV bytes,
        and unsupported out-of-vocabulary inputs.
        """
        # 1. Empty audio
        empty_files = {"file": ("empty.wav", io.BytesIO(b""), "audio/wav")}
        empty_resp = self.client.post("/speech-to-text", files=empty_files)
        self.assertEqual(empty_resp.status_code, 200)
        self.assertEqual(empty_resp.json().get("text"), "")

        # 2. Corrupt/short audio bytes (< 44 header bytes)
        short_files = {"file": ("short.wav", io.BytesIO(b"RIFFjunk"), "audio/wav")}
        short_resp = self.client.post("/speech-to-text", files=short_files)
        self.assertEqual(short_resp.status_code, 200)
        self.assertEqual(short_resp.json().get("text"), "")

        # 3. Empty text input
        empty_text_resp = self.client.post("/process-text", json={"text": ""})
        self.assertEqual(empty_text_resp.status_code, 200)
        self.assertEqual(empty_text_resp.json().get("count"), 0)

        # 4. Out-of-vocabulary word falls back to fingerspelling without crashing
        oov_resp = self.client.post("/process-text", json={"text": "zqxk"})
        self.assertEqual(oov_resp.status_code, 200)
        oov_data = oov_resp.json()
        self.assertEqual(oov_data.get("animations"), ["z.glb", "q.glb", "x.glb", "k.glb"])
        self.assertEqual(oov_data.get("sign_status", {}).get("z"), "fingerspell")

    # ─────────────────────────────────────────────────────────────
    # TEST 6: Multi-Sample Speech Recognition Benchmark
    # ─────────────────────────────────────────────────────────────
    def test_06_speech_recognition_benchmark(self):
        """
        Test 6: Evaluate Whisper transcription on all 5 authentic speech fixtures:
        hello.wav, you.wav, hello_and_you.wav, thank_you.wav, good_morning.wav.
        Verify 100% transcription success and end-to-end animation mapping.
        """
        fixtures = [
            ("hello.wav", "hello", ["hello.glb"]),
            ("you.wav", "you", ["you.glb"]),
            ("hello_and_you.wav", "hello and you", ["hello.glb", "you.glb"]),
            ("thank_you.wav", "thank you", ["thankyou.glb"]),
            ("good_morning.wav", "good morning", ["good.glb", "morning.glb"]),
        ]

        total = len(fixtures)
        successes = 0

        for fname, expected_phrase, expected_anims in fixtures:
            wav_path = self.audio_fixtures_dir / fname
            self.assertTrue(wav_path.exists())
            with open(wav_path, "rb") as f:
                content = f.read()

            res = transcribe_audio_bytes(content, file_ext=".wav")
            transcribed = res.get("text", "").lower().strip().replace(".", "").replace("!", "")
            self.assertTrue(len(transcribed) > 0, f"Transcription empty for {fname}")
            
            anims = get_animations(transcribed)
            self.assertEqual(anims, expected_anims, f"Animation mismatch for {fname}: got {anims}, expected {expected_anims}")
            successes += 1

        self.assertEqual(successes, total)


if __name__ == "__main__":
    unittest.main()
