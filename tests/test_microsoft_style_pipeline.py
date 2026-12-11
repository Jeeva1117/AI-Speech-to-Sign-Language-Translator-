"""
Microsoft Research / ProDeaf Architecture Validation Test Suite
===============================================================
Comprehensive automated test suite validating the 10-phase architecture:
  - Provider-Based Speech Recognition (Local Whisper + Azure Speech Fallback)
  - Microsoft TrueText Disfluency & Repetition Cleaning
  - Context-Aware ASL Translation Planning (Grammatical ASL vs Word-by-Word Demo)
  - Explicit Supported-Vocabulary Checking & Missing Sign Reporting
  - Microsoft-Style Multi-Stage Pipeline Telemetry & Observability
  - Matrix Tests A through E (Hello, Typed Hello, Thank You, Multi-word, Unsupported)
"""

import io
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
from services.speech_provider import (
    get_speech_provider,
    LocalWhisperProvider,
    AzureSpeechProvider,
    SpeechRecognitionResult
)
from services.truetext_service import TrueTextNormalizer, ContextAwareTranslationPlanner
from services.pipeline_telemetry import PipelineTelemetryTracker


class TestMicrosoftStylePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.audio_fixtures_dir = PROJECT_ROOT / "scratch" / "audio_fixtures"
        cls.landmarks_dir = PROJECT_ROOT / "dataset" / "WLASL" / "landmarks"
        cls.raw_videos_dir = PROJECT_ROOT / "dataset" / "raw_videos"

    # ─────────────────────────────────────────────────────────────
    # 1. SPEECH RECOGNITION PROVIDER INTERFACE (PHASE 3)
    # ─────────────────────────────────────────────────────────────
    def test_01_speech_provider_factory_and_providers_endpoint(self):
        """Verify provider factory returns LocalWhisperProvider by default and /api/speech-providers lists both."""
        provider = get_speech_provider("auto")
        self.assertIsInstance(provider, LocalWhisperProvider)
        self.assertEqual(provider.provider_name, "local_whisper")

        resp = self.client.get("/api/speech-providers")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        providers = {p["id"]: p for p in data.get("providers", [])}
        self.assertIn("local_whisper", providers)
        self.assertIn("azure_speech", providers)
        self.assertTrue(providers["local_whisper"]["configured"])
        self.assertEqual(data.get("active_default"), "local_whisper")

    def test_02_azure_speech_provider_graceful_fallback(self):
        """Verify AzureSpeechProvider falls back gracefully to LocalWhisper when unconfigured."""
        azure_provider = AzureSpeechProvider(speech_key="", speech_region="")
        self.assertFalse(azure_provider.is_configured())

        # Test empty audio handling
        res_empty = azure_provider.transcribe(b"")
        self.assertEqual(res_empty.status, "empty_audio")

        # Test transcription with audio fixture
        wav_path = self.audio_fixtures_dir / "hello.wav"
        self.assertTrue(wav_path.exists())
        with open(wav_path, "rb") as f:
            audio_bytes = f.read()

        result = azure_provider.transcribe(audio_bytes)
        self.assertIn("hello", result.text.lower())
        self.assertEqual(result.status, "success")
        self.assertEqual(result.provider, "local_whisper")  # fell back cleanly
        self.assertIsNotNone(result.raw_details)
        self.assertEqual(result.raw_details.get("fallback_from"), "azure_speech")

    # ─────────────────────────────────────────────────────────────
    # 2. MICROSOFT TRUETEXT ENGINE (PHASE 4)
    # ─────────────────────────────────────────────────────────────
    def test_03_truetext_disfluency_removal(self):
        """Verify TrueText strips conversational fillers (um, uh, like, you know)."""
        raw_inputs = [
            ("um hello", "hello", ["um"]),
            ("uh good morning", "good morning", ["uh"]),
            ("hello like you know help", "hello help", ["like", "you know"]),
            ("um uh hello er world", "hello world", ["um", "uh", "er"]),
        ]
        for raw, expected_clean, expected_stripped in raw_inputs:
            cleaned, stripped = TrueTextNormalizer.clean_disfluencies(raw)
            self.assertEqual(cleaned, expected_clean)
            for s in expected_stripped:
                self.assertIn(s, stripped)

    def test_04_truetext_stutter_and_repetition_removal(self):
        """Verify TrueText removes word and phrase repetitions / false starts."""
        test_cases = [
            ("hello hello", "hello"),
            ("good good morning", "good morning"),
            ("thank you thank you", "thank you"),
            ("I want I want water", "I want water"),
        ]
        for raw, expected_clean in test_cases:
            cleaned, removed = TrueTextNormalizer.remove_immediate_repetitions(raw)
            self.assertEqual(cleaned, expected_clean)
            self.assertGreater(len(removed), 0)

    def test_05_truetext_full_normalization(self):
        """Verify combined TrueText normalization pipeline."""
        raw = "Um, hello... hello! You know, thank you thank you."
        res = TrueTextNormalizer.normalize(raw)
        self.assertIn("hello", res["cleaned_text"].lower())
        self.assertIn("thank you", res["cleaned_text"].lower())
        self.assertTrue(res["has_corrections"])
        self.assertGreater(len(res["disfluencies_removed"]), 0)

    # ─────────────────────────────────────────────────────────────
    # 3. TRANSLATION MODES & VOCABULARY AUDIT (PHASE 4 & 5)
    # ─────────────────────────────────────────────────────────────
    def test_06_translation_modes_grammatical_vs_demo(self):
        """Verify distinction between ASL Grammatical mode and Word-by-Word Demo mode."""
        sentence = "I am going to school"

        # 1. ASL Grammatical mode: copula 'am', preposition 'to' dropped; verb lemmatized; pronoun mapped
        resp_gram = self.client.post("/process-text", json={
            "text": sentence,
            "translation_mode": "ASL_GRAMMATICAL"
        })
        self.assertEqual(resp_gram.status_code, 200)
        data_gram = resp_gram.json()
        self.assertEqual(data_gram["translation_mode"], "ASL_GRAMMATICAL")
        self.assertIn("me", data_gram["tokens"])
        self.assertIn("go", data_gram["tokens"])
        self.assertIn("school", data_gram["tokens"])
        self.assertNotIn("am", data_gram["tokens"])
        self.assertNotIn("to", data_gram["tokens"])

        # 2. Word-by-Word Demo mode: verbatim token sequencing
        resp_demo = self.client.post("/process-text", json={
            "text": sentence,
            "translation_mode": "WORD_BY_WORD_DEMO"
        })
        self.assertEqual(resp_demo.status_code, 200)
        data_demo = resp_demo.json()
        self.assertEqual(data_demo["translation_mode"], "WORD_BY_WORD_DEMO")
        self.assertEqual(data_demo["tokens"], ["i", "am", "going", "to", "school"])

    def test_07_unsupported_vocabulary_explicit_reporting(self):
        """Verify unsupported vocabulary is explicitly flagged and never triggers random gestures."""
        resp = self.client.post("/process-text", json={"text": "xyznonexistentword123"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        sign_status = data.get("sign_status", {})
        # Single characters fingerspell, or marked unsupported
        for tok, stat in sign_status.items():
            self.assertIn(stat, ("unsupported", "fingerspell"))
            self.assertNotEqual(stat, "verified_wlasl")

    # ─────────────────────────────────────────────────────────────
    # 4. STRUCTURED TELEMETRY & OBSERVABILITY (PHASE 7)
    # ─────────────────────────────────────────────────────────────
    def test_08_pipeline_telemetry_structure(self):
        """Verify all 6 pipeline stages are tracked with latency, status, and metadata."""
        resp = self.client.post("/process-text", json={"text": "Hello"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertIn("telemetry", data)
        telem = data["telemetry"]
        self.assertIn("trace_id", telem)
        self.assertGreater(telem["total_latency_ms"], 0.0)

        stage_ids = [s["stage_id"] for s in telem.get("stages", [])]
        self.assertIn("STAGE_3_TRUETEXT_NORMALIZATION", stage_ids)
        self.assertIn("STAGE_4_CONTEXT_TRANSLATION", stage_ids)
        self.assertIn("STAGE_5_ASSET_VERIFICATION", stage_ids)
        self.assertIn("STAGE_6_AVATAR_DISPATCH", stage_ids)

        # Inspect asset verification stage
        stage_5 = next(s for s in telem["stages"] if s["stage_id"] == "STAGE_5_ASSET_VERIFICATION")
        self.assertEqual(stage_5["status"], "success")
        assets = stage_5["details"].get("assets", [])
        self.assertGreater(len(assets), 0)
        self.assertEqual(assets[0]["token"], "hello")
        self.assertEqual(assets[0]["status"], "verified_wlasl")
        self.assertEqual(assets[0]["signing_space"], "verified_front_space_z_positive")

    # ─────────────────────────────────────────────────────────────
    # 5. MATRIX END-TO-END TESTS (PHASE 9: TESTS A TO E)
    # ─────────────────────────────────────────────────────────────
    def test_09_matrix_test_a_speak_hello(self):
        """Test A: Speak 'Hello' -> Audio captured -> Whisper transcript -> HELLO -> hello.glb -> motion sequence."""
        wav_path = self.audio_fixtures_dir / "hello.wav"
        with open(wav_path, "rb") as f:
            wav_bytes = f.read()

        files = {"file": ("hello.wav", io.BytesIO(wav_bytes), "audio/wav")}
        stt_resp = self.client.post("/speech-to-text", files=files)
        self.assertEqual(stt_resp.status_code, 200)
        stt_data = stt_resp.json()
        self.assertIn("hello", stt_data["text"].lower())

        # Telemetry stages in STT
        stt_stages = [s["stage_id"] for s in stt_data["telemetry"]["stages"]]
        self.assertIn("STAGE_1_AUDIO_CAPTURED", stt_stages)
        self.assertIn("STAGE_2_SPEECH_RECOGNITION", stt_stages)

        # Dispatch to text processor
        proc_resp = self.client.post("/process-text", json={"text": stt_data["text"]})
        self.assertEqual(proc_resp.status_code, 200)
        proc_data = proc_resp.json()
        self.assertEqual(proc_data["tokens"], ["hello"])
        self.assertEqual(proc_data["animations"], ["hello.glb"])
        self.assertEqual(proc_data["sign_status"]["hello"], "verified_wlasl")

        # Verify motion data
        motion_resp = self.client.get("/api/sign-motion/hello")
        self.assertEqual(motion_resp.status_code, 200)
        motion_data = motion_resp.json()
        self.assertEqual(motion_data["status"], "verified_wlasl")
        self.assertGreater(len(motion_data["frames"]), 0)

    def test_10_matrix_test_b_type_hello(self):
        """Test B: Type 'Hello' -> identical sign-selection and animation delivery without STT."""
        proc_resp = self.client.post("/process-text", json={"text": "Hello"})
        self.assertEqual(proc_resp.status_code, 200)
        proc_data = proc_resp.json()
        self.assertEqual(proc_data["tokens"], ["hello"])
        self.assertEqual(proc_data["animations"], ["hello.glb"])
        self.assertEqual(proc_data["sign_status"]["hello"], "verified_wlasl")

    def test_11_matrix_test_c_speak_thank_you_phrase(self):
        """Test C: Speak 'Thank you' -> verified phrase-level mapping THANK_YOU / thankyou.glb."""
        wav_path = self.audio_fixtures_dir / "thank_you.wav"
        with open(wav_path, "rb") as f:
            wav_bytes = f.read()

        files = {"file": ("thank_you.wav", io.BytesIO(wav_bytes), "audio/wav")}
        stt_resp = self.client.post("/speech-to-text", files=files)
        self.assertEqual(stt_resp.status_code, 200)
        stt_data = stt_resp.json()
        self.assertIn("thank", stt_data["text"].lower())

        proc_resp = self.client.post("/process-text", json={"text": stt_data["text"]})
        self.assertEqual(proc_resp.status_code, 200)
        proc_data = proc_resp.json()
        self.assertEqual(proc_data["tokens"], ["thankyou"])
        self.assertEqual(proc_data["animations"], ["thankyou.glb"])
        self.assertEqual(proc_data["sign_status"]["thankyou"], "verified_procedural")

    def test_12_matrix_test_d_multi_word_sentence(self):
        """Test D: Speak multi-word sentence -> tokenization, TrueText cleaning, ordered playback."""
        raw = "um hello and you"
        proc_resp = self.client.post("/process-text", json={"text": raw})
        self.assertEqual(proc_resp.status_code, 200)
        proc_data = proc_resp.json()

        # TrueText strips 'um' and ASL grammar drops stop word 'and'
        self.assertEqual(proc_data["truetext"]["disfluencies_removed"], ["um"])
        self.assertEqual(proc_data["tokens"], ["hello", "you"])
        self.assertEqual(proc_data["animations"], ["hello.glb", "you.glb"])

    def test_13_matrix_test_e_unsupported_vocabulary_report(self):
        """Test E: Unsupported vocabulary -> reports missing sign clearly instead of random gesture."""
        proc_resp = self.client.post("/process-text", json={"text": "quantum"})
        self.assertEqual(proc_resp.status_code, 200)
        proc_data = proc_resp.json()
        # 'quantum' is not in dictionary; falls back to fingerspell or unsupported
        status_values = set(proc_data["sign_status"].values())
        self.assertTrue("fingerspell" in status_values or "unsupported" in status_values)
        self.assertNotIn("verified_wlasl", status_values)


if __name__ == "__main__":
    unittest.main()
