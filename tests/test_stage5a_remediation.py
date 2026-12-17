"""
Stage 5A Remediation Regression Tests
=====================================
Covers:
  1. Legacy /speech-to-text safety: zero-byte WAV, malformed WAV, valid silence,
     low-amplitude ambient floor, corrupt WAV, valid speech WAV, >5MB oversized WAV.
  2. V3 duplicate request ID lifecycle & cancellation semantics: active 409,
     completed idempotent replay (zero duplicate Whisper / playback), cancelled 409,
     cross-session 403, bounded memory.
  3. Frontend active mic wiring (/v3/process-audio) & provenance UI banner wording
     (no misleading '2-handed ISL' fallback label).
"""

import io
import math
import struct
import sys
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
for p in (ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app  # noqa: E402
from v3.dependencies import reset_v3_container_for_tests  # noqa: E402


def _make_pcm_wav(samples_int16, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples_int16)}h", *samples_int16))
    return buf.getvalue()


class TestStage5ARemediation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.hello_wav = (ROOT / "scratch" / "audio_fixtures" / "hello.wav").read_bytes()

    def test_01_legacy_stt_empty_malformed_corrupt_oversized_and_silence(self):
        # 1. Zero-byte WAV -> backward-compatible empty_audio status, Whisper skipped
        with patch("services.speech_service.get_whisper_model", side_effect=AssertionError("Whisper must not be called on empty audio")):
            r_empty = self.client.post("/speech-to-text", files={"file": ("empty.wav", b"", "audio/wav")})
            self.assertEqual(r_empty.status_code, 200)
            b_empty = r_empty.json()
            self.assertEqual(b_empty["text"], "")
            self.assertEqual(b_empty["status"], "empty_audio")
            self.assertTrue(b_empty["whisper_skipped"])

            # 2. Malformed >=44 byte WAV header -> HTTP 422 cleanly
            r_bad_hdr = self.client.post("/speech-to-text", files={"file": ("bad.wav", b"NOT_A_RIFF_WAV_FILE_" * 8, "audio/wav")})
            self.assertEqual(r_bad_hdr.status_code, 422)

            # 3. Corrupt RIFF/WAVE header with zero frames / bad params -> HTTP 422 cleanly
            bad_wav = _make_pcm_wav([])
            r_corrupt = self.client.post("/speech-to-text", files={"file": ("zero_frames.wav", bad_wav, "audio/wav")})
            self.assertEqual(r_corrupt.status_code, 422)

            # 4. Valid pure digital silence WAV -> VAD skips Whisper cleanly
            sil_wav = _make_pcm_wav([0] * 16000)
            r_sil = self.client.post("/speech-to-text", files={"file": ("silence.wav", sil_wav, "audio/wav")})
            self.assertEqual(r_sil.status_code, 200)
            b_sil = r_sil.json()
            self.assertEqual(b_sil["text"], "")
            self.assertEqual(b_sil["status"], "silence")
            self.assertFalse(b_sil["vad_has_speech"])
            self.assertTrue(b_sil["whisper_skipped"])

            # 5. Low-amplitude steady ambient floor (~0.002) -> VAD skips Whisper cleanly
            amb_samples = [int(65 * math.sin(2 * math.pi * 110 * i / 16000)) for i in range(16000)]
            amb_wav = _make_pcm_wav(amb_samples)
            r_amb = self.client.post("/speech-to-text", files={"file": ("ambient.wav", amb_wav, "audio/wav")})
            self.assertEqual(r_amb.status_code, 200)
            self.assertEqual(r_amb.json()["text"], "")
            self.assertTrue(r_amb.json()["whisper_skipped"])

            # 6. Oversized WAV (> 5 MB cap) -> HTTP 413 cleanly
            too_big = b"RIFF" + (b"\x00" * (5 * 1024 * 1024 + 64))
            r_big = self.client.post("/speech-to-text", files={"file": ("big.wav", too_big, "audio/wav")})
            self.assertEqual(r_big.status_code, 413)

        # 7. Valid real speech fixture reaches Whisper and returns transcript
        r_ok = self.client.post("/speech-to-text", files={"file": ("hello.wav", self.hello_wav, "audio/wav")})
        self.assertEqual(r_ok.status_code, 200)
        b_ok = r_ok.json()
        self.assertEqual(b_ok["status"], "success")
        self.assertTrue(b_ok["vad_has_speech"])
        self.assertFalse(b_ok["whisper_skipped"])
        self.assertIn("hello", b_ok["text"].lower())

    def test_02_v3_duplicate_completed_cancelled_and_cross_session_semantics(self):
        c = reset_v3_container_for_tests()
        sess_a = "sess_remed_a1"
        sess_b = "sess_remed_b2"

        # 1. Completed /v3/process-audio stores AudioProcessResponseV3 & replays idempotently
        req_aud = "req_remed_aud_01"
        r1 = self.client.post(
            "/v3/process-audio",
            data={"request_id": req_aud, "session_id": sess_a, "language": "en"},
            files={"file": ("hello.wav", self.hello_wav, "audio/wav")},
        )
        self.assertEqual(r1.status_code, 200)
        b1 = r1.json()
        self.assertEqual(b1["status"], "COMPLETED")
        self.assertIn("hello", b1["raw_transcript"].lower())
        self.assertTrue(len(b1["text_pipeline"]["playback_commands"]) >= 1)

        with patch("services.speech_service.get_whisper_model", side_effect=AssertionError("Replay must not call Whisper")):
            r2 = self.client.post(
                "/v3/process-audio",
                data={"request_id": req_aud, "session_id": sess_a, "language": "en"},
                files={"file": ("hello.wav", self.hello_wav, "audio/wav")},
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.headers.get("x-idempotent-replay"), "true")
            b2 = r2.json()
            self.assertEqual(b2["request_id"], req_aud)
            self.assertEqual(b2["raw_transcript"], b1["raw_transcript"])
            # Duplicate replay must NOT re-trigger playback commands
            self.assertEqual(b2["text_pipeline"]["playback_commands"], [])

        # 2. Cross-session reuse of same request_id blocked 403
        r_cross = self.client.post(
            "/v3/process-audio",
            data={"request_id": req_aud, "session_id": sess_b, "language": "en"},
            files={"file": ("hello.wav", self.hello_wav, "audio/wav")},
        )
        self.assertEqual(r_cross.status_code, 403)
        self.assertEqual(r_cross.json()["error_code"], "E04_DUPLICATE_REQUEST")

        # 3. Cancelled request_id cannot be re-executed -> HTTP 409 E05_CANCELLED_REQUEST
        req_can = "req_remed_can_01"
        c.lifecycle.register(req_can, sess_a)
        rc = self.client.post(f"/v3/requests/{req_can}/cancel", json={"session_id": sess_a, "reason": "user_cancelled"})
        self.assertEqual(rc.status_code, 200)
        self.assertEqual(rc.json()["state"], "CANCELLED")
        r_re = self.client.post(
            "/v3/process-text",
            json={"request_id": req_can, "session_id": sess_a, "text": "Hello"},
        )
        self.assertEqual(r_re.status_code, 409)
        self.assertEqual(r_re.json()["error_code"], "E05_CANCELLED_REQUEST")

        # 4. Bounded in-memory retention verification
        self.assertLessEqual(len(c.lifecycle._records), c.lifecycle.max_entries)

    def test_03_frontend_v3_mic_and_banzsl_provenance_guards(self):
        js = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        # Active mic uses V3 endpoint + Config C constraints w/ fallback + silence guard + cancellation
        self.assertIn("/v3/process-audio", js)
        self.assertIn("autoGainControl: false", js)
        self.assertIn("OverconstrainedError", js)
        self.assertIn("SILENCE_NO_SPEECH", js)
        self.assertIn("cancelPendingAudio", js)
        self.assertIn("req_mic_", js)
        # Misleading legacy BANZSL-as-ISL banner text removed
        self.assertNotIn("2-handed ISL", js)
        self.assertIn("BANZSL Reference · Experimental fingerspelling fallback (not verified ISL)", js)

    def test_04_whisper_invocation_instrumentation_and_vad_calibration(self):
        reset_v3_container_for_tests()

        # 1. Empty, invalid, silent audio never increment whisper_invocations
        d0 = self.client.get("/v3/diagnostics/whisper").json()
        self.assertEqual(d0["whisper_invocations"], 0)

        self.client.post("/v3/process-audio", data={"request_id": "req_ins_emp1", "session_id": "sess_ins1"}, files={"file": ("e.wav", b"", "audio/wav")})
        self.client.post("/v3/process-audio", data={"request_id": "req_ins_bad1", "session_id": "sess_ins1"}, files={"file": ("b.wav", b"BAD_RIFF" * 10, "audio/wav")})
        sil_wav = _make_pcm_wav([0] * 16000)
        r_sil = self.client.post("/v3/process-audio", data={"request_id": "req_ins_sil1", "session_id": "sess_ins1"}, files={"file": ("s.wav", sil_wav, "audio/wav")})
        self.assertEqual(r_sil.status_code, 200)
        self.assertFalse(r_sil.json()["whisper_invoked"])
        self.assertEqual(r_sil.json()["result_category"], "SILENCE_NO_SPEECH")

        # 2. Brief 20ms click followed by silence must NOT pass sustained VAD hangover check
        click_samples = [0] * 4000 + [2000] * 320 + [0] * 24000
        r_clk = self.client.post("/v3/process-audio", data={"request_id": "req_ins_clk1", "session_id": "sess_ins1"}, files={"file": ("clk.wav", _make_pcm_wav(click_samples), "audio/wav")})
        self.assertEqual(r_clk.status_code, 200)
        self.assertFalse(r_clk.json()["whisper_invoked"])
        self.assertEqual(r_clk.json()["status"], "SILENCE_NO_SPEECH")

        d1 = self.client.get("/v3/diagnostics/whisper").json()
        self.assertEqual(d1["whisper_invocations"], 0)
        self.assertEqual(d1["vad_rejections"], 2)
        self.assertEqual(d1["invalid_audio_rejections"], 2)

        # 3. Valid speech fixture increments whisper_invocations by 1 and sets whisper_invoked=True
        r_sp = self.client.post("/v3/process-audio", data={"request_id": "req_ins_sp01", "session_id": "sess_ins1"}, files={"file": ("hello.wav", self.hello_wav, "audio/wav")})
        self.assertEqual(r_sp.status_code, 200)
        self.assertTrue(r_sp.json()["whisper_invoked"])
        self.assertEqual(r_sp.json()["result_category"], "SPEECH_TRANSCRIBED")

        d2 = self.client.get("/v3/diagnostics/whisper").json()
        self.assertEqual(d2["whisper_invocations"], 1)
        self.assertEqual(d2["total_audio_requests"], 5)
        # Never store raw audio payloads in diagnostic records
        for rec in d2["recent_records"]:
            self.assertNotIn("raw_audio", rec)
            self.assertNotIn("raw_transcript", rec)


if __name__ == "__main__":
    unittest.main()
