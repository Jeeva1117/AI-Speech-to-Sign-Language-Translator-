"""Stage 4H Unified End-to-End ISL Translation, Provenance, Safeguard & Avatar Integration Tests."""

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_candidate_registry import Stage4GCandidateVocabularyRegistry
from backend.services.truetext_service import TrueTextNormalizer


class TestStage4HE2EIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_truetext_and_process_text_preserve_unicode_time_and_wh(self):
        tt = TrueTextNormalizer.normalize("வணக்கம் 10:30 AM")
        self.assertEqual(tt["cleaned_text"], "வணக்கம் 10:30 AM")
        self.assertEqual(tt["unicode_safe_text"], "வணக்கம் 10:30 AM")

        r1 = self.client.post("/process-text", json={"text": "What is your name?", "target_language": "ISL"})
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertEqual(d1["sentence_type"], "wh_question")
        self.assertEqual(d1["gloss_tokens"][-1], "what")
        self.assertFalse(d1["expert_validated"])
        self.assertIn("vocabulary_resolution", d1)
        self.assertIn("orchestration_plan", d1)
        self.assertEqual(d1["non_manual_markers"]["avatar_render_status"], "BLOCKED_0_MORPH_TARGETS")

        r2 = self.client.post("/process-text", json={"text": "வணக்கம் 10:30 AM", "target_language": "ISL"})
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        self.assertIn("வணக்கம்", d2["gloss_tokens"])
        self.assertIn("10:30", d2["gloss_tokens"])
        self.assertNotIn("வணக்கம்", d2["fingerspelled_words"])
        self.assertIn("வணக்கம்", d2["unsupported_words"])

    def test_02_strengthened_8_field_expert_review_guard(self):
        reg = Stage4GCandidateVocabularyRegistry()
        with self.assertRaises(ValueError):
            reg.promote_to_expert_reviewed("GREET_HELLO", "arbitrary_reviewer_string")
        with self.assertRaises(ValueError):
            reg.promote_to_expert_reviewed("GREET_HELLO", {"review_id": "R1", "reviewer_ref": "EXP-1"})
        with self.assertRaises(ValueError):
            reg.promote_to_expert_reviewed("GREET_HELLO", {
                "review_id": "R1", "reviewer_ref": "EXP-1", "reviewer_qualification": "Deaf Linguist",
                "review_date": "2026-12-17", "consent_status": "consented", "decision": "REJECT",
                "concept_id": "GREET_HELLO", "evidence_ref": "sheet_r1",
            })

    def test_03_ws_realtime_and_sign_to_text_intact(self):
        with self.client.websocket_connect("/ws/realtime") as ws:
            ws.send_json({"type": "text", "text": "Hello! What is your name?", "target_language": "ISL", "translation_mode": "ISL_GRAMMATICAL"})
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "animations")
            self.assertFalse(msg["expert_validated"])
            self.assertEqual(msg["sentence_type"], "wh_question")
            self.assertIn("orchestration_plan", msg)

        st = self.client.get("/api/isl/status")
        self.assertEqual(st.status_code, 200)
        self.assertEqual(st.json()["active_model_version"], "v2")

    def test_04_browser_e2e_evidence_verified(self):
        res_path = Path(r"D:\ISL_Research_2026\experiments\stage_4H\stage4h_e2e_results.json")
        self.assertTrue(res_path.exists())
        d = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(len(d["api_15_cases"]), 15)
        self.assertEqual(len(d["browser_captures"]), 7)
        self.assertTrue(d["cancel_stops_playback"])
        self.assertEqual(d["console_errors"], [])
        self.assertEqual(d["js_exceptions"], [])
        for bc in d["browser_captures"]:
            ss = bc["diag"]["signing_space"]
            self.assertFalse(ss["leftTorsoClipped"])
            self.assertFalse(ss["rightTorsoClipped"])
            self.assertNotIn("ISL Verified", bc["diag"]["now_playing"])
