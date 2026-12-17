"""
Stage 4A Regression Tests:
  - Phase 1: Unicode/Tamil virama preservation, time ('10:30 AM'), technical/proper nouns
  - Phase 2: Multi-clause, relative clause, conditional, modality, WH, negation
  - Phase 3: Analytic Two-Bone IK integration present in frontend/app.js
  - Phase 5: Pipeline contract & honest provenance (never expert_validated=True)
"""

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_grammar import (
    english_to_isl_gloss,
    normalize_text_preserve_unicode,
    parse_english_clauses,
    plan_isl_sequence,
)
from backend.services.isl_motion_service import get_isl_word_index

ROOT = Path(__file__).resolve().parent.parent


class TestStage4AStabilization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.isl_index = get_isl_word_index()

    def test_01_tamil_virama_preserved_and_not_fake_fingerspelled(self):
        norm = normalize_text_preserve_unicode("வணக்கம் சென்னை")
        self.assertEqual(norm["flat_norm"], "வணக்கம் சென்னை")

        gloss, _ = english_to_isl_gloss("வணக்கம்")
        self.assertEqual(gloss, ["வணக்கம்"])
        self.assertNotIn("வணககம", gloss)

        plan = plan_isl_sequence("வணக்கம் சென்னை", self.isl_index, fingerspell_oov=True)
        self.assertEqual(plan["gloss_tokens"], ["வணக்கம்", "சென்னை"])
        self.assertEqual(plan["fingerspelled_words"], [])
        self.assertEqual(plan["unsupported_words"], ["வணக்கம்", "சென்னை"])

    def test_02_time_expression_preserves_am_and_colon(self):
        gloss, _ = english_to_isl_gloss("Meeting at 10:30 AM in Room 204!")
        self.assertIn("10:30", gloss)
        self.assertIn("AM", gloss)
        self.assertIn("MEETING", gloss)
        self.assertIn("ROOM", gloss)
        self.assertIn("204", gloss)

    def test_03_mixed_language_and_proper_nouns(self):
        gloss, _ = english_to_isl_gloss("Hello வணக்கம் Chennai!")
        self.assertEqual(gloss, ["HELLO", "வணக்கம்", "CHENNAI"])

    def test_04_multiclause_relative_conditional_and_modality(self):
        norm = normalize_text_preserve_unicode("I want to learn because it is important.")
        clauses = parse_english_clauses(norm)
        self.assertEqual(len(clauses), 2)

        g1, _ = english_to_isl_gloss("I want to learn because it is important.")
        # Main clause verbs must stay before BECAUSE rather than moving past subordinate clause
        self.assertLess(g1.index("WANT"), g1.index("BECAUSE"))

        g2, _ = english_to_isl_gloss("The student who came yesterday is my friend.")
        self.assertEqual(g2[0], "STUDENT")
        self.assertLess(g2.index("WHO"), g2.index("FRIEND"))

        g3, _ = english_to_isl_gloss("I would have completed the work.")
        self.assertIn("WOULD", g3)

        g4, _ = english_to_isl_gloss("If it rains, I will stay home.")
        self.assertEqual(g4[0], "IF")
        self.assertIn("STAY", g4)

    def test_05_pipeline_contract_and_honest_provenance(self):
        plan = plan_isl_sequence("Hello Quantum", self.isl_index, fingerspell_oov=True)
        self.assertEqual(plan["original_input"], "Hello Quantum")
        self.assertEqual(plan["translation_status"], "RULE_BASED_UNVALIDATED_SOV")
        self.assertFalse(plan["expert_validated"])
        self.assertEqual(plan["sign_status"]["hello"], "verified_isl_include")
        self.assertEqual(plan["sign_sources"]["hello"], "dataset_derived_include_unreviewed")
        self.assertEqual(plan["sign_status"]["quantum"], "unsupported")
        self.assertIn("quantum", plan["fingerspelled_words"])

        resp = self.client.post(
            "/v3/process-text",
            json={
                "schema_version": "3C.1.0",
                "request_id": "req_4a_prov_01",
                "session_id": "sess_4a_prov",
                "text": "வணக்கம் 10:30 AM",
                "language": "en-IN",
                "options": {"target_language": "ISL", "translation_mode": "ISL_GRAMMATICAL", "fingerspell_oov": True},
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["expert_validated"])
        self.assertIn("வணக்கம்", body["gloss_sequence"])
        self.assertIn("am", body["gloss_sequence"])

    def test_06_analytic_ik_wired_into_frontend_app_js(self):
        app_js = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        self.assertIn("class TahinAnalyticTwoBoneIK", app_js)
        self.assertIn("this._analyticIK", app_js)
        self.assertIn("getIKDiagnostics()", app_js)
