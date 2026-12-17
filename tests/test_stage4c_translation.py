"""Stage 4C Translation Engine, Linguistic Structure, Context & Provenance Tests."""

import unittest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_grammar import english_to_isl_gloss, plan_isl_sequence
from backend.services.isl_motion_service import get_isl_word_index


class TestStage4CTranslation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.isl_index = get_isl_word_index()

    def test_01_simple_tense_question_negation(self):
        p_simp = plan_isl_sequence("She likes music.", self.isl_index)
        self.assertEqual(p_simp["isl_gloss_sequence"], ["she", "music", "like"])
        self.assertEqual(p_simp["sentence_type"], "declarative")
        self.assertFalse(p_simp["expert_validated"])

        p_fut = plan_isl_sequence("I will study tomorrow.", self.isl_index)
        self.assertEqual(p_fut["isl_gloss_sequence"][0], "tomorrow")
        self.assertEqual(p_fut["modal_information"]["tense_aspect"], "future")

        p_wh = plan_isl_sequence("Where do you live?", self.isl_index)
        self.assertEqual(p_wh["isl_gloss_sequence"][-1], "where")
        self.assertEqual(p_wh["question_markers"]["question_type"], "wh")

        p_yn = plan_isl_sequence("Are you a student?", self.isl_index)
        self.assertEqual(p_yn["question_markers"]["question_type"], "yes_no")

        p_neg = plan_isl_sequence("She does not like coffee.", self.isl_index)
        self.assertEqual(p_neg["isl_gloss_sequence"], ["she", "coffee", "like", "not"])
        self.assertTrue(p_neg["negation"]["has_negation"])

    def test_02_conditional_multiclause_and_technical_terms(self):
        p_cond = plan_isl_sequence("If it rains, I will stay home.", self.isl_index)
        self.assertEqual(p_cond["sentence_type"], "conditional")
        self.assertEqual(p_cond["isl_gloss_sequence"][0], "if")

        p_mc = plan_isl_sequence("I am learning AI because I want to become an AI engineer.", self.isl_index)
        self.assertEqual(p_mc["sentence_type"], "multi_clause")
        self.assertEqual(len(p_mc["clauses"]), 2)

        p_tech = plan_isl_sequence("Artificial Intelligence and Machine Learning", self.isl_index)
        self.assertIn("artificial intelligence", p_tech["entities"])
        self.assertIn("machine learning", p_tech["entities"])
        self.assertEqual(p_tech["stage4c_translation_status"], "UNSUPPORTED_CONTENT")

    def test_03_context_disambiguation_and_multisentence_isolation(self):
        p_amb = plan_isl_sequence("I saw a bat.", self.isl_index)
        self.assertTrue(any(c["status"] == "ambiguous_unresolved" and c["word"] == "bat" for c in p_amb["context_disambiguation"]))

        p_fly = plan_isl_sequence("The bat is flying.", self.isl_index)
        self.assertTrue(any(c["status"] == "disambiguated_by_context" and c["resolved_sense"] == "bat_animal" for c in p_fly["context_disambiguation"]))

        p_right = plan_isl_sequence("She is right. Turn right.", self.isl_index)
        senses = [c["resolved_sense"] for c in p_right["context_disambiguation"] if c["word"] == "right"]
        self.assertIn("right_correct", senses)
        self.assertIn("right_direction", senses)

    def test_04_unicode_time_and_api_compatibility(self):
        g, _ = english_to_isl_gloss("Meeting at 10:30 AM in Room 204! வணக்கம்")
        self.assertIn("10:30", g)
        self.assertIn("AM", g)
        self.assertIn("வணக்கம்", g)

        resp = self.client.post(
            "/v3/process-text",
            json={
                "schema_version": "3C.1.0",
                "request_id": "req_4c_test_01",
                "session_id": "sess_4c_test",
                "text": "Hello student! What is your name?",
                "language": "en-IN",
                "options": {"target_language": "ISL", "translation_mode": "ISL_GRAMMATICAL", "fingerspell_oov": True},
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["expert_validated"])
        self.assertIn("hello", body["gloss_sequence"])
