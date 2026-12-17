"""Stage 4F Linguistic Validation, Semantic Roles, Negation Subtypes, Ambiguity & Provenance Tests."""

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_registry import CanonicalISLMotionRegistry, orchestrate_sentence_motion
from backend.services.isl_motion_service import get_isl_word_index


class TestStage4FLinguisticValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.isl_index = get_isl_word_index()
        cls.reg = CanonicalISLMotionRegistry()

    def test_01_semantic_roles_entities_and_technical_terms(self):
        p = plan_isl_sequence(
            "I will study artificial intelligence in Chennai tomorrow.",
            self.isl_index,
            fingerspell_oov=True,
        )
        self.assertEqual(p["modal_information"]["tense_aspect"], "future")
        self.assertIn("Chennai", p["entities"])
        self.assertIn("Chennai", p["proper_nouns"])
        self.assertIn("Chennai", p["locations"])
        self.assertIn("artificial intelligence", p["entities"])
        self.assertFalse(p["expert_validated"])

    def test_02_negation_subtypes_and_wh_when_question(self):
        p_never = plan_isl_sequence("He never drinks coffee.", self.isl_index)
        self.assertIn("NEVER", p_never["negation"]["subtypes"])
        self.assertIn("headshake_negation", p_never["non_manual_markers"]["planned_markers"])

        p_notyet = plan_isl_sequence("I have not yet completed the work.", self.isl_index)
        self.assertIn("NOT_YET", p_notyet["negation"]["subtypes"])

        p_when = plan_isl_sequence("When will you come?", self.isl_index)
        self.assertEqual(p_when["sentence_type"], "wh_question")
        self.assertEqual(p_when["isl_gloss_sequence"][-1], "when")
        self.assertIn("furrowed_brows_wh", p_when["non_manual_markers"]["planned_markers"])

    def test_03_ten_word_ambiguity_and_inflections(self):
        p_play = plan_isl_sequence("She plays guitar music.", self.isl_index)
        self.assertTrue(any(c["resolved_sense"] == "play_instrument_media" for c in p_play["context_disambiguation"]))

        p_run = plan_isl_sequence("Run the Python script.", self.isl_index)
        self.assertTrue(any(c["resolved_sense"] == "run_execute_software" for c in p_run["context_disambiguation"]))

        p_bat = plan_isl_sequence("I saw a bat.", self.isl_index)
        self.assertTrue(any(c["status"] == "ambiguous_unresolved" for c in p_bat["context_disambiguation"]))
        self.assertIn("unresolved_lexical_ambiguity:bat", p_bat["unresolved_linguistic_decisions"])

    def test_04_nmm_honesty_provenance_and_orchestration_compat(self):
        p = plan_isl_sequence("Are you a student?", self.isl_index)
        self.assertEqual(p["non_manual_markers"]["avatar_render_status"], "BLOCKED_0_MORPH_TARGETS")
        self.assertIn("raised_eyebrows_yn", p["non_manual_markers"]["planned_markers"])
        for vr in p["vocabulary_resolution"]:
            self.assertNotEqual(vr.get("provenance"), "EXPERT_REVIEWED")

        orch = orchestrate_sentence_motion(p, self.reg)
        self.assertFalse(orch["expert_validated"])
        self.assertGreaterEqual(len(orch["scheduled_items"]), 2)

        resp = self.client.post(
            "/v3/process-text",
            json={
                "schema_version": "3C.1.0",
                "request_id": "req_4f_01",
                "session_id": "sess_4f",
                "text": "When will you come? வணக்கம்",
                "language": "en-IN",
                "options": {"target_language": "ISL", "translation_mode": "ISL_GRAMMATICAL", "fingerspell_oov": True},
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(resp.json()["expert_validated"])

    def test_05_stage4f_corpus_and_results_on_d_drive(self):
        self.assertTrue(Path(r"D:\ISL_Research_2026\reports\stage_4F\stage_4F_evaluation_corpus.csv").exists())
        self.assertTrue(Path(r"D:\ISL_Research_2026\experiments\stage_4F\stage4f_eval_results.json").exists())
