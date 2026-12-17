"""Stage 4G Candidate Vocabulary Registry, Licensing, Promotion Guard & Technical Term Tests."""

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_candidate_registry import Stage4GCandidateVocabularyRegistry
from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_registry import CanonicalISLMotionRegistry
from backend.services.isl_motion_service import get_isl_word_index


class TestStage4GVocabularyAndBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.can_reg = CanonicalISLMotionRegistry()
        cls.cand_reg = Stage4GCandidateVocabularyRegistry(cls.can_reg)
        cls.isl_index = get_isl_word_index()

    def test_01_candidate_registry_valid_and_isolated_from_stage4e(self):
        val = self.cand_reg.validate_candidate_registry()
        self.assertTrue(val["valid"])
        self.assertEqual(val["total_candidates"], 80)
        self.assertEqual(val["expert_reviewed"], 0)
        self.assertEqual(val["duplicate_ids"], [])
        self.assertEqual(val["duplicate_expressions"], [])
        self.assertEqual(val["missing_license"], [])

        # Stage 4E canonical registry must remain untouched (298 entries)
        c_val = self.can_reg.validate_registry()
        self.assertEqual(c_val["total_entries"], 298)
        self.assertEqual(c_val["include_entries"], 262)
        self.assertEqual(c_val["banzsl_reference_entries"], 36)

    def test_02_duplicate_concept_and_promotion_guards(self):
        with self.assertRaises(ValueError):
            self.cand_reg.add_candidate({
                "concept_id": "GREET_HELLO",
                "english_expression": "Hello duplicate",
                "review_status": "EXPERT_REVIEW_PENDING",
            })
        with self.assertRaises(ValueError):
            self.cand_reg.add_candidate({
                "concept_id": "NEW_UNIQUE_ID",
                "english_expression": "hello",
                "review_status": "EXPERT_REVIEW_PENDING",
            })
        with self.assertRaises(ValueError):
            self.cand_reg.promote_to_expert_reviewed("GREET_HELLO", "")

    def test_03_technical_terms_and_unsupported_handling(self):
        p_nlp = plan_isl_sequence("Natural Language Processing and AI Agent", self.isl_index, fingerspell_oov=True)
        self.assertIn("natural language processing", p_nlp["entities"])
        self.assertIn("ai agent", p_nlp["entities"])
        self.assertFalse(p_nlp["expert_validated"])

        resp = self.client.post(
            "/v3/process-text",
            json={
                "schema_version": "3C.1.0",
                "request_id": "req_4g_01",
                "session_id": "sess_4g",
                "text": "Natural Language Processing",
                "language": "en-IN",
                "options": {"target_language": "ISL", "translation_mode": "ISL_GRAMMATICAL", "fingerspell_oov": True},
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(resp.json()["expert_validated"])

    def test_04_stage4g_reports_artifacts_exist(self):
        rep = Path(r"D:\ISL_Research_2026\reports\stage_4G")
        self.assertTrue((rep / "stage_4G_isl_source_and_licensing_register.csv").exists())
        self.assertTrue((rep / "stage_4G_vocabulary_gap_analysis.csv").exists())
        self.assertTrue((rep / "stage_4G_candidate_vocabulary_registry.csv").exists())
