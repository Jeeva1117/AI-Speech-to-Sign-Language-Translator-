"""Stage 4E Canonical ISL Motion Registry, Fingerspelling, Orchestration & Provenance Tests."""

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_fingerspelling import get_isl_fingerspelling_word_sequence
from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_registry import (
    CanonicalISLMotionRegistry,
    analyze_transition_sequence,
    build_sign_motion_profile,
    orchestrate_sentence_motion,
)
from backend.services.isl_motion_service import get_isl_word_index


class TestStage4EMotionLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.reg = CanonicalISLMotionRegistry()
        cls.isl_index = get_isl_word_index()

    def test_01_canonical_registry_valid_and_no_duplicates(self):
        val = self.reg.validate_registry()
        self.assertTrue(val["valid"])
        self.assertEqual(val["duplicate_count"], 0)
        self.assertEqual(val["missing_source_count"], 0)
        self.assertEqual(val["invalid_validation_count"], 0)
        self.assertEqual(val["include_entries"], 262)
        self.assertEqual(val["fingerspell_entries"], 36)
        self.assertEqual(val["total_entries"], 298)
        self.assertFalse(self.reg.entries["HELLO"]["expert_validated"])

    def test_02_priority_and_oov_resolution_never_fabricates(self):
        r_gm = self.reg.resolve_gloss("GOOD MORNING")
        self.assertEqual(r_gm["resolution"], "approved_alias")
        self.assertEqual(r_gm["tokens"], ["goodmorning"])

        r_ai = self.reg.resolve_gloss("QUANTUM", fingerspell_oov=True)
        self.assertEqual(r_ai["resolution"], "fingerspelling_fallback")
        self.assertEqual(len(r_ai["tokens"]), 7)

        r_ta = self.reg.resolve_gloss("வணக்கம்", fingerspell_oov=True)
        self.assertEqual(r_ta["resolution"], "unsupported")
        self.assertEqual(r_ta["tokens"], [])

    def test_03_fingerspelling_repeated_letters_and_motion_profile(self):
        seq = get_isl_fingerspelling_word_sequence("JEEVA")
        self.assertEqual([s["char"] for s in seq], ["j", "e", "e", "v", "a"])
        self.assertTrue(seq[2]["is_repeated_letter"])
        self.assertGreater(seq[2]["repeat_lateral_shift"], 0.0)
        self.assertFalse(seq[2]["expert_validated"])

        prof = build_sign_motion_profile("hello")
        self.assertIsNotNone(prof)
        self.assertFalse(prof["expert_validated"])
        self.assertIn("stroke_frames", prof["phases"])
        self.assertTrue(prof["channels_available"]["trajectory_frames"])

    def test_04_orchestration_and_transition_analysis(self):
        plan = plan_isl_sequence("Hello student! My name is Jeeva.", self.isl_index, fingerspell_oov=True)
        orch = orchestrate_sentence_motion(plan, self.reg)
        self.assertFalse(orch["expert_validated"])
        self.assertGreater(len(orch["scheduled_items"]), 4)
        trans = analyze_transition_sequence(["hello", "goodmorning", "fs:j"])
        self.assertEqual(trans["transition_count"], 2)
        self.assertGreaterEqual(trans["max_wrist_displacement"], 0.0)

    def test_05_stage4e_artifacts_exist_on_d_drive(self):
        self.assertTrue(Path(r"D:\ISL_Research_2026\experiments\stage_4E\stage4e_eval_results.json").exists())
        self.assertTrue(Path(r"D:\ISL_Research_2026\experiments\stage_4E\stage4e_browser_results.json").exists())
        self.assertTrue(Path(r"D:\ISL_Research_2026\reports\stage_4E\stage_4E_motion_coverage.csv").exists())
