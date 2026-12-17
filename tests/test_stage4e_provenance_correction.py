"""Stage 4E Provenance & Motion Coverage Correction Tests."""

import unittest

from backend.services.isl_fingerspelling import (
    get_isl_alphabet_metadata,
    get_isl_fingerspelling_sequence,
)
from backend.services.isl_motion_registry import CanonicalISLMotionRegistry


class TestStage4EProvenanceCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = CanonicalISLMotionRegistry()

    def test_01_banzsl_and_isl_source_separation(self):
        fs_entry = self.reg.entries["FS:A"]
        self.assertEqual(fs_entry["source_language"], "BANZSL_REFERENCE")
        self.assertEqual(fs_entry["provenance_label"], "BANZSL_REFERENCE")
        self.assertFalse(fs_entry["expert_validated"])

        isl_entry = self.reg.entries["HELLO"]
        self.assertEqual(isl_entry["source_language"], "ISL_SOURCE_BACKED")
        self.assertEqual(isl_entry["provenance_label"], "ISL_SOURCE_BACKED")
        self.assertFalse(isl_entry["expert_validated"])

        seq = get_isl_fingerspelling_sequence("a")
        self.assertEqual(seq["source_language"], "BANZSL_REFERENCE")
        self.assertFalse(seq["isl_source_verified"])
        self.assertFalse(seq["expert_validated"])

        meta = get_isl_alphabet_metadata()
        self.assertEqual(meta["provenance_label"], "BANZSL_REFERENCE")
        self.assertFalse(meta["isl_source_verified"])

    def test_02_generic_fk_vs_sign_specific_motion_distinction(self):
        fs_entry = self.reg.entries["FS:A"]
        self.assertFalse(fs_entry["has_sign_specific_motion"])
        self.assertTrue(fs_entry["has_generic_fk_only"])
        self.assertFalse(fs_entry["has_complete_hand_config"])
        self.assertFalse(fs_entry["has_complete_trajectory"])

        isl_entry = self.reg.entries["HELLO"]
        self.assertTrue(isl_entry["has_sign_specific_motion"])
        self.assertFalse(isl_entry["has_generic_fk_only"])
        self.assertTrue(isl_entry["has_complete_hand_config"])
        self.assertTrue(isl_entry["has_complete_trajectory"])

    def test_03_corrected_separated_coverage_metrics(self):
        val = self.reg.validate_registry()
        self.assertTrue(val["valid"])
        self.assertEqual(val["invalid_provenance_count"], 0)

        cov = self.reg.compute_corrected_coverage_metrics(browser_validated_count=10)
        self.assertEqual(cov["total_registry_entries"], 298)
        self.assertEqual(cov["include_derived_isl_entries"], 262)
        self.assertEqual(cov["banzsl_reference_entries"], 36)
        self.assertEqual(cov["verified_isl_fingerspelling_entries"], 0)
        self.assertEqual(cov["entries_with_sign_specific_motion"], 262)
        self.assertEqual(cov["entries_with_generic_fk_only"], 36)
        self.assertEqual(cov["entries_with_complete_hand_config"], 262)
        self.assertEqual(cov["entries_with_complete_trajectory"], 262)
        self.assertEqual(cov["browser_validated_animations"], 10)
        self.assertEqual(cov["expert_validated_signs"], 0)

    def test_04_unsupported_and_fallback_handling(self):
        r_unk = self.reg.resolve_gloss("வணக்கம்", fingerspell_oov=True)
        self.assertEqual(r_unk["resolution"], "unsupported")
        self.assertEqual(r_unk["tokens"], [])

        r_fs = self.reg.resolve_gloss("QUANTUM", fingerspell_oov=True)
        self.assertEqual(r_fs["resolution"], "fingerspelling_fallback")
        self.assertEqual(len(r_fs["tokens"]), 7)
