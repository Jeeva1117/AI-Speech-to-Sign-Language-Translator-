"""Stage 4F Frontend Provenance Label Correction Tests."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_JS = ROOT / "frontend" / "app.js"
STYLE_CSS = ROOT / "frontend" / "style.css"


class TestStage4FFrontendProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_src = APP_JS.read_text(encoding="utf-8")
        cls.css_src = STYLE_CSS.read_text(encoding="utf-8")
        cls.browser_res = json.loads(
            Path(r"D:\ISL_Research_2026\experiments\stage_4F\frontend_provenance_browser_results.json").read_text(encoding="utf-8")
        )

    def test_01_misleading_labels_removed_from_frontend(self):
        self.assertNotIn("✓ ISL Verified", self.app_src)
        self.assertNotIn("Verified ISL INCLUDE Sign", self.app_src)
        self.assertNotIn("2-Hand ISL Spell", self.app_src)
        self.assertNotIn("Two-handed ISL Fingerspelling", self.app_src)
        self.assertIn("Dataset-derived · Unreviewed", self.app_src)
        self.assertIn("BANZSL Reference · Experimental", self.app_src)
        self.assertIn("Ambiguous · Review Required", self.app_src)
        self.assertIn("Unsupported · No Verified Sign", self.app_src)
        self.assertIn("Provenance Unknown", self.app_src)

    def test_02_neutral_css_for_include_unreviewed(self):
        # .chip.verified_isl_include must be styled neutrally, not grouped with green .chip.verified
        self.assertNotIn(".chip.verified, .chip.verified_wlasl, .chip.verified_isl_include", self.css_src)
        self.assertIn(".chip.prov-dataset-unreviewed", self.css_src)

    def test_03_all_provenance_display_cases_in_chrome(self):
        uc = self.browser_res["unit_cases"]
        # 1. INCLUDE unreviewed
        self.assertEqual(uc["c1_include_unreviewed"]["label"], "Dataset-derived · Unreviewed")
        self.assertIn("not validated by a qualified ISL expert", uc["c1_include_unreviewed"]["tooltip"])
        self.assertEqual(uc["c1_include_unreviewed"]["badgeClass"], "prov-dataset-unreviewed")
        # 2. BANZSL legacy override
        self.assertEqual(uc["c2_banzsl_legacy_override"]["label"], "BANZSL Reference · Experimental")
        self.assertIn("BANZSL; not verified as ISL", uc["c2_banzsl_legacy_override"]["tooltip"])
        # 3. Ambiguous
        self.assertEqual(uc["c3_ambiguous"]["label"], "Ambiguous · Review Required")
        # 4. Unsupported
        self.assertEqual(uc["c4_unsupported"]["label"], "Unsupported · No Verified Sign")
        # 5. Expert reviewed WITHOUT review record -> must NOT show Expert Reviewed
        self.assertEqual(uc["c5_expert_without_record"]["label"], "Dataset-derived · Unreviewed")
        # 6. Genuine expert reviewed WITH review record
        self.assertEqual(uc["c6_expert_with_record"]["label"], "Expert Reviewed")
        # 7. Missing provenance
        self.assertEqual(uc["c7_missing_provenance"]["label"], "Provenance Unknown")

    def test_04_live_ui_and_zero_console_errors(self):
        self.assertEqual(self.browser_res["console_errors"], [])
        self.assertEqual(self.browser_res["js_exceptions"], [])
        ui = self.browser_res["live_ui_hello_quantum"]
        self.assertIn("prov-dataset-unreviewed", ui["chip0_class"])
        self.assertIn("Dataset-derived · Unreviewed", ui["chip0_title"])
        self.assertIn("prov-banzsl-ref", ui["chip1_class"])
        self.assertIn("BANZSL Reference · Experimental", ui["chip1_title"])
        self.assertIn("Dataset-derived · Unreviewed", ui["now_playing"])
