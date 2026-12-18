import math
import unittest

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_motion_service import (
    ENABLE_ONE_EURO_TEST_PHRASES,
    ENABLE_PALM_CONTINUITY_GUARD,
    TEST_STABILITY_GLOSSES,
    get_isl_motion_sequence,
)

APPROVED_9 = {
    "hello",
    "thankyou",
    "goodmorning",
    "howareyou",
    "you",
    "happy",
    "school",
    "doctor",
    "book",
}
EXCLUDED_7 = ["student", "i", "friend", "tomorrow", "yesterday", "teacher", "today"]


class TestStage4Step5ControlledRollout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_exact_nine_concept_allowlist(self):
        self.assertTrue(ENABLE_ONE_EURO_TEST_PHRASES)
        self.assertTrue(ENABLE_PALM_CONTINUITY_GUARD)
        self.assertEqual(TEST_STABILITY_GLOSSES, APPROVED_9)
        self.assertEqual(len(TEST_STABILITY_GLOSSES), 9)

    def test_approved_nine_enabled_and_overrideable(self):
        for g in sorted(APPROVED_9):
            seq = get_isl_motion_sequence(g)
            self.assertIsNotNone(seq)
            self.assertTrue(seq["stability_flags"]["one_euro_applied"], msg=g)
            self.assertTrue(seq["stability_flags"]["palm_guard_applied"], msg=g)

            # Explicit override returns unfiltered baseline
            raw = get_isl_motion_sequence(g, use_one_euro=False, use_palm_guard=False)
            self.assertFalse(raw["stability_flags"]["one_euro_applied"], msg=g)
            self.assertFalse(raw["stability_flags"]["palm_guard_applied"], msg=g)

            # Zero non-finite values
            for f in seq["frames"]:
                for k in ("wrist_rel_nose_y", "wrist_rel_sh_x", "wrist_rel_sh_z"):
                    self.assertTrue(math.isfinite(f["retargeting"]["right_arm"][k]))

    def test_excluded_seven_remain_unfiltered(self):
        for g in EXCLUDED_7:
            seq_def = get_isl_motion_sequence(g)
            seq_off = get_isl_motion_sequence(g, use_one_euro=False, use_palm_guard=False)
            seq_forced = get_isl_motion_sequence(g, use_one_euro=True, use_palm_guard=True)
            self.assertFalse(seq_def["stability_flags"]["one_euro_applied"], msg=g)
            self.assertFalse(seq_def["stability_flags"]["palm_guard_applied"], msg=g)
            self.assertFalse(seq_forced["stability_flags"]["one_euro_applied"], msg=g)
            self.assertEqual(seq_def["frames"], seq_off["frames"], msg=g)
            self.assertEqual(seq_def["frames"], seq_forced["frames"], msg=g)

    def test_unsupported_concept_and_state_isolation(self):
        resp = self.client.get("/api/isl/sign-motion/ai")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "unsupported")

        h1 = get_isl_motion_sequence("howareyou")
        _ = get_isl_motion_sequence("school")
        h2 = get_isl_motion_sequence("howareyou")
        self.assertEqual(h1["frames"], h2["frames"])


if __name__ == "__main__":
    unittest.main()
