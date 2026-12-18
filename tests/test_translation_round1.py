import unittest

from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_service import get_isl_word_index


class TestTranslationFoundationRepairRound1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.isl_index = get_isl_word_index()

    def test_from_preposition_preserved(self):
        p1 = plan_isl_sequence("I am from Chennai.", self.isl_index, fingerspell_oov=True)
        self.assertEqual(p1["gloss_tokens"], ["i", "from", "chennai"])
        self.assertIn("from", p1["unsupported_words"])
        self.assertEqual(p1["sign_status"].get("from"), "unsupported")
        self.assertFalse(p1["expert_validated"])

        p2 = plan_isl_sequence("Where are you from?", self.isl_index, fingerspell_oov=True)
        self.assertEqual(p2["gloss_tokens"], ["you", "from", "where"])
        self.assertIn("from", p2["unsupported_words"])
        self.assertEqual(p2["sign_status"].get("from"), "unsupported")

    def test_machine_learning_preserved_across_variations(self):
        for text in [
            "machine learning",
            "Machine Learning!",
            "MACHINE LEARNING.",
            "I study machine learning.",
            "I study artificial intelligence and machine learning.",
        ]:
            p = plan_isl_sequence(text, self.isl_index, fingerspell_oov=True)
            self.assertIn("machine learning", p["gloss_tokens"], msg=f"Failed for: {text}")
            self.assertNotIn("learn", p["gloss_tokens"], msg=f"Split/lemmatized for: {text}")
            self.assertIn("machine learning", p["unsupported_words"])
            self.assertEqual(p["sign_status"].get("machine learning"), "unsupported")
            self.assertFalse(p["expert_validated"])

    def test_unvalidated_corpus_provenance_label(self):
        for text in ["I do not understand.", "I am going to school"]:
            p = plan_isl_sequence(text, self.isl_index, fingerspell_oov=True)
            rules_joined = " | ".join(p["rules_applied"]).lower()
            self.assertNotIn("verified isl parallel", rules_joined)
            self.assertIn("unvalidated", rules_joined)
            self.assertFalse(p["expert_validated"])

    def test_existing_greetings_unicode_and_multiclause_compatible(self):
        for text, expected in [("Hello.", ["hello"]), ("Good morning.", ["goodmorning"]), ("Thank you.", ["thankyou"])]:
            p = plan_isl_sequence(text, self.isl_index, fingerspell_oov=True)
            self.assertEqual(p["gloss_tokens"], expected)

        p_ta = plan_isl_sequence("வணக்கம்", self.isl_index, fingerspell_oov=True)
        self.assertIn("வணக்கம்", p_ta["gloss_tokens"])

        p_time = plan_isl_sequence("The meeting starts at 10:30 AM.", self.isl_index, fingerspell_oov=True)
        self.assertIn("10:30", p_time["gloss_tokens"])
        self.assertIn("am", p_time["gloss_tokens"])


if __name__ == "__main__":
    unittest.main()
