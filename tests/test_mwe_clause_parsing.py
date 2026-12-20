import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.isl_grammar import normalize_text_preserve_unicode, parse_english_clauses, plan_isl_sequence
from backend.services.isl_motion_service import get_isl_word_index


class TestMWEClauseParsing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.isl_index = get_isl_word_index()

    def test_machine_learning_does_not_split_on_and(self):
        sent = "I will explain artificial intelligence and machine learning."
        clauses = parse_english_clauses(normalize_text_preserve_unicode(sent))
        self.assertEqual(len(clauses), 1)
        p = plan_isl_sequence(sent, self.isl_index)
        self.assertEqual(
            p["gloss_tokens"],
            ["i", "artificial intelligence", "and", "machine learning", "explain", "will"],
        )
        self.assertEqual(p["supported_concepts"], ["i"])

    def test_machine_learning_as_subject(self):
        p = plan_isl_sequence("Machine learning is useful.", self.isl_index)
        self.assertEqual(p["gloss_tokens"], ["machine learning", "useful"])

    def test_independent_learning_verb_preserved(self):
        p = plan_isl_sequence("I am learning Python.", self.isl_index)
        self.assertEqual(p["gloss_tokens"], ["i", "python", "learn"])

    def test_existing_compounds_and_bridgeconn_unchanged(self):
        self.assertEqual(plan_isl_sequence("Good morning, everyone.", self.isl_index)["gloss_tokens"], ["goodmorning", "everyone"])
        p_need = plan_isl_sequence("I need a cup.", self.isl_index)
        self.assertEqual(p_need["gloss_tokens"], ["i", "cup", "need"])
        self.assertEqual(p_need["supported_concepts"], ["i"])
        self.assertEqual(p_need["bridgeconn_supported_concepts"], ["cup", "need"])
        self.assertEqual(plan_isl_sequence("Sorry, put the cup on the floor.", self.isl_index)["gloss_tokens"], ["sorry", "cup", "floor", "put"])
        self.assertEqual(plan_isl_sequence("Please repeat that.", self.isl_index)["gloss_tokens"], ["please", "that", "repeat"])


if __name__ == "__main__":
    unittest.main()
