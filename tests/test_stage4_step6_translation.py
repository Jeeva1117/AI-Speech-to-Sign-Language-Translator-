import unittest

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_service import get_isl_word_index

MVP_20 = [
    "Hello.",
    "Good morning.",
    "Thank you.",
    "How are you?",
    "I am happy.",
    "I am a student.",
    "I am a teacher.",
    "I am a doctor.",
    "I go to school.",
    "I read a book.",
    "Today is good.",
    "See you tomorrow.",
    "My name is Jeeva.",
    "I am from Chennai.",
    "I do not understand.",
    "Where are you from?",
    "I want water.",
    "Please help me.",
    "I work here.",
    "I am your friend.",
]


class TestStage4Step6TranslationIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.isl_index = get_isl_word_index()
        cls.client = TestClient(app)

    def test_mvp_20_sentences_and_semantic_preservation(self):
        for sent in MVP_20:
            p = plan_isl_sequence(sent, self.isl_index, translation_mode="ISL_GRAMMATICAL", fingerspell_oov=True)
            self.assertGreater(len(p["gloss_tokens"]), 0, msg=sent)
            self.assertFalse(p["expert_validated"])
            self.assertTrue(p["requires_linguistic_review"])
            self.assertFalse(p["non_manual_markers"]["visually_expressed_on_avatar"])

        # FROM preservation
        p_from1 = plan_isl_sequence("I am from Chennai.", self.isl_index, fingerspell_oov=True)
        self.assertEqual(p_from1["gloss_tokens"], ["i", "from", "chennai"])
        self.assertEqual(p_from1["supported_concepts"], ["i"])
        self.assertIn("from", p_from1["unsupported_words"])

        p_from2 = plan_isl_sequence("Where are you from?", self.isl_index, fingerspell_oov=True)
        self.assertEqual(p_from2["gloss_tokens"], ["you", "from", "where"])
        self.assertEqual(p_from2["supported_concepts"], ["you"])
        self.assertIn("from", p_from2["unsupported_words"])

    def test_negation_and_question_preservation(self):
        for sent in ["I do not understand.", "I cannot hear you."]:
            p = plan_isl_sequence(sent, self.isl_index, fingerspell_oov=True)
            self.assertIn("not", p["gloss_tokens"], msg=sent)
            self.assertTrue(p["negation"]["has_negation"], msg=sent)
            self.assertIn("not", p["unsupported_words"])
            self.assertFalse(p["non_manual_markers"]["visually_expressed_on_avatar"])

        for sent, wh in [
            ("What is your name?", "what"),
            ("Where are you from?", "where"),
            ("Who is your teacher?", "who"),
            ("Why are you sad?", "why"),
        ]:
            p = plan_isl_sequence(sent, self.isl_index, fingerspell_oov=True)
            self.assertIn(wh, p["gloss_tokens"], msg=sent)
            self.assertEqual(p["sentence_type"], "wh_question", msg=sent)

    def test_multiword_expressions_preserved_without_splitting(self):
        p1 = plan_isl_sequence("I study artificial intelligence and machine learning.", self.isl_index, fingerspell_oov=True)
        self.assertIn("artificial intelligence", p1["gloss_tokens"])
        self.assertIn("machine learning", p1["gloss_tokens"])
        self.assertNotIn("learn", p1["gloss_tokens"])
        self.assertIn("artificial intelligence", p1["unsupported_words"])
        self.assertIn("machine learning", p1["unsupported_words"])

        p2 = plan_isl_sequence("Natural language processing is very interesting.", self.isl_index, fingerspell_oov=True)
        self.assertIn("natural language processing", p2["gloss_tokens"])
        self.assertIn("natural language processing", p2["unsupported_words"])

        p3 = plan_isl_sequence("We use an AI agent for translation.", self.isl_index, fingerspell_oov=True)
        self.assertIn("ai agent", p3["gloss_tokens"])
        self.assertIn("ai agent", p3["unsupported_words"])

    def test_tamil_unicode_and_banzsl_provenance_separation(self):
        p_ta = plan_isl_sequence("வணக்கம்", self.isl_index, fingerspell_oov=True)
        self.assertEqual(p_ta["gloss_tokens"], ["வணக்கம்"])
        self.assertIn("வணக்கம்", p_ta["unsupported_words"])

        p_fs = plan_isl_sequence("My name is Jeeva.", self.isl_index, fingerspell_oov=True)
        self.assertEqual(p_fs["supported_concepts"], [])
        self.assertEqual(p_fs["fallback_concepts"], ["my", "name", "jeeva"])
        for vr in p_fs["vocabulary_resolution"]:
            self.assertEqual(vr["provenance"], "FINGERSPELLING_REFERENCE_ONLY")
            self.assertFalse(vr["expert_validated"])

    def test_api_process_text_compatibility(self):
        resp = self.client.post("/process-text", json={"text": "I am from Chennai.", "target_language": "ISL"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["gloss_tokens"], ["i", "from", "chennai"])
        self.assertEqual(data["supported_concepts"], ["i"])
        self.assertEqual(data["fallback_concepts"], ["from", "chennai"])
        self.assertTrue(data["requires_linguistic_review"])
        self.assertFalse(data["expert_validated"])
        self.assertFalse(data["non_manual_markers"]["visually_expressed_on_avatar"])


if __name__ == "__main__":
    unittest.main()
