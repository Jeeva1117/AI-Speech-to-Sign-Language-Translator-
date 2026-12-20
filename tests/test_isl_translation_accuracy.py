import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.isl_grammar import plan_isl_sequence
from backend.services.isl_motion_service import get_isl_word_index


def test_wh_and_yes_no_questions():
    idx = get_isl_word_index()

    r_can = plan_isl_sequence("Can I go?", isl_index=idx)
    assert r_can["gloss_tokens"] == ["i", "go", "can"]
    assert r_can["sentence_type"] == "yes_no_question"
    assert r_can["question_markers"]["is_question"] is True
    assert r_can["question_markers"]["question_type"] == "yes_no"

    r_where = plan_isl_sequence("Where are you going?", isl_index=idx)
    assert r_where["gloss_tokens"] == ["you", "go", "where"]
    assert r_where["sentence_type"] == "wh_question"
    assert r_where["question_markers"]["wh_words"] == ["WHERE"]

    r_what = plan_isl_sequence("What is your name?", isl_index=idx)
    assert r_what["gloss_tokens"] == ["your", "name", "what"]
    assert r_what["sentence_type"] == "wh_question"
    assert r_what["question_markers"]["wh_words"] == ["WHAT"]

    r_how = plan_isl_sequence("How are you?", isl_index=idx)
    assert r_how["gloss_tokens"] == ["howareyou"]
    assert r_how["sentence_type"] == "wh_question"
    assert "howareyou" in r_how["supported_concepts"]


def test_negation_modals_and_tense():
    idx = get_isl_word_index()

    r_neg = plan_isl_sequence("I do not understand.", isl_index=idx)
    assert r_neg["gloss_tokens"] == ["i", "understand", "not"]
    assert r_neg["negation"]["has_negation"] is True
    assert "NOT" in r_neg["negation"]["markers"]

    r_didnt = plan_isl_sequence("I didn't go.", isl_index=idx)
    assert r_didnt["gloss_tokens"] == ["i", "go", "not"]
    assert r_didnt["negation"]["has_negation"] is True
    assert r_didnt["modal_information"]["tense_aspect"] == "past"

    r_modal = plan_isl_sequence("I can help.", isl_index=idx)
    assert r_modal["gloss_tokens"] == ["i", "help", "can"]

    r_modal_q = plan_isl_sequence("Can you help me?", isl_index=idx)
    assert r_modal_q["gloss_tokens"] == ["you", "me", "help", "can"]
    assert r_modal_q["sentence_type"] == "yes_no_question"


def test_sov_mwe_and_motion_source_selection():
    idx = get_isl_word_index()

    r_cup = plan_isl_sequence("I want a cup.", isl_index=idx)
    assert r_cup["gloss_tokens"] == ["i", "cup", "want"]
    assert "i" in r_cup["supported_concepts"]
    assert "cup" in r_cup["bridgeconn_motions"]
    assert r_cup["bridgeconn_motions"]["cup"]["ambiguous"] is False

    r_help = plan_isl_sequence("I need help.", isl_index=idx)
    assert r_help["gloss_tokens"] == ["i", "help", "need"]
    assert "help" in r_help["bridgeconn_motions"]
    assert "need" in r_help["bridgeconn_motions"]

    r_ml = plan_isl_sequence("I will learn machine learning.", isl_index=idx)
    assert r_ml["gloss_tokens"] == ["i", "machine learning", "learn", "will"]
    assert r_ml["modal_information"]["tense_aspect"] == "future"
    assert "machine learning" in r_ml["unsupported_words"]

    r_greet = plan_isl_sequence("Hello, good morning.", isl_index=idx)
    assert r_greet["gloss_tokens"] == ["hello", "goodmorning"]
    assert r_greet["sign_status"]["hello"] == "verified_isl_include"
    assert r_greet["sign_status"]["goodmorning"] == "verified_isl_include"


def test_bridgeconn_and_glass_ambiguity_preserved():
    idx = get_isl_word_index()

    for word in ("Sorry.", "Cup.", "Floor.", "News."):
        res = plan_isl_sequence(word, isl_index=idx)
        tok = word.rstrip(".").lower()
        assert res["gloss_tokens"] == [tok]
        assert tok in res["bridgeconn_motions"]
        assert res["bridgeconn_motions"][tok]["ambiguous"] is False

    r_sent = plan_isl_sequence("Sorry, put the cup on the floor.", isl_index=idx)
    assert r_sent["gloss_tokens"] == ["sorry", "cup", "floor", "put"]
    for tok in ("sorry", "cup", "floor"):
        assert tok in r_sent["bridgeconn_motions"]
        assert r_sent["bridgeconn_motions"][tok]["ambiguous"] is False
    assert "put" in r_sent["unsupported_words"]
    assert "put" in r_sent["fingerspelled_words"]
    assert r_sent["sign_sources"]["fs:p"] == "reference_based_experimental_fk_unreviewed"

    r_glass = plan_isl_sequence("Glass", isl_index=idx)
    assert r_glass["bridgeconn_motions"]["glass"]["ambiguous"] is True
    assert r_glass["bridgeconn_motions"]["glass"]["provenance"] == "AMBIGUOUS"


def test_grammatical_markers_separated_from_playable_motions():
    idx = get_isl_word_index()

    r_can_go = plan_isl_sequence("Can I go?", isl_index=idx)
    assert r_can_go["gloss_tokens"] == ["i", "go", "can"]
    assert r_can_go["playable_gloss_tokens"] == ["i", "go"]
    assert "can" in r_can_go["grammatical_markers_without_motion"]
    assert r_can_go["marker_classification"]["can"]["category"] == "GRAMMATICAL_METADATA_MARKER"
    assert r_can_go["marker_classification"]["can"]["playable"] is False
    assert r_can_go["sign_status"]["can"] == "grammatical_marker_no_motion"
    assert "fs:c" not in r_can_go["play_tokens"]

    r_can_help = plan_isl_sequence("I can help.", isl_index=idx)
    assert r_can_help["gloss_tokens"] == ["i", "help", "can"]
    assert r_can_help["playable_gloss_tokens"] == ["i", "help"]
    assert "fs:c" not in r_can_help["play_tokens"]

    r_cannot = plan_isl_sequence("I cannot go.", isl_index=idx)
    assert r_cannot["gloss_tokens"] == ["i", "go", "can", "not"]
    assert r_cannot["playable_gloss_tokens"] == ["i", "go", "not"]
    assert r_cannot["marker_classification"]["not"]["category"] == "PLAYABLE_DATASET_SIGN"
    assert r_cannot["marker_classification"]["can"]["playable"] is False

    r_will = plan_isl_sequence("I will learn machine learning.", isl_index=idx)
    assert r_will["gloss_tokens"] == ["i", "machine learning", "learn", "will"]
    assert r_will["playable_gloss_tokens"] == ["i", "learn"]
    assert r_will["marker_classification"]["will"]["category"] == "GRAMMATICAL_METADATA_MARKER"
    assert r_will["marker_classification"]["future"]["category"] == "GRAMMATICAL_METADATA_MARKER"
    assert "learn" in r_will["bridgeconn_motions"]
    assert "fs:w" not in r_will["play_tokens"]

    r_should = plan_isl_sequence("I should study.", isl_index=idx)
    assert r_should["gloss_tokens"] == ["i", "study", "should"]
    assert r_should["playable_gloss_tokens"] == ["i", "study"]
    assert r_should["marker_classification"]["should"]["playable"] is False
    assert r_should["sign_status"]["should"] == "grammatical_marker_no_motion"
    assert r_should["play_tokens"] == ["i", "fs:s", "fs:t", "fs:u", "fs:d", "fs:y"]

    r_not = plan_isl_sequence("I do not understand.", isl_index=idx)
    assert r_not["playable_gloss_tokens"] == ["i", "understand", "not"]
    assert r_not["marker_classification"]["not"]["category"] == "PLAYABLE_DATASET_SIGN"

    r_where = plan_isl_sequence("Where are you going?", isl_index=idx)
    assert r_where["playable_gloss_tokens"] == ["you", "go", "where"]
    assert r_where["marker_classification"]["where"]["category"] == "PLAYABLE_DATASET_SIGN"

    r_how = plan_isl_sequence("How are you?", isl_index=idx)
    assert r_how["playable_gloss_tokens"] == ["howareyou"]
    assert r_how["marker_classification"]["howareyou"]["category"] == "PLAYABLE_DATASET_SIGN"

    r_what = plan_isl_sequence("What is your name?", isl_index=idx)
    assert r_what["playable_gloss_tokens"] == ["your", "name", "what"]
    assert r_what["marker_classification"]["what"]["category"] == "PLAYABLE_DATASET_SIGN"


def test_expanded_bridgeconn_runtime_vocabulary():
    from backend.services.isl_motion_service import get_bridgeconn_stage2b_index, get_isl_motion_sequence

    inc = get_isl_word_index()
    bc = get_bridgeconn_stage2b_index()
    assert len(inc) == 262
    assert len(bc) == 45  # 44 distinct BridgeConn concepts (name + named alias)
    for gloss in ("important", "language", "learn", "explain", "question", "problem", "see", "use", "start", "finish", "meet", "show", "find", "here", "now", "later", "soon", "have", "me", "how", "your"):
        assert gloss in bc
        motion = get_isl_motion_sequence(gloss)
        assert motion is not None
        assert len(motion["frames"]) > 0
        assert motion["duration_ms"] > 0


def test_sentence_level_translation_quality_ten_cases():
    idx = get_isl_word_index()

    r1 = plan_isl_sequence("I am learning artificial intelligence.", isl_index=idx)
    assert r1["gloss_tokens"] == ["i", "artificial intelligence", "learn"]
    assert r1["playable_gloss_tokens"] == ["i", "learn"]
    assert r1["modal_information"]["tense_aspect"] == "progressive"
    assert "artificial intelligence" in r1["unsupported_words"]

    r2 = plan_isl_sequence("I want to become an AI engineer.", isl_index=idx)
    assert r2["gloss_tokens"] == ["i", "ai", "engineer", "become", "want"]
    assert r2["playable_gloss_tokens"] == ["i", "want"]

    r3 = plan_isl_sequence("Can you explain machine learning?", isl_index=idx)
    assert r3["gloss_tokens"] == ["you", "machine learning", "explain", "can"]
    assert r3["playable_gloss_tokens"] == ["you", "explain"]
    assert r3["sentence_type"] == "yes_no_question"
    assert r3["modal_information"]["tense_aspect"] == "present"
    assert "can" in r3["grammatical_markers_without_motion"]

    r4 = plan_isl_sequence("I do not understand this concept.", isl_index=idx)
    assert r4["gloss_tokens"] == ["i", "this", "concept", "understand", "not"]
    assert r4["playable_gloss_tokens"] == ["i", "understand", "not"]
    assert r4["negation"]["has_negation"] is True

    r5 = plan_isl_sequence("Where are you going?", isl_index=idx)
    assert r5["gloss_tokens"] == ["you", "go", "where"]
    assert r5["playable_gloss_tokens"] == ["you", "go", "where"]
    assert r5["sentence_type"] == "wh_question"

    r6 = plan_isl_sequence("What is your name?", isl_index=idx)
    assert r6["gloss_tokens"] == ["your", "name", "what"]
    assert r6["playable_gloss_tokens"] == ["your", "name", "what"]
    assert r6["sentence_type"] == "wh_question"

    r7 = plan_isl_sequence("I will learn Python tomorrow.", isl_index=idx)
    assert r7["gloss_tokens"] == ["tomorrow", "i", "python", "learn"]
    assert r7["playable_gloss_tokens"] == ["tomorrow", "i", "learn"]
    assert r7["modal_information"]["tense_aspect"] == "future"
    assert r7["semantic_roles"][0]["object"] == "PYTHON"

    r8 = plan_isl_sequence("Please help me understand this problem.", isl_index=idx)
    assert r8["gloss_tokens"] == ["please", "me", "this", "problem", "understand", "help"]
    assert r8["playable_gloss_tokens"] == ["me", "problem", "understand", "help"]
    assert r8["semantic_roles"][0]["subject"] != "PLEASE"

    r9 = plan_isl_sequence("Why are you learning artificial intelligence?", isl_index=idx)
    assert r9["gloss_tokens"] == ["you", "artificial intelligence", "learn", "why"]
    assert r9["playable_gloss_tokens"] == ["you", "learn", "why"]
    assert r9["sentence_type"] == "wh_question"
    assert r9["modal_information"]["tense_aspect"] == "progressive"

    r10 = plan_isl_sequence("I have an important question.", isl_index=idx)
    assert r10["gloss_tokens"] == ["i", "important", "question", "have"]
    assert r10["playable_gloss_tokens"] == ["i", "important", "question", "have"]


def test_expert_review_record_and_semantic_role_safeguards():
    idx = get_isl_word_index()

    # Embedded WH-complement in imperative must NOT be classified as a WH-question
    r_show = plan_isl_sequence("Show me how to use it.", isl_index=idx)
    assert r_show["sentence_type"] == "declarative"
    assert r_show["question_markers"]["is_question"] is False
    assert r_show["gloss_tokens"] == ["me", "how", "it", "use", "show"]
    assert r_show["playable_gloss_tokens"] == ["me", "how", "it", "use", "show"]
    assert r_show["semantic_roles"][0]["subject"] is None

    # Possessive determiners, greetings, and locatives must not become agent_or_subject
    r_what = plan_isl_sequence("What is your name?", isl_index=idx)
    assert r_what["semantic_roles"][0]["subject"] is None
    r_come = plan_isl_sequence("Come here now.", isl_index=idx)
    assert r_come["semantic_roles"][0]["subject"] is None
    r_gm = plan_isl_sequence("Good morning, everyone. My name is Jeeva.", isl_index=idx)
    assert all(cl["subject"] not in {"GOODMORNING", "MY"} for cl in r_gm["semantic_roles"])

    # Structured expert-review record completeness and safeguards
    r_py = plan_isl_sequence("I will learn Python tomorrow.", isl_index=idx)
    rec = r_py["expert_review_record"]
    assert rec["original_english_sentence"] == "I will learn Python tomorrow."
    assert rec["generated_isl_gloss_sequence"] == ["tomorrow", "i", "python", "learn"]
    assert isinstance(rec["grammar_decisions"], list) and len(rec["grammar_decisions"]) > 0
    assert rec["motion_source_provenance"]["learn"]["provenance"] == "ISL_BRIDGECONN_SOURCE_BACKED"
    assert rec["motion_source_provenance"]["tomorrow"]["provenance"] == "ISL_SOURCE_BACKED"
    assert rec["unsupported_terms_and_fallback"] == [
        {
            "term": "python",
            "fallback_method": "BANZSL_EXPERIMENTAL_FINGERSPELLING",
            "provenance": "FINGERSPELLING_REFERENCE_ONLY",
            "experimental": True,
            "verified_isl": False,
        }
    ]
    assert rec["translation_quality_reviewer_status"] == "PENDING_EXPERT_REVIEW"
    assert rec["motion_quality_reviewer_status"] == "PENDING_EXPERT_REVIEW"
    assert rec["reviewer_notes"]
    assert rec["review_timestamp"]
    assert rec["expert_validated"] is False

    # MWE unsupported term uses OMITTED_NO_MOTION (not fake-split or fingerspelled)
    r_ai = plan_isl_sequence("I am learning artificial intelligence.", isl_index=idx)
    ai_rec = r_ai["expert_review_record"]
    assert ai_rec["unsupported_terms_and_fallback"] == [
        {
            "term": "artificial intelligence",
            "fallback_method": "OMITTED_NO_MOTION",
            "provenance": "UNSUPPORTED",
            "experimental": True,
            "verified_isl": False,
        }
    ]
    assert ai_rec["expert_validated"] is False
