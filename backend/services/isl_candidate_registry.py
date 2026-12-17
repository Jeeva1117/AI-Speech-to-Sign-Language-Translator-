"""
Stage 4G — Isolated Candidate ISL Vocabulary Registry & Gap Governance
======================================================================
Maintains candidate vocabulary concepts separately from the Stage 4E canonical
registry (`isl_motion_registry.py`). Never overwrites Stage 4E entries and
never promotes any candidate to `EXPERT_REVIEWED` without a traceable reviewer ref.
"""

from typing import Any, Dict, List, Optional

from backend.services.isl_motion_registry import CanonicalISLMotionRegistry

ALLOWED_CANDIDATE_STATUSES = {
    "SOURCE_BACKED_UNREVIEWED",
    "EXPERT_REVIEW_PENDING",
    "EXPERT_REVIEWED",
    "REFERENCE_ONLY",
    "EXPERIMENTAL",
    "AMBIGUOUS",
    "UNSUPPORTED",
}

HIGH_PRIORITY_GAP_CONCEPTS: List[Dict[str, Any]] = [
    # Category 1: Everyday communication
    {"concept_id": "GREET_HELLO", "english": "Hello", "category": "everyday_communication", "synonyms": ["hi"], "freq": 12},
    {"concept_id": "GREET_GOOD_MORNING", "english": "Good morning", "category": "everyday_communication", "synonyms": [], "freq": 6},
    {"concept_id": "GREET_GOOD_EVENING", "english": "Good evening", "category": "everyday_communication", "synonyms": [], "freq": 2},
    {"concept_id": "GREET_THANK_YOU", "english": "Thank you", "category": "everyday_communication", "synonyms": ["thanks"], "freq": 8},
    {"concept_id": "GREET_SORRY", "english": "Sorry", "category": "everyday_communication", "synonyms": [], "freq": 3},
    {"concept_id": "GREET_PLEASE", "english": "Please", "category": "everyday_communication", "synonyms": [], "freq": 4},
    {"concept_id": "GREET_WELCOME", "english": "Welcome", "category": "everyday_communication", "synonyms": [], "freq": 2},
    {"concept_id": "PHRASE_HOW_ARE_YOU", "english": "How are you?", "category": "everyday_communication", "synonyms": [], "freq": 3},
    {"concept_id": "PHRASE_WHAT_IS_YOUR_NAME", "english": "What is your name?", "category": "everyday_communication", "synonyms": [], "freq": 4},
    {"concept_id": "PHRASE_MY_NAME_IS", "english": "My name is", "category": "everyday_communication", "synonyms": [], "freq": 4},
    {"concept_id": "PHRASE_I_AM_FROM", "english": "I am from", "category": "everyday_communication", "synonyms": [], "freq": 2},
    {"concept_id": "PHRASE_NICE_TO_MEET_YOU", "english": "Nice to meet you", "category": "everyday_communication", "synonyms": [], "freq": 2},
    # Category 2: Common actions
    {"concept_id": "ACT_GO", "english": "Go", "category": "common_actions", "synonyms": [], "freq": 7},
    {"concept_id": "ACT_COME", "english": "Come", "category": "common_actions", "synonyms": [], "freq": 5},
    {"concept_id": "ACT_EAT", "english": "Eat", "category": "common_actions", "synonyms": [], "freq": 4},
    {"concept_id": "ACT_DRINK", "english": "Drink", "category": "common_actions", "synonyms": [], "freq": 4},
    {"concept_id": "ACT_STUDY", "english": "Study", "category": "common_actions", "synonyms": [], "freq": 9},
    {"concept_id": "ACT_LEARN", "english": "Learn", "category": "common_actions", "synonyms": [], "freq": 8},
    {"concept_id": "ACT_TEACH", "english": "Teach", "category": "common_actions", "synonyms": [], "freq": 3},
    {"concept_id": "ACT_WORK", "english": "Work", "category": "common_actions", "synonyms": [], "freq": 6},
    {"concept_id": "ACT_SPEAK", "english": "Speak", "category": "common_actions", "synonyms": [], "freq": 2},
    {"concept_id": "ACT_UNDERSTAND", "english": "Understand", "category": "common_actions", "synonyms": [], "freq": 3},
    {"concept_id": "ACT_KNOW", "english": "Know", "category": "common_actions", "synonyms": [], "freq": 3},
    {"concept_id": "ACT_WANT", "english": "Want", "category": "common_actions", "synonyms": [], "freq": 5},
    {"concept_id": "ACT_NEED", "english": "Need", "category": "common_actions", "synonyms": [], "freq": 3},
    {"concept_id": "ACT_GIVE", "english": "Give", "category": "common_actions", "synonyms": [], "freq": 2},
    {"concept_id": "ACT_TAKE", "english": "Take", "category": "common_actions", "synonyms": [], "freq": 2},
    {"concept_id": "ACT_HELP", "english": "Help", "category": "common_actions", "synonyms": [], "freq": 5},
    {"concept_id": "ACT_MEET", "english": "Meet", "category": "common_actions", "synonyms": [], "freq": 3},
    {"concept_id": "ACT_VISIT", "english": "Visit", "category": "common_actions", "synonyms": [], "freq": 5},
    {"concept_id": "ACT_ATTEND", "english": "Attend", "category": "common_actions", "synonyms": [], "freq": 3},
    # Category 3: Time and daily life
    {"concept_id": "TIME_TODAY", "english": "Today", "category": "time_daily_life", "synonyms": [], "freq": 6},
    {"concept_id": "TIME_TOMORROW", "english": "Tomorrow", "category": "time_daily_life", "synonyms": [], "freq": 9},
    {"concept_id": "TIME_YESTERDAY", "english": "Yesterday", "category": "time_daily_life", "synonyms": [], "freq": 5},
    {"concept_id": "TIME_MORNING", "english": "Morning", "category": "time_daily_life", "synonyms": [], "freq": 5},
    {"concept_id": "TIME_AFTERNOON", "english": "Afternoon", "category": "time_daily_life", "synonyms": [], "freq": 2},
    {"concept_id": "TIME_EVENING", "english": "Evening", "category": "time_daily_life", "synonyms": [], "freq": 3},
    {"concept_id": "TIME_NIGHT", "english": "Night", "category": "time_daily_life", "synonyms": [], "freq": 2},
    {"concept_id": "TIME_NOW", "english": "Now", "category": "time_daily_life", "synonyms": [], "freq": 3},
    {"concept_id": "TIME_LATER", "english": "Later", "category": "time_daily_life", "synonyms": [], "freq": 2},
    {"concept_id": "TIME_BEFORE", "english": "Before", "category": "time_daily_life", "synonyms": [], "freq": 2},
    {"concept_id": "TIME_AFTER", "english": "After", "category": "time_daily_life", "synonyms": [], "freq": 2},
    # Category 4: Education & professional
    {"concept_id": "EDU_STUDENT", "english": "Student", "category": "education_professional", "synonyms": [], "freq": 10},
    {"concept_id": "EDU_TEACHER", "english": "Teacher", "category": "education_professional", "synonyms": [], "freq": 6},
    {"concept_id": "EDU_COLLEGE", "english": "College", "category": "education_professional", "synonyms": [], "freq": 2},
    {"concept_id": "EDU_UNIVERSITY", "english": "University", "category": "education_professional", "synonyms": [], "freq": 2},
    {"concept_id": "EDU_PROJECT", "english": "Project", "category": "education_professional", "synonyms": [], "freq": 4},
    {"concept_id": "EDU_RESEARCH", "english": "Research", "category": "education_professional", "synonyms": [], "freq": 3},
    {"concept_id": "EDU_PRESENTATION", "english": "Presentation", "category": "education_professional", "synonyms": [], "freq": 2},
    {"concept_id": "EDU_COMPUTER", "english": "Computer", "category": "education_professional", "synonyms": [], "freq": 4},
    {"concept_id": "EDU_SOFTWARE", "english": "Software", "category": "education_professional", "synonyms": [], "freq": 3},
    {"concept_id": "EDU_TECHNOLOGY", "english": "Technology", "category": "education_professional", "synonyms": [], "freq": 3},
    {"concept_id": "EDU_ENGINEERING", "english": "Engineering", "category": "education_professional", "synonyms": [], "freq": 3},
    # Category 5: AI & technical
    {"concept_id": "TECH_AI", "english": "Artificial Intelligence", "category": "ai_technical", "synonyms": ["AI"], "freq": 12},
    {"concept_id": "TECH_ML", "english": "Machine Learning", "category": "ai_technical", "synonyms": ["ML"], "freq": 6},
    {"concept_id": "TECH_DL", "english": "Deep Learning", "category": "ai_technical", "synonyms": [], "freq": 3},
    {"concept_id": "TECH_NN", "english": "Neural Network", "category": "ai_technical", "synonyms": ["Neural Networks"], "freq": 3},
    {"concept_id": "TECH_NLP", "english": "Natural Language Processing", "category": "ai_technical", "synonyms": ["NLP"], "freq": 2},
    {"concept_id": "TECH_LLM", "english": "Large Language Model", "category": "ai_technical", "synonyms": ["Large Language Models", "LLM"], "freq": 3},
    {"concept_id": "TECH_GENAI", "english": "Generative AI", "category": "ai_technical", "synonyms": [], "freq": 3},
    {"concept_id": "TECH_RAG", "english": "Retrieval-Augmented Generation", "category": "ai_technical", "synonyms": ["RAG"], "freq": 2},
    {"concept_id": "TECH_AI_AGENT", "english": "AI Agent", "category": "ai_technical", "synonyms": [], "freq": 2},
    {"concept_id": "TECH_AGENTIC_AI", "english": "Agentic AI", "category": "ai_technical", "synonyms": [], "freq": 2},
    {"concept_id": "TECH_DATASET", "english": "Dataset", "category": "ai_technical", "synonyms": [], "freq": 3},
    {"concept_id": "TECH_TRAINING", "english": "Training", "category": "ai_technical", "synonyms": [], "freq": 2},
    {"concept_id": "TECH_PREDICTION", "english": "Prediction", "category": "ai_technical", "synonyms": [], "freq": 2},
    {"concept_id": "TECH_MODEL", "english": "Model", "category": "ai_technical", "synonyms": [], "freq": 3},
    {"concept_id": "TECH_ALGORITHM", "english": "Algorithm", "category": "ai_technical", "synonyms": [], "freq": 2},
    # Category 6: Grammar-sensitive
    {"concept_id": "GRAM_NOT", "english": "Not", "category": "grammar_sensitive", "synonyms": [], "freq": 8},
    {"concept_id": "GRAM_NEVER", "english": "Never", "category": "grammar_sensitive", "synonyms": [], "freq": 2},
    {"concept_id": "GRAM_CANNOT", "english": "Cannot", "category": "grammar_sensitive", "synonyms": ["can't"], "freq": 3},
    {"concept_id": "GRAM_MUST", "english": "Must", "category": "grammar_sensitive", "synonyms": [], "freq": 2},
    {"concept_id": "GRAM_SHOULD", "english": "Should", "category": "grammar_sensitive", "synonyms": [], "freq": 2},
    {"concept_id": "GRAM_CAN", "english": "Can", "category": "grammar_sensitive", "synonyms": [], "freq": 5},
    {"concept_id": "GRAM_BECAUSE", "english": "Because", "category": "grammar_sensitive", "synonyms": [], "freq": 5},
    {"concept_id": "GRAM_BUT", "english": "But", "category": "grammar_sensitive", "synonyms": [], "freq": 3},
    {"concept_id": "GRAM_IF", "english": "If", "category": "grammar_sensitive", "synonyms": [], "freq": 5},
    {"concept_id": "GRAM_WHEN", "english": "When", "category": "grammar_sensitive", "synonyms": [], "freq": 4},
    {"concept_id": "GRAM_WHY", "english": "Why", "category": "grammar_sensitive", "synonyms": [], "freq": 4},
    {"concept_id": "GRAM_HOW", "english": "How", "category": "grammar_sensitive", "synonyms": [], "freq": 4},
]


class Stage4GCandidateVocabularyRegistry:
    """Isolated Stage 4G candidate vocabulary registry with strict provenance & licensing tracking."""

    def __init__(self, canonical_reg: Optional[CanonicalISLMotionRegistry] = None) -> None:
        self.canonical_reg = canonical_reg or CanonicalISLMotionRegistry()
        self.candidates: Dict[str, Dict[str, Any]] = {}
        self._populate()

    def _populate(self) -> None:
        for item in HIGH_PRIORITY_GAP_CONCEPTS:
            cid = item["concept_id"]
            eng = item["english"]
            res = self.canonical_reg.resolve_gloss(eng, fingerspell_oov=False)
            if res["resolution"] in ("direct_dataset_derived", "approved_alias") and res["entry"]:
                ent = res["entry"]
                self.candidates[cid] = {
                    "concept_id": cid,
                    "english_expression": eng,
                    "synonyms": item["synonyms"],
                    "category": item["category"],
                    "context": "Isolated sign from INCLUDE corpus",
                    "isl_gloss": ent["canonical_gloss"],
                    "regional_variation": "Unspecified (INCLUDE Indian signers)",
                    "source_language": "ISL_SOURCE_BACKED",
                    "source_citation": "AI4Bharat INCLUDE (2020)",
                    "source_media_ref": f"dataset/isl/include_holistic/{ent['category']}/{ent['source_class']}",
                    "license": "CC BY 4.0",
                    "review_status": "SOURCE_BACKED_UNREVIEWED",
                    "expert_reviewer_ref": None,
                    "motion_asset_ref": f"/api/isl/sign-motion/{ent['source_class']}",
                    "motion_status": "dataset_derived_unreviewed",
                    "confidence": "dataset_derived",
                    "freq_priority": item["freq"],
                    "unresolved_notes": "Requires qualified Deaf/ISL expert review for sentence-level acceptability.",
                }
            else:
                is_ambig = eng.lower() == "can"
                self.candidates[cid] = {
                    "concept_id": cid,
                    "english_expression": eng,
                    "synonyms": item["synonyms"],
                    "category": item["category"],
                    "context": "Requires ISLRTC / ISLVT / expert ISL sourcing",
                    "isl_gloss": None,
                    "regional_variation": "Pending expert review",
                    "source_language": "UNVERIFIED",
                    "source_citation": "Gap identified in Stage 4G; candidate sources: ISLRTC / ISLVT (CC BY 4.0)",
                    "source_media_ref": None,
                    "license": "Pending source selection",
                    "review_status": "AMBIGUOUS" if is_ambig else "EXPERT_REVIEW_PENDING",
                    "expert_reviewer_ref": None,
                    "motion_asset_ref": None,
                    "motion_status": "UNSUPPORTED",
                    "confidence": "unverified",
                    "freq_priority": item["freq"],
                    "unresolved_notes": "No direct INCLUDE gloss; BANZSL_REFERENCE fingerspelling is reference-only, not verified ISL.",
                }

    @staticmethod
    def _validate_review_record(review_record: Any, concept_id: str) -> Dict[str, Any]:
        """Require a complete 8-field structured review record before granting EXPERT_REVIEWED."""
        if not isinstance(review_record, dict):
            raise ValueError("EXPERT_REVIEWED requires a structured review_record dict, not an arbitrary string.")
        req_fields = (
            "review_id",
            "reviewer_ref",
            "reviewer_qualification",
            "review_date",
            "consent_status",
            "decision",
            "concept_id",
            "evidence_ref",
        )
        missing = [f for f in req_fields if not str(review_record.get(f, "")).strip()]
        if missing:
            raise ValueError(f"Incomplete review_record; missing fields: {missing}")
        if review_record.get("concept_id") != concept_id:
            raise ValueError("review_record.concept_id must match the promoted candidate concept_id.")
        if str(review_record.get("decision", "")).upper() != "ACCEPT":
            raise ValueError("Only decision='ACCEPT' may promote a candidate to EXPERT_REVIEWED.")
        return {k: review_record[k] for k in req_fields}

    def add_candidate(self, entry: Dict[str, Any]) -> None:
        cid = entry["concept_id"]
        if cid in self.candidates:
            raise ValueError(f"Duplicate concept_id: {cid}")
        norm_eng = entry["english_expression"].strip().lower()
        for existing in self.candidates.values():
            if existing["english_expression"].strip().lower() == norm_eng:
                raise ValueError(f"Duplicate english_expression: {entry['english_expression']}")
        if entry.get("review_status") not in ALLOWED_CANDIDATE_STATUSES:
            raise ValueError(f"Invalid review_status: {entry.get('review_status')}")
        if entry.get("review_status") == "EXPERT_REVIEWED":
            self._validate_review_record(entry.get("review_record"), cid)
        self.candidates[cid] = entry

    def promote_to_expert_reviewed(self, concept_id: str, review_record: Any) -> None:
        if concept_id not in self.candidates:
            raise KeyError(f"Unknown concept_id: {concept_id}")
        validated = self._validate_review_record(review_record, concept_id)
        self.candidates[concept_id]["review_status"] = "EXPERT_REVIEWED"
        self.candidates[concept_id]["expert_reviewer_ref"] = validated["reviewer_ref"]
        self.candidates[concept_id]["review_record"] = validated

    def validate_candidate_registry(self) -> Dict[str, Any]:
        seen_ids = set()
        seen_eng = set()
        dup_ids = []
        dup_eng = []
        missing_license = []
        invalid_expert = []
        for cid, rec in self.candidates.items():
            if cid in seen_ids:
                dup_ids.append(cid)
            seen_ids.add(cid)
            eng_k = rec["english_expression"].strip().lower()
            if eng_k in seen_eng:
                dup_eng.append(eng_k)
            seen_eng.add(eng_k)
            if not rec.get("license") or not rec.get("source_citation"):
                missing_license.append(cid)
            if rec.get("review_status") == "EXPERT_REVIEWED" and not rec.get("expert_reviewer_ref"):
                invalid_expert.append(cid)
        return {
            "total_candidates": len(self.candidates),
            "source_backed_unreviewed": sum(1 for r in self.candidates.values() if r["review_status"] == "SOURCE_BACKED_UNREVIEWED"),
            "expert_review_pending": sum(1 for r in self.candidates.values() if r["review_status"] in ("EXPERT_REVIEW_PENDING", "AMBIGUOUS")),
            "expert_reviewed": sum(1 for r in self.candidates.values() if r["review_status"] == "EXPERT_REVIEWED"),
            "duplicate_ids": dup_ids,
            "duplicate_expressions": dup_eng,
            "missing_license": missing_license,
            "invalid_expert": invalid_expert,
            "valid": not (dup_ids or dup_eng or missing_license or invalid_expert),
        }
