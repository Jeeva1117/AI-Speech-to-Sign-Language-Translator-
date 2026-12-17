"""
Stage 4C — Structured English Understanding, Context Disambiguation & Vocabulary Resolution
=========================================================================================
Lightweight, CPU-only intermediate linguistic layer between raw English text and
`isl_grammar.py` / `isl_motion_service.py`.

Design Principles:
  - Preserves original input, case, Unicode combining marks (e.g. Tamil virama),
    time expressions (e.g. '10:30 AM'), numbers, proper nouns, and technical terms.
  - Separates English semantic/clause understanding from ISL gloss ordering.
  - Never invents ISL signs or marks unreviewed signs as `expert_validated=True`.
  - Evaluates context per-sentence only (no cross-sentence bleeding).
"""

import re
from typing import Any, Dict, List, Optional

TECHNICAL_MULTIWORD_TERMS = (
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "generative ai",
    "large language models",
    "large language model",
    "neural networks",
    "neural network",
    "data science",
    "computer vision",
)

MULTIWORD_TIME_PHRASES = (
    "next week",
    "last week",
    "next year",
    "last year",
    "every day",
    "every morning",
    "this morning",
    "this evening",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

AMBIGUOUS_LEXICON: Dict[str, Dict[str, Any]] = {
    "bat": {
        "senses": ["bat_animal", "bat_sports_equipment"],
        "cues": {
            "bat_animal": {"flying", "fly", "flies", "wing", "wings", "cave", "night", "animal", "mammal"},
            "bat_sports_equipment": {"cricket", "baseball", "ball", "hit", "play", "match", "sport", "swing"},
        },
    },
    "right": {
        "senses": ["right_direction", "right_correct", "right_entitlement"],
        "cues": {
            "right_direction": {"turn", "left", "side", "hand", "direction", "straight", "corner"},
            "right_correct": {"correct", "true", "wrong", "answer", "she", "he", "you", "they", "am", "is", "are"},
            "right_entitlement": {"human", "legal", "vote", "freedom", "law"},
        },
    },
    "can": {
        "senses": ["can_modal_ability", "can_container"],
        "cues": {
            "can_modal_ability": {"play", "see", "attend", "improve", "help", "study", "go", "come", "do", "speak", "read", "write"},
            "can_container": {"tin", "bottle", "soda", "open", "drink", "metal", "trash"},
        },
    },
}


def segment_sentences(text: str) -> List[str]:
    """Split multi-sentence input on sentence boundaries while keeping decimals/times intact."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts or [cleaned]


def extract_technical_and_time_phrases(text: str) -> Dict[str, List[str]]:
    """Identify multi-word technical terms and multi-word time expressions without deleting them."""
    low = text.lower()
    tech_found = [term for term in TECHNICAL_MULTIWORD_TERMS if term in low]
    time_found = [tp.upper() for tp in MULTIWORD_TIME_PHRASES if tp in low]
    return {"technical_terms": tech_found, "multiword_times": time_found}


def disambiguate_context(sentence: str) -> List[Dict[str, Any]]:
    """
    Evaluate ambiguous English words strictly from local sentence cues.
    Never guesses silently when contextual cues are absent or conflicting.
    """
    low_tokens = re.findall(r"[A-Za-z0-9']+", sentence.lower())
    token_set = set(low_tokens)
    findings: List[Dict[str, Any]] = []

    for word, spec in AMBIGUOUS_LEXICON.items():
        if word not in token_set:
            continue
        other_tokens = token_set - {word}
        matched_senses = []
        for sense, cues in spec["cues"].items():
            overlap = sorted(other_tokens & cues)
            if overlap:
                matched_senses.append((sense, overlap))

        if len(matched_senses) == 1:
            sense, evidence = matched_senses[0]
            findings.append({
                "word": word,
                "status": "disambiguated_by_context",
                "resolved_sense": sense,
                "candidate_senses": spec["senses"],
                "evidence_tokens": evidence,
            })
        else:
            findings.append({
                "word": word,
                "status": "ambiguous_unresolved",
                "resolved_sense": None,
                "candidate_senses": spec["senses"],
                "evidence_tokens": [e for _, ev in matched_senses for e in ev],
            })
    return findings


def build_english_understanding(
    original_text: str,
    norm_info: Dict[str, Any],
    parsed_clauses: List[Dict[str, Any]],
    gloss_tokens: List[str],
) -> Dict[str, Any]:
    """
    Build the Stage 4C intermediate English semantic representation from
    normalization + clause parsing outputs.
    """
    sentences = segment_sentences(original_text)
    phrase_info = extract_technical_and_time_phrases(original_text)
    raw_low = original_text.lower()
    raw_words = re.findall(r"[^\s,.!?]+", original_text)

    # Entities: capitalized non-initial tokens, numbers, non-ASCII (e.g., Tamil), technical terms
    entities: List[str] = list(phrase_info["technical_terms"])
    for idx, w in enumerate(raw_words):
        clean_w = w.strip(".,!?;:\"'()")
        if not clean_w:
            continue
        if any(ord(ch) > 127 for ch in clean_w):
            if clean_w not in entities:
                entities.append(clean_w)
        elif clean_w.isdigit():
            if clean_w not in entities:
                entities.append(clean_w)
        elif idx > 0 and clean_w[0].isupper() and clean_w.lower() not in {"i", "am", "pm"}:
            if clean_w not in entities:
                entities.append(clean_w)

    # Time expressions
    time_exprs: List[str] = list(norm_info.get("time_expressions", []))
    for mt in phrase_info["multiword_times"]:
        if mt not in time_exprs:
            time_exprs.append(mt)
    for c in parsed_clauses:
        for t in c.get("time", []):
            if t not in time_exprs:
                time_exprs.append(t)

    # Negation, Question markers, Modality
    neg_markers = [m for c in parsed_clauses for m in c.get("neg", [])]
    wh_markers = [m for c in parsed_clauses for m in c.get("wh", [])]
    modals = [m for c in parsed_clauses for m in c.get("modals", [])]
    if "will" in raw_low.split() or "shall" in raw_low.split() or "tomorrow" in raw_low or "next week" in raw_low:
        tense_aspect = "future"
    elif any(w in raw_low.split() for w in ("yesterday", "visited", "went", "came", "studied", "completed", "did")):
        tense_aspect = "past"
    elif any(w.endswith("ing") for w in raw_low.split()):
        tense_aspect = "progressive"
    else:
        tense_aspect = "present"

    has_q_mark = "?" in original_text
    yes_no_aux = raw_low.split()[0] in {"am", "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should"} if raw_low.split() else False
    if wh_markers:
        sentence_type = "wh_question"
        q_type = "wh"
    elif has_q_mark or yes_no_aux:
        sentence_type = "yes_no_question"
        q_type = "yes_no"
    elif any(c.get("connector") == "IF" for c in parsed_clauses):
        sentence_type = "conditional"
        q_type = None
    elif len(parsed_clauses) > 1:
        sentence_type = "multi_clause"
        q_type = None
    else:
        sentence_type = "declarative"
        q_type = None

    # Semantic role extraction from parsed clauses
    semantic_roles: List[Dict[str, Any]] = []
    structured_clauses: List[Dict[str, Any]] = []
    for cl in parsed_clauses:
        non_verbs = cl.get("non_verbs", [])
        verbs = cl.get("verbs", [])
        subj = non_verbs[0] if non_verbs else None
        obj = " ".join(non_verbs[1:]) if len(non_verbs) > 1 else None
        act = " ".join(verbs) if verbs else None
        role_entry = {
            "connector": cl.get("connector"),
            "is_relative": cl.get("is_relative", False),
            "subject": subj,
            "action": act,
            "object": obj,
            "time": cl.get("time", []),
            "negation": cl.get("neg", []),
            "modals": cl.get("modals", []),
            "wh_markers": cl.get("wh", []),
        }
        semantic_roles.append(role_entry)
        structured_clauses.append(role_entry)

    # Context disambiguation per sentence (isolated per sentence)
    context_items: List[Dict[str, Any]] = []
    for sent in sentences:
        context_items.extend(disambiguate_context(sent))

    return {
        "sentences": sentences,
        "sentence_type": sentence_type,
        "clauses": structured_clauses,
        "semantic_roles": semantic_roles,
        "time_expressions": time_exprs,
        "entities": entities,
        "technical_terms": phrase_info["technical_terms"],
        "negation": {"has_negation": bool(neg_markers), "markers": neg_markers},
        "question_markers": {
            "is_question": q_type is not None,
            "question_type": q_type,
            "wh_words": wh_markers,
            "non_manual_required": "furrowed_brows" if q_type == "wh" else ("raised_eyebrows" if q_type == "yes_no" else None),
        },
        "modal_information": {"modals": modals, "tense_aspect": tense_aspect},
        "context_disambiguation": context_items,
    }
