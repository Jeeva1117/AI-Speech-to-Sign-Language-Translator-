"""
Stage 4C + 4F — Structured English Understanding, Grammatical Planning, NMM Metadata & Ambiguity
=============================================================================================
Lightweight, CPU-only intermediate linguistic layer.
Preserves original input, Unicode combining marks (Tamil virama), time expressions,
proper nouns, and technical terms. Never claims expert validation or universal SOV.
"""

import re
from typing import Any, Dict, List

TECHNICAL_MULTIWORD_TERMS = (
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "natural language processing",
    "generative ai",
    "large language models",
    "large language model",
    "retrieval-augmented generation",
    "retrieval augmented generation",
    "ai agent",
    "agentic ai",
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
    "left": {
        "senses": ["left_direction", "left_departed_past"],
        "cues": {
            "left_direction": {"turn", "right", "side", "hand", "direction", "corner"},
            "left_departed_past": {"home", "office", "room", "school", "early", "yesterday", "train", "bus"},
        },
    },
    "can": {
        "senses": ["can_modal_ability", "can_container"],
        "cues": {
            "can_modal_ability": {"play", "see", "attend", "improve", "help", "study", "go", "come", "do", "speak", "read", "write"},
            "can_container": {"tin", "bottle", "soda", "open", "drink", "metal", "trash"},
        },
    },
    "watch": {
        "senses": ["watch_verb_observe", "watch_noun_timepiece"],
        "cues": {
            "watch_verb_observe": {"movie", "tv", "television", "match", "game", "video", "we", "they", "she", "he"},
            "watch_noun_timepiece": {"wrist", "time", "wear", "wearing", "broken", "gold", "new", "gift"},
        },
    },
    "book": {
        "senses": ["book_noun_text", "book_verb_reserve"],
        "cues": {
            "book_noun_text": {"read", "reading", "library", "page", "pages", "novel", "study", "open"},
            "book_verb_reserve": {"ticket", "train", "flight", "hotel", "room", "seat", "reserve"},
        },
    },
    "light": {
        "senses": ["light_illumination", "light_low_weight", "light_pale_color"],
        "cues": {
            "light_illumination": {"lamp", "room", "switch", "on", "off", "dark", "bright", "sun"},
            "light_low_weight": {"heavy", "bag", "box", "carry", "weight", "feather"},
            "light_pale_color": {"blue", "green", "colour", "color", "shade"},
        },
    },
    "play": {
        "senses": ["play_sport_game", "play_instrument_media", "play_theater_drama"],
        "cues": {
            "play_sport_game": {"cricket", "football", "game", "ball", "chess", "tennis", "match"},
            "play_instrument_media": {"music", "guitar", "piano", "song", "video", "audio"},
            "play_theater_drama": {"stage", "actor", "theater", "drama", "act"},
        },
    },
    "run": {
        "senses": ["run_physical_locomotion", "run_execute_software", "run_manage_operate"],
        "cues": {
            "run_physical_locomotion": {"fast", "park", "morning", "track", "race", "marathon"},
            "run_execute_software": {"code", "python", "program", "script", "model", "server", "app"},
            "run_manage_operate": {"company", "business", "shop", "store"},
        },
    },
    "set": {
        "senses": ["set_configure_adjust", "set_collection_group", "set_place_put"],
        "cues": {
            "set_configure_adjust": {"alarm", "timer", "clock", "time", "threshold", "parameter"},
            "set_collection_group": {"data", "dataset", "training", "test", "rules", "pair"},
            "set_place_put": {"table", "down", "cup", "plate"},
        },
    },
}

_MODALITY_MAP = {
    "can": "ability_or_possibility",
    "could": "conditional_ability_or_polite",
    "will": "future_intention",
    "shall": "future_formal",
    "must": "strong_obligation",
    "should": "advisability_obligation",
    "would": "conditional_or_hypothetical",
    "want": "desire_volition",
    "need": "necessity",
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
    """Evaluate ambiguous English words strictly from local sentence cues."""
    low_tokens = re.findall(r"[A-Za-z0-9']+", sentence.lower())
    inflect_map = {"plays": "play", "runs": "run", "watches": "watch", "books": "book", "lights": "light", "sets": "set", "bats": "bat"}
    norm_tokens = [inflect_map.get(t, t) for t in low_tokens]
    token_set = set(norm_tokens)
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


def _detect_negation_detail(original_text: str, parsed_clauses: List[Dict[str, Any]]) -> Dict[str, Any]:
    low = original_text.lower()
    subtypes: List[str] = []
    if "not yet" in low:
        subtypes.append("NOT_YET")
    if "never" in low:
        subtypes.append("NEVER")
    if "cannot" in low or "can't" in low:
        subtypes.append("CANNOT")
    if "don't" in low or "do not" in low or "doesn't" in low or "does not" in low:
        subtypes.append("DONT_DOESNT")
    if "didn't" in low or "did not" in low:
        subtypes.append("DIDNT")
    if not subtypes and (" not " in f" {low} " or any(c.get("neg") for c in parsed_clauses)):
        subtypes.append("NOT")
    markers = [m for c in parsed_clauses for m in c.get("neg", [])]
    return {
        "has_negation": bool(subtypes or markers),
        "subtypes": subtypes,
        "markers": markers,
    }


def build_english_understanding(
    original_text: str,
    norm_info: Dict[str, Any],
    parsed_clauses: List[Dict[str, Any]],
    gloss_tokens: List[str],
) -> Dict[str, Any]:
    """Build Stage 4C + 4F structured English semantic & grammatical representation."""
    sentences = segment_sentences(original_text)
    phrase_info = extract_technical_and_time_phrases(original_text)
    raw_low = original_text.lower()
    raw_words = re.findall(r"[^\s,.!?]+", original_text)

    entities: List[str] = list(phrase_info["technical_terms"])
    proper_nouns: List[str] = []
    locations: List[str] = []
    known_locations = {"chennai", "india", "company", "school", "hospital", "home", "room", "library", "park"}

    for idx, w in enumerate(raw_words):
        clean_w = w.strip(".,!?;:\"'()")
        if not clean_w:
            continue
        if clean_w.lower() in known_locations and clean_w not in locations:
            locations.append(clean_w)
        if any(ord(ch) > 127 for ch in clean_w):
            if clean_w not in entities:
                entities.append(clean_w)
        elif clean_w.isdigit():
            if clean_w not in entities:
                entities.append(clean_w)
        elif idx > 0 and clean_w[0].isupper() and clean_w.lower() not in {"i", "am", "pm"}:
            if clean_w not in entities:
                entities.append(clean_w)
            if clean_w not in proper_nouns:
                proper_nouns.append(clean_w)

    time_exprs: List[str] = list(norm_info.get("time_expressions", []))
    for mt in phrase_info["multiword_times"]:
        if mt not in time_exprs:
            time_exprs.append(mt)
    for c in parsed_clauses:
        for t in c.get("time", []):
            if t not in time_exprs:
                time_exprs.append(t)

    neg_info = _detect_negation_detail(original_text, parsed_clauses)
    wh_markers = [m for c in parsed_clauses for m in c.get("wh", [])]
    modals_found = [w for w in re.findall(r"[a-z]+", raw_low) if w in _MODALITY_MAP]
    modal_details = [{"token": m, "semantic_class": _MODALITY_MAP[m]} for m in modals_found]

    raw_toks = re.findall(r"[a-z']+", raw_low)
    non_mwe_low = raw_low
    for mwe in TECHNICAL_MULTIWORD_TERMS:
        non_mwe_low = non_mwe_low.replace(mwe, " ")
    non_mwe_toks = re.findall(r"[a-z']+", non_mwe_low)
    has_prog_aux = any(w in raw_toks for w in ("am", "is", "are", "was", "were", "been"))
    if any(w in raw_toks for w in ("will", "shall", "tomorrow")) or "next week" in raw_low or "next year" in raw_low:
        tense_aspect = "future"
    elif any(w in raw_toks for w in ("yesterday", "visited", "went", "came", "studied", "completed", "did", "didn't", "was", "were", "had", "left", "already", "ago")) or "last week" in raw_low or "last year" in raw_low:
        tense_aspect = "past"
    elif has_prog_aux and any(w.endswith("ing") for w in non_mwe_toks):
        tense_aspect = "progressive"
    else:
        tense_aspect = "present"

    has_q_mark = "?" in original_text
    first_tok = raw_toks[0] if raw_toks else ""
    yes_no_aux = first_tok in {"am", "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should"}
    if wh_markers or (has_q_mark and first_tok in {"what", "where", "when", "why", "who", "whom", "whose", "which", "how"}):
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

    semantic_roles: List[Dict[str, Any]] = []
    structured_clauses: List[Dict[str, Any]] = []
    pronoun_refs: List[str] = []
    non_subject_tokens = {"ME", "HIM", "HER", "US", "THEM", "MY", "YOUR", "HIS", "OUR", "THEIR", "HERE", "THERE", "GOODMORNING", "HELLO", "THANKYOU", "HOWAREYOU"}
    for cl in parsed_clauses:
        non_verbs = cl.get("non_verbs", [])
        verbs = cl.get("verbs", [])
        if non_verbs and non_verbs[0] in non_subject_tokens:
            subj = None
            obj = " ".join(non_verbs)
        else:
            subj = non_verbs[0] if non_verbs else None
            obj = " ".join(non_verbs[1:]) if len(non_verbs) > 1 else None
        act = " ".join(verbs) if verbs else None
        for nv in non_verbs:
            if nv.lower() in {"i", "me", "my", "you", "your", "he", "she", "it", "we", "they"} and nv not in pronoun_refs:
                pronoun_refs.append(nv)
        role_entry = {
            "connector": cl.get("connector"),
            "is_relative": cl.get("is_relative", False),
            "agent_or_subject": subj,
            "subject": subj,
            "action": act,
            "patient_or_theme": obj,
            "object": obj,
            "time": cl.get("time", []),
            "negation": cl.get("neg", []),
            "modals": cl.get("modals", []),
            "wh_markers": cl.get("wh", []),
        }
        semantic_roles.append(role_entry)
        structured_clauses.append(role_entry)

    context_items: List[Dict[str, Any]] = []
    for sent in sentences:
        context_items.extend(disambiguate_context(sent))

    # Non-manual markers metadata (linguistic planning; Tahin has 0 facial morphs)
    nmm_required: List[str] = []
    if q_type == "wh":
        nmm_required.append("furrowed_brows_wh")
    elif q_type == "yes_no":
        nmm_required.append("raised_eyebrows_yn")
    if sentence_type == "conditional":
        nmm_required.append("raised_brows_conditional_if")
    if neg_info["has_negation"]:
        nmm_required.append("headshake_negation")

    unresolved_decisions: List[str] = [
        "word_order_is_engineering_hypothesis_not_universal_ISL",
    ]
    if nmm_required:
        unresolved_decisions.append("facial_non_manual_markers_blocked_0_tahin_morphs")
    for ci in context_items:
        if ci["status"] == "ambiguous_unresolved":
            unresolved_decisions.append(f"unresolved_lexical_ambiguity:{ci['word']}")

    return {
        "sentences": sentences,
        "sentence_type": sentence_type,
        "clauses": structured_clauses,
        "semantic_roles": semantic_roles,
        "time_expressions": time_exprs,
        "entities": entities,
        "proper_nouns": proper_nouns,
        "locations": locations,
        "technical_terms": phrase_info["technical_terms"],
        "discourse_references": {"pronouns": pronoun_refs, "sentence_count": len(sentences)},
        "negation": neg_info,
        "question_markers": {
            "is_question": q_type is not None,
            "question_type": q_type,
            "wh_words": wh_markers,
            "non_manual_required": "furrowed_brows" if q_type == "wh" else ("raised_eyebrows" if q_type == "yes_no" else None),
        },
        "modal_information": {"modals": [m["token"].upper() for m in modal_details], "details": modal_details, "tense_aspect": tense_aspect},
        "non_manual_markers": {
            "planned_markers": nmm_required,
            "avatar_render_status": "BLOCKED_0_MORPH_TARGETS",
        },
        "unresolved_linguistic_decisions": unresolved_decisions,
        "context_disambiguation": context_items,
    }
