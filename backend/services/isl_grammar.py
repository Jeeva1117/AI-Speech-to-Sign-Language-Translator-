"""
Indian Sign Language (ISL) Grammatical Gloss Translator
=========================================================
Converts English sentences into Indian Sign Language (ISL) gloss order
without mixing ASL labels or pretending word-for-word replacement is ISL:
  - Topic / Time markers placed first (e.g. TODAY, TOMORROW, YESTERDAY, MORNING)
  - Copula / auxiliary / article deletion (is, am, are, was, were, a, an, the, to, of...)
  - SOV reordering for simple transitive clauses (Subject -> Object -> Verb)
  - Clause-final Negation (NOT) and WH-question markers (WHAT, WHERE, WHEN, WHO, WHY, HOW)
  - Parallel corpus lookup against data/isl_dataset.json when exact match exists.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from services.isl_translator_v2 import build_english_understanding, segment_sentences
except ImportError:  # pragma: no cover
    from backend.services.isl_translator_v2 import build_english_understanding, segment_sentences

ROOT = Path(__file__).resolve().parent.parent.parent
ISL_CORPUS_PATH = ROOT / "data" / "isl_dataset.json"

ISL_STOP_WORDS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "the", "to", "of", "in", "on", "at", "for",
    "with", "about", "into", "by", "as",
    "do", "does", "did", "have", "has", "had", "will", "shall",
    "can", "could", "may", "might",
}

PRESERVED_MODALS = {"would", "should", "must"}
CLAUSE_CONNECTORS = {"because", "if", "when", "while", "although", "since", "unless", "and", "but", "or", "so"}
RELATIVE_MARKERS = {"who", "which", "that"}

TIME_WORDS = {"today", "tomorrow", "yesterday", "morning", "afternoon", "evening", "night", "now", "later", "week", "year", "day"}
WH_WORDS = {"what", "where", "when", "why", "who", "whom", "whose", "which", "how"}
NEG_WORDS = {"not", "cannot", "never", "no"}

PRONOUN_MAP = {
    "i": "I",
    "me": "ME",
    "my": "MY",
    "you": "YOU",
    "your": "YOUR",
    "he": "HE",
    "she": "SHE",
    "it": "IT",
    "we": "WE",
    "they": "THEY",
}

LEMMA_MAP = {
    "going": "GO", "goes": "GO", "went": "GO", "gone": "GO",
    "coming": "COME", "comes": "COME", "came": "COME",
    "eating": "EAT", "eats": "EAT", "ate": "EAT",
    "drinking": "DRINK", "drinks": "DRINK", "drank": "DRINK",
    "walking": "WALK", "walks": "WALK", "walked": "WALK",
    "running": "RUN", "runs": "RUN", "ran": "RUN",
    "studying": "STUDY", "studies": "STUDY", "studied": "STUDY",
    "learning": "LEARN", "learns": "LEARN", "learned": "LEARN",
    "working": "WORK", "works": "WORK", "worked": "WORK",
    "helping": "HELP", "helps": "HELP", "helped": "HELP",
    "sleeping": "SLEEP", "sleeps": "SLEEP", "slept": "SLEEP",
    "reading": "READ", "reads": "READ",
    "writing": "WRITE", "writes": "WRITE", "wrote": "WRITE",
    "waiting": "WAIT", "waits": "WAIT", "waited": "WAIT",
    "watching": "WATCH", "watches": "WATCH", "watched": "WATCH",
    "feeling": "FEEL", "feels": "FEEL", "felt": "FEEL",
    "making": "MAKE", "makes": "MAKE", "made": "MAKE",
    "seeing": "SEE", "sees": "SEE", "saw": "SEE",
    "thinking": "THINK", "thinks": "THINK", "thought": "THINK",
    "talking": "TALK", "talks": "TALK", "talked": "TALK",
    "saying": "SAY", "says": "SAY", "said": "SAY",
    "telling": "TELL", "tells": "TELL", "told": "TELL",
    "buying": "BUY", "buys": "BUY", "bought": "BUY",
    "giving": "GIVE", "gives": "GIVE", "gave": "GIVE",
    "taking": "TAKE", "takes": "TAKE", "took": "TAKE",
    "asking": "ASK", "asks": "ASK", "asked": "ASK",
    "showing": "SHOW", "shows": "SHOW", "showed": "SHOW",
    "understanding": "UNDERSTAND", "understands": "UNDERSTAND", "understood": "UNDERSTAND",
    "loving": "LOVE", "loves": "LOVE", "loved": "LOVE",
    "liking": "LIKE", "likes": "LIKE", "liked": "LIKE",
    "needing": "NEED", "needs": "NEED", "needed": "NEED",
    "wanting": "WANT", "wants": "WANT", "wanted": "WANT",
    "playing": "PLAY", "plays": "PLAY", "played": "PLAY",
    "cooking": "COOK", "cooks": "COOK", "cooked": "COOK",
    "calling": "CALL", "calls": "CALL", "called": "CALL",
    "closing": "CLOSE", "closes": "CLOSE", "closed": "CLOSE",
    "opening": "OPEN", "opens": "OPEN", "opened": "OPEN",
    "living": "LIVE", "lives": "LIVE", "lived": "LIVE",
    "visiting": "VISIT", "visits": "VISIT", "visited": "VISIT",
    "teaching": "TEACH", "teaches": "TEACH", "taught": "TEACH",
    "building": "BUILD", "builds": "BUILD", "built": "BUILD",
    "explaining": "EXPLAIN", "explains": "EXPLAIN", "explained": "EXPLAIN",
    "attending": "ATTEND", "attends": "ATTEND", "attended": "ATTEND",
    "improving": "IMPROVE", "improves": "IMPROVE", "improved": "IMPROVE",
    "becoming": "BECOME", "becomes": "BECOME", "became": "BECOME",
    "knowing": "KNOW", "knows": "KNOW", "knew": "KNOW", "known": "KNOW",
    "flying": "FLY", "flies": "FLY", "flew": "FLY",
    "turning": "TURN", "turns": "TURN", "turned": "TURN",
}

KNOWN_VERBS = set(LEMMA_MAP.values()) | {
    "GO", "COME", "EAT", "DRINK", "WALK", "RUN", "STUDY", "LEARN", "WORK", "HELP",
    "SLEEP", "READ", "WRITE", "WAIT", "WATCH", "FEEL", "MAKE", "SEE", "THINK", "TALK",
    "SAY", "TELL", "BUY", "GIVE", "TAKE", "ASK", "SHOW", "UNDERSTAND", "LOVE", "LIKE",
    "NEED", "WANT", "PLAY", "COOK", "CALL", "CLOSE", "OPEN", "MEET", "HEAR", "FIND", "STOP",
    "STAY", "COMPLETED", "COMPLETE", "RAINS", "RAIN", "SCORED", "SCORE",
    "LIVE", "VISIT", "TEACH", "BUILD", "EXPLAIN", "ATTEND", "IMPROVE", "BECOME", "KNOW", "FLY", "TURN",
}

CONTRACTIONS = {
    "don't": "do not", "dont": "do not",
    "doesn't": "does not", "doesnt": "does not",
    "didn't": "did not", "didnt": "did not",
    "can't": "cannot", "cant": "cannot",
    "won't": "will not", "wont": "will not",
    "i'm": "i am", "im": "i am",
    "you're": "you are", "youre": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is", "its": "it is",
    "what's": "what is", "whats": "what is",
    "where's": "where is", "wheres": "where is",
    "who's": "who is", "whos": "who is",
    "how's": "how is", "hows": "how is",
}


# Exact multi-word phrases that exist as single joined labels in INCLUDE (262 words)
INCLUDE_COMPOUND_PHRASES = {
    "good morning": "GOODMORNING",
    "good afternoon": "GOODAFTERNOON",
    "good evening": "GOODEVENING",
    "good night": "GOODNIGHT",
    "thank you": "THANKYOU",
    "how are you": "HOWAREYOU",
    "train station": "TRAINSTATION",
    "train ticket": "TRAINTICKET",
    "cell phone": "CELLPHONE",
    "all right": "ALRIGHT",
    "you all": "YOUPLURAL",
}

# Multi-word technical expressions preserved as atomic concepts before single-word lemmatization
PRESERVED_MULTIWORD_EXPRESSIONS = {
    "artificial intelligence": "ARTIFICIAL INTELLIGENCE",
    "machine learning": "MACHINE LEARNING",
    "natural language processing": "NATURAL LANGUAGE PROCESSING",
    "large language models": "LARGE LANGUAGE MODELS",
    "ai agent": "AI AGENT",
    "agentic ai": "AGENTIC AI",
}

# Exact synonym / spelling normalization onto existing INCLUDE labels (never substitutes unrelated concepts)
INCLUDE_EXACT_ALIASES = {
    "thanks": "THANKYOU",
    "big": "BIGLARGE",
    "large": "BIGLARGE",
    "small": "SMALLLITTLE",
    "little": "SMALLLITTLE",
    "store": "STOREORSHOP",
    "shop": "STOREORSHOP",
    "street": "STREETORROAD",
    "road": "STREETORROAD",
    "color": "COLOUR",
    "mobile": "CELLPHONE",
    "phone": "TELEPHONE",
    "tv": "TELEVISION",
    "tshirt": "TSHIRT",
    "t-shirt": "TSHIRT",
    "race": "RACEETHNICITY",
    "ethnicity": "RACEETHNICITY",
    "monsoon": "EXMONSOON",
}


def _load_isl_corpus() -> Dict[str, List[str]]:
    if not ISL_CORPUS_PATH.exists():
        return {}
    try:
        with open(ISL_CORPUS_PATH, "r", encoding="utf-8") as f:
            pairs = json.load(f)
        out = {}
        for p in pairs:
            inp = re.sub(r"[^\w\s]", "", p.get("input", "").lower()).strip()
            inp = " ".join(inp.split())
            toks = [t.strip().upper() for t in p.get("output", "").split() if t.strip()]
            if inp and toks:
                out[inp] = toks
        return out
    except Exception:
        return {}


def _apply_include_compounds(tokens: List[str]) -> Tuple[List[str], List[str]]:
    """Collapse exact INCLUDE multi-word labels (e.g. GOOD MORNING -> GOODMORNING) and exact aliases."""
    applied: List[str] = []
    # Multi-word sliding match (3-word then 2-word)
    i = 0
    merged: List[str] = []
    lowered = [t.lower() for t in tokens]
    while i < len(lowered):
        matched = False
        for n in (3, 2):
            if i + n <= len(lowered):
                phrase = " ".join(lowered[i:i + n])
                if phrase in INCLUDE_COMPOUND_PHRASES:
                    target = INCLUDE_COMPOUND_PHRASES[phrase]
                    merged.append(target)
                    applied.append(f"Normalized INCLUDE compound '{phrase}' -> {target}")
                    i += n
                    matched = True
                    break
                if phrase in PRESERVED_MULTIWORD_EXPRESSIONS:
                    target = PRESERVED_MULTIWORD_EXPRESSIONS[phrase]
                    merged.append(target)
                    applied.append(f"Preserved multi-word expression '{phrase}' as single concept")
                    i += n
                    matched = True
                    break
        if not matched:
            tok_l = lowered[i]
            if tok_l in INCLUDE_EXACT_ALIASES:
                target = INCLUDE_EXACT_ALIASES[tok_l]
                merged.append(target)
                applied.append(f"Normalized INCLUDE alias '{tok_l}' -> {target}")
            else:
                merged.append(tokens[i])
            i += 1
    return merged, applied


_TIME_EXPR_RE = re.compile(r"\b(\d{1,2}:\d{2})(?:\s*(am|pm|a\.m\.|p\.m\.))?\b|\b(\d{1,2})\s*(am|pm|a\.m\.|p\.m\.)\b", re.IGNORECASE)


def _strip_punctuation_preserve_unicode(text: str, keep_chars: str = "") -> str:
    """
    Strip Unicode punctuation/symbols while preserving all letters (L), combining marks (M,
    including Tamil virama/pulli U+0BCD and vowel signs), numbers (N), and whitespace.
    """
    nfc = unicodedata.normalize("NFC", text)
    out_chars: List[str] = []
    for ch in nfc:
        if ch in keep_chars or ch.isspace():
            out_chars.append(ch)
            continue
        cat = unicodedata.category(ch)
        # Keep Letters (L*), Combining Marks (M*), and Numbers (N*)
        if cat[0] in ("L", "M", "N"):
            out_chars.append(ch)
    return "".join(out_chars)


def normalize_text_preserve_unicode(sentence: str) -> Dict[str, Any]:
    """
    Stage 1 (Normalization): Normalize NFC Unicode without corrupting combining marks (e.g. Tamil virama),
    expand contractions, and protect time expressions (e.g. '10:30 AM') from stopword deletion.
    """
    original = sentence
    nfc = unicodedata.normalize("NFC", sentence).strip()
    is_question = "?" in nfc

    # Protect time expressions (e.g. "10:30 AM", "9 PM") before punctuation stripping / stopword removal
    protected_times: Dict[str, List[str]] = {}

    def _repl_time(m: re.Match) -> str:
        idx = len(protected_times)
        key = f"__TIME_{idx}__"
        if m.group(1):
            hhmm = m.group(1)
            mer = (m.group(2) or "").replace(".", "").upper()
            protected_times[key] = [hhmm, mer] if mer else [hhmm]
        else:
            hh = m.group(3)
            mer = m.group(4).replace(".", "").upper()
            protected_times[key] = [hh, mer]
        return f" {key} "

    text_time_safe = _TIME_EXPR_RE.sub(_repl_time, nfc)

    # Expand English contractions while keeping clause delimiters (.,;?) for Stage 2 parsing
    words_exp: List[str] = []
    for w in text_time_safe.split():
        if w in protected_times:
            words_exp.append(w)
            continue
        cw = _strip_punctuation_preserve_unicode(w.lower(), keep_chars="'")
        if cw in CONTRACTIONS:
            words_exp.extend(CONTRACTIONS[cw].split())
        else:
            words_exp.append(w)

    cleaned_with_delims = _strip_punctuation_preserve_unicode(" ".join(words_exp), keep_chars=",.;?_:")
    cleaned_with_delims = " ".join(cleaned_with_delims.split())
    flat_norm = _strip_punctuation_preserve_unicode(" ".join(words_exp), keep_chars="_:").lower()
    flat_norm = " ".join(flat_norm.split())

    return {
        "original": original,
        "nfc": nfc,
        "is_question": is_question,
        "cleaned_with_delims": cleaned_with_delims,
        "flat_norm": flat_norm,
        "protected_times": protected_times,
    }


def parse_english_clauses(norm_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Stage 2A (English Parsing): Segment normalized text into ordered clauses with explicit connectors
    so SOV reordering stays strictly within each clause rather than crossing clause boundaries.
    """
    text = norm_info["cleaned_with_delims"]
    protected_times = norm_info["protected_times"]
    if not text:
        return []

    # Split on hard sentence boundaries first (., ;, ?, !) then handle commas & connectors
    raw_segments = [seg.strip() for seg in re.split(r"[.;?!]+", text) if seg.strip()]
    clauses: List[Dict[str, Any]] = []

    for seg in raw_segments:
        # Tokenize keeping commas attached/split cleanly
        seg_tokens = []
        for raw_tok in seg.replace(",", " , ").split():
            if raw_tok in protected_times:
                seg_tokens.extend((t, True) for t in protected_times[raw_tok])
            else:
                seg_tokens.append((raw_tok, False))

        curr_tokens: List[Tuple[str, bool]] = []
        curr_connector: str | None = None
        curr_is_relative = False

        for idx, (tok, is_time) in enumerate(seg_tokens):
            tok_l = tok.lower()
            if tok == ",":
                if curr_tokens:
                    clauses.append({"connector": curr_connector, "tokens": curr_tokens, "is_relative": curr_is_relative})
                    curr_tokens = []
                    curr_connector = None
                    curr_is_relative = False
                continue

            if not is_time and tok_l in CLAUSE_CONNECTORS and not (idx == 0 and norm_info["is_question"] and tok_l in WH_WORDS):
                if curr_tokens:
                    clauses.append({"connector": curr_connector, "tokens": curr_tokens, "is_relative": curr_is_relative})
                    curr_tokens = []
                    curr_is_relative = False
                curr_connector = tok_l.upper()
                continue

            # Relative pronoun ('who'/'which'/'that') inside a clause after a subject noun
            if not is_time and tok_l in RELATIVE_MARKERS and len(curr_tokens) >= 1 and not norm_info["is_question"]:
                clauses.append({"connector": curr_connector, "tokens": curr_tokens, "is_relative": curr_is_relative})
                curr_tokens = []
                curr_connector = tok_l.upper()
                curr_is_relative = True
                continue

            curr_tokens.append((tok, is_time))

        if curr_tokens:
            clauses.append({"connector": curr_connector, "tokens": curr_tokens, "is_relative": curr_is_relative})

    return clauses


def _clause_to_isl_gloss(clause: Dict[str, Any], is_question: bool) -> Tuple[List[str], List[str]]:
    """Stage 2B (Gloss Generation): Convert a single parsed clause into ISL gloss tokens."""
    rules: List[str] = []
    raw_pairs: List[Tuple[str, bool]] = clause["tokens"]
    raw_words = [t for t, _ in raw_pairs]
    time_flags = [is_t for _, is_t in raw_pairs]

    # Pre-merge compound phrases on non-time tokens
    merged_words, pre_comp_rules = _apply_include_compounds(raw_words)
    rules.extend(pre_comp_rules)

    # Track protected time tokens by value set from raw_pairs
    protected_time_vals = {t.upper() for t, is_t in raw_pairs if is_t}

    time_markers: List[str] = []
    wh_markers: List[str] = []
    neg_markers: List[str] = []
    core_tokens: List[str] = []

    for w in merged_words:
        wl = w.lower()
        wu = w.upper()
        if wu in PRESERVED_MULTIWORD_EXPRESSIONS.values():
            core_tokens.append(wu)
            continue
        if wu in protected_time_vals:
            time_markers.append(wu)
            continue
        if wl in NEG_WORDS:
            neg_markers.append("NOT")
            continue
        if wl in ISL_STOP_WORDS:
            continue
        if wl in TIME_WORDS:
            time_markers.append(wu)
            continue
        if wl in WH_WORDS and (is_question or not clause.get("is_relative")):
            wh_markers.append(wu)
            continue
        if wl in PRESERVED_MODALS:
            core_tokens.append(wu)
            continue
        if wl in PRONOUN_MAP:
            core_tokens.append(PRONOUN_MAP[wl])
        elif wl in LEMMA_MAP:
            core_tokens.append(LEMMA_MAP[wl])
        else:
            core_tokens.append(wu)

    # Apply simple SOV reordering strictly within this single clause
    reordered = list(core_tokens)
    if len(core_tokens) >= 3:
        verb_idx = next((idx for idx, tok in enumerate(core_tokens) if tok in KNOWN_VERBS), None)
        if verb_idx is not None and 0 < verb_idx < len(core_tokens) - 1:
            subj_part = core_tokens[:verb_idx]
            verb_tok = core_tokens[verb_idx]
            obj_part = core_tokens[verb_idx + 1:]
            reordered = subj_part + obj_part + [verb_tok]
            rules.append(f"Applied ISL SOV reordering within clause: {verb_tok} moved after object")
    elif len(core_tokens) == 2 and core_tokens[0] in KNOWN_VERBS and core_tokens[1] not in KNOWN_VERBS:
        reordered = [core_tokens[1], core_tokens[0]]
        rules.append("Applied ISL OV clause ordering")

    if time_markers:
        rules.append(f"Placed time topic first in clause: {', '.join(time_markers)}")
    if neg_markers:
        rules.append("Placed negation marker at clause end")
    if wh_markers:
        rules.append(f"Placed WH-question marker at clause end: {', '.join(wh_markers)}")

    prefix = [clause["connector"]] if clause.get("connector") else []
    combined = prefix + time_markers + reordered + neg_markers + wh_markers
    final_tokens, comp_rules = _apply_include_compounds(combined)
    rules.extend(comp_rules)
    return final_tokens, rules


def _single_sentence_to_isl_gloss(sentence: str) -> Tuple[List[str], List[str], Dict[str, Any], List[Dict[str, Any]]]:
    norm_info = normalize_text_preserve_unicode(sentence)
    if not norm_info["flat_norm"]:
        return [], ["Empty input"], norm_info, []

    # Exact single-sentence parallel corpus lookup (only when no protected time tokens)
    corpus = _load_isl_corpus()
    if not norm_info["protected_times"] and norm_info["flat_norm"] in corpus:
        toks, comp_rules = _apply_include_compounds(corpus[norm_info["flat_norm"]])
        rules = [f"Matched unvalidated engineering parallel corpus entry '{norm_info['flat_norm']}' (not expert-validated)"]
        rules.extend(comp_rules)
        clauses = parse_english_clauses(norm_info)
        return toks, rules, norm_info, clauses

    clauses = parse_english_clauses(norm_info)
    all_tokens: List[str] = []
    all_rules: List[str] = []
    if len(clauses) > 1:
        all_rules.append(f"Segmented sentence into {len(clauses)} clauses (boundary-preserving)")

    for cl in clauses:
        cl_toks, cl_rules = _clause_to_isl_gloss(cl, is_question=norm_info["is_question"])
        all_tokens.extend(cl_toks)
        all_rules.extend(cl_rules)

    if not all_rules:
        all_rules.append("Applied ISL copula/article deletion & lemmatization")
    return all_tokens, all_rules, norm_info, clauses


def english_to_isl_gloss(sentence: str) -> Tuple[List[str], List[str]]:
    """
    Convert English (or mixed-Unicode) sentence(s) to ISL gloss tokens and return (tokens, rules_applied).
    Segments multi-sentence inputs so unrelated sentences never mix context or clauses.
    """
    sentences = segment_sentences(sentence)
    if not sentences:
        return [], ["Empty input"]
    if len(sentences) == 1:
        toks, rules, _, _ = _single_sentence_to_isl_gloss(sentences[0])
        return toks, rules

    all_tokens: List[str] = []
    all_rules: List[str] = [f"Segmented input into {len(sentences)} independent sentences"]
    for sent in sentences:
        toks, rules, _, _ = _single_sentence_to_isl_gloss(sent)
        all_tokens.extend(toks)
        all_rules.extend(rules)
    return all_tokens, all_rules


def plan_isl_sequence(
    sentence: str,
    isl_index: Dict[str, Any],
    translation_mode: str = "ASL_GRAMMATICAL",
    fingerspell_oov: bool = True,
) -> Dict[str, Any]:
    """
    Build an ordered ISL animation sequence with explicit verified vs unsupported
    reporting and two-handed ISL fingerspelling expansion for OOV words.
    Never substitutes an unrelated sign.
    """
    if not sentence.strip():
        return {
            "original_input": sentence,
            "normalized_text": "",
            "translation_status": "RULE_BASED_UNVALIDATED_SOV",
            "expert_validated": False,
            "gloss_tokens": [],
            "play_tokens": [],
            "animations": [],
            "urls": [],
            "sign_status": {},
            "sign_sources": {},
            "unsupported_words": [],
            "fingerspelled_words": [],
            "rules_applied": ["Empty input"],
        }

    norm_info = normalize_text_preserve_unicode(sentence)
    all_clauses: List[Dict[str, Any]] = []
    for sent in segment_sentences(sentence):
        _, _, s_norm, s_clauses = _single_sentence_to_isl_gloss(sent)
        # Attach lightweight role lists for structured understanding
        for cl in s_clauses:
            verbs: List[str] = []
            non_verbs: List[str] = []
            for w, is_t in cl.get("tokens", []):
                if is_t:
                    continue
                wu = LEMMA_MAP.get(w.lower(), w.upper())
                if wu in KNOWN_VERBS:
                    verbs.append(wu)
                elif w.lower() not in ISL_STOP_WORDS and w.lower() not in NEG_WORDS and w.lower() not in WH_WORDS:
                    non_verbs.append(wu)
            cl["verbs"] = verbs
            cl["non_verbs"] = non_verbs
            cl["time"] = [w.upper() for w, is_t in cl.get("tokens", []) if is_t or w.lower() in TIME_WORDS]
            cl["neg"] = ["NOT" for w, _ in cl.get("tokens", []) if w.lower() in NEG_WORDS]
            cl["wh"] = [w.upper() for w, _ in cl.get("tokens", []) if w.lower() in WH_WORDS]
            cl["modals"] = [w.upper() for w, _ in cl.get("tokens", []) if w.lower() in PRESERVED_MODALS]
        all_clauses.extend(s_clauses)

    if translation_mode == "WORD_BY_WORD_DEMO":
        raw_gloss = [_strip_punctuation_preserve_unicode(w, keep_chars=":").upper() for w in sentence.split()]
        gloss_tokens = [t for t in raw_gloss if t]
        rules_applied = ["ISL Word-by-Word Demo mode"]
    else:
        gloss_tokens, rules_applied = english_to_isl_gloss(sentence)

    understanding = build_english_understanding(sentence, norm_info, all_clauses, gloss_tokens)
    ambiguous_words_map = {
        item["word"]: item for item in understanding["context_disambiguation"]
    }

    play_tokens: List[str] = []
    animations: List[str] = []
    urls: List[str] = []
    sign_status: Dict[str, str] = {}
    sign_sources: Dict[str, str] = {}
    vocabulary_resolution: List[Dict[str, Any]] = []
    unsupported_words: List[str] = []
    fingerspelled_words: List[str] = []

    supported_concepts: List[str] = []
    for tok in gloss_tokens:
        tok_low = tok.lower()
        amb_info = ambiguous_words_map.get(tok_low)
        if tok_low in isl_index:
            supported_concepts.append(tok_low)
            sign_status[tok_low] = "verified_isl_include"
            sign_sources[tok_low] = "dataset_derived_include_unreviewed"
            vocabulary_resolution.append({
                "gloss": tok_low,
                "provenance": "ISL_SOURCE_BACKED",
                "resolution": "direct_dataset_derived",
                "source": "dataset_derived_include_unreviewed",
                "expert_validated": False,
                "ambiguity": amb_info,
            })
            play_tokens.append(tok_low)
            animations.append(f"{tok_low}.glb")
            urls.append(f"/api/isl/sign-motion/{tok_low}")
        else:
            unsupported_words.append(tok_low)
            if fingerspell_oov and tok_low.isascii() and tok_low.isalnum():
                sign_status[tok_low] = "unsupported"
                sign_sources[tok_low] = "fingerspelling_fallback_reference_based"
                fingerspelled_words.append(tok_low)
                vocabulary_resolution.append({
                    "gloss": tok_low,
                    "provenance": "AMBIGUOUS" if (amb_info and amb_info["status"] == "ambiguous_unresolved") else "FINGERSPELLING_REFERENCE_ONLY",
                    "resolution": "ambiguous_unresolved" if (amb_info and amb_info["status"] == "ambiguous_unresolved") else "fingerspelling_fallback",
                    "source": "fingerspelling_fallback_reference_based",
                    "expert_validated": False,
                    "ambiguity": amb_info,
                })
                for ch in tok_low:
                    fs_tok = f"fs:{ch}"
                    sign_status[fs_tok] = "fingerspell"
                    sign_sources[fs_tok] = "reference_based_experimental_fk_unreviewed"
                    play_tokens.append(fs_tok)
                    animations.append(f"{fs_tok}.glb")
                    urls.append(f"/api/isl/fingerspell/{ch}")
            else:
                sign_status[tok_low] = "unsupported"
                sign_sources[tok_low] = "unsupported"
                vocabulary_resolution.append({
                    "gloss": tok_low,
                    "provenance": "UNSUPPORTED",
                "resolution": "unsupported",
                    "source": "unsupported",
                    "expert_validated": False,
                    "ambiguity": amb_info,
                })
                play_tokens.append(tok_low)
                animations.append(f"{tok_low}.glb")
                urls.append(f"/api/isl/sign-motion/{tok_low}")

    direct_count = sum(1 for v in sign_status.values() if v == "verified_isl_include")
    if direct_count == 0:
        s4c_status = "UNSUPPORTED_CONTENT"
    elif unsupported_words:
        s4c_status = "PARTIALLY_SUPPORTED"
    else:
        s4c_status = "RULE_BASED_UNVALIDATED"

    nmm = dict(understanding.get("non_manual_markers") or {})
    nmm["visually_expressed_on_avatar"] = False
    nmm["avatar_facial_morph_targets"] = 0

    return {
        "original_input": sentence,
        "normalized_text": norm_info["flat_norm"],
        "translation_status": "RULE_BASED_UNVALIDATED_SOV",
        "stage4c_translation_status": s4c_status,
        "expert_validated": False,
        "requires_linguistic_review": True,
        "validation_notes": "Rule-based engineering translation; not validated by Deaf/qualified ISL experts.",
        "sentence_type": understanding["sentence_type"],
        "clauses": understanding["clauses"],
        "semantic_roles": understanding["semantic_roles"],
        "time_expressions": understanding["time_expressions"],
        "entities": understanding["entities"],
        "proper_nouns": understanding["proper_nouns"],
        "locations": understanding["locations"],
        "discourse_references": understanding["discourse_references"],
        "negation": understanding["negation"],
        "question_markers": understanding["question_markers"],
        "modal_information": understanding["modal_information"],
        "non_manual_markers": nmm,
        "unresolved_linguistic_decisions": understanding["unresolved_linguistic_decisions"],
        "context_disambiguation": understanding["context_disambiguation"],
        "isl_gloss_sequence": [t.lower() for t in gloss_tokens],
        "gloss_tokens": [t.lower() for t in gloss_tokens],
        "supported_concepts": supported_concepts,
        "fallback_concepts": list(fingerspelled_words),
        "vocabulary_resolution": vocabulary_resolution,
        "play_tokens": play_tokens,
        "animations": animations,
        "urls": urls,
        "sign_status": sign_status,
        "sign_sources": sign_sources,
        "unsupported_words": unsupported_words,
        "fingerspelled_words": fingerspelled_words,
        "rules_applied": rules_applied,
    }
