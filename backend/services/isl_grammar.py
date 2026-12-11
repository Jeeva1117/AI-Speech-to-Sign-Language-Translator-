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
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
ISL_CORPUS_PATH = ROOT / "data" / "isl_dataset.json"

ISL_STOP_WORDS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "the", "to", "of", "in", "on", "at", "for",
    "with", "about", "into", "from", "by", "as",
    "do", "does", "did", "have", "has", "had", "will", "would", "shall", "should",
    "can", "could", "may", "might", "and", "or",
}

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
}

KNOWN_VERBS = set(LEMMA_MAP.values()) | {
    "GO", "COME", "EAT", "DRINK", "WALK", "RUN", "STUDY", "LEARN", "WORK", "HELP",
    "SLEEP", "READ", "WRITE", "WAIT", "WATCH", "FEEL", "MAKE", "SEE", "THINK", "TALK",
    "SAY", "TELL", "BUY", "GIVE", "TAKE", "ASK", "SHOW", "UNDERSTAND", "LOVE", "LIKE",
    "NEED", "WANT", "PLAY", "COOK", "CALL", "CLOSE", "OPEN", "MEET", "HEAR", "FIND", "STOP",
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


def english_to_isl_gloss(sentence: str) -> Tuple[List[str], List[str]]:
    """
    Convert English sentence to ISL gloss tokens and return (tokens, rules_applied).
    Applies:
      1. Verified parallel ISL corpus lookup when exact sentence matches.
      2. Contraction expansion, stop-word deletion, lemmatization.
      3. Time-first + SOV + clause-final WH / Negation ordering.
      4. Exact INCLUDE compound/alias normalization (no unrelated substitutions).
    """
    rules: List[str] = []
    raw_clean = sentence.lower().strip()
    words_exp: List[str] = []
    for w in raw_clean.split():
        cw = re.sub(r"[^\w\']", "", w)
        if cw in CONTRACTIONS:
            words_exp.extend(CONTRACTIONS[cw].split())
        else:
            words_exp.append(w)
    norm_str = re.sub(r"[^\w\s]", "", " ".join(words_exp)).strip()
    norm_str = " ".join(norm_str.split())

    if not norm_str:
        return [], ["Empty input"]

    corpus = _load_isl_corpus()
    if norm_str in corpus:
        toks, comp_rules = _apply_include_compounds(corpus[norm_str])
        rules.append(f"Matched verified ISL parallel corpus sentence '{norm_str}' (SOV)")
        rules.extend(comp_rules)
        return toks, rules

    raw_tokens, pre_comp_rules = _apply_include_compounds(norm_str.split())
    rules.extend(pre_comp_rules)
    time_markers: List[str] = []
    wh_markers: List[str] = []
    neg_markers: List[str] = []
    core_tokens: List[str] = []

    for w in raw_tokens:
        if w in NEG_WORDS:
            neg_markers.append("NOT")
            continue
        if w in ISL_STOP_WORDS:
            continue
        if w in TIME_WORDS:
            time_markers.append(w.upper())
            continue
        if w in WH_WORDS:
            wh_markers.append(w.upper())
            continue
        if w in PRONOUN_MAP:
            core_tokens.append(PRONOUN_MAP[w])
        elif w in LEMMA_MAP:
            core_tokens.append(LEMMA_MAP[w])
        else:
            core_tokens.append(w.upper())

    # Apply simple SOV reordering: if core has [Subject, Verb, Object...] -> [Subject, Object..., Verb]
    reordered = list(core_tokens)
    if len(core_tokens) >= 3:
        verb_idx = next((idx for idx, tok in enumerate(core_tokens) if tok in KNOWN_VERBS), None)
        if verb_idx is not None and 0 < verb_idx < len(core_tokens) - 1:
            subj_part = core_tokens[:verb_idx]
            verb_tok = core_tokens[verb_idx]
            obj_part = core_tokens[verb_idx + 1:]
            reordered = subj_part + obj_part + [verb_tok]
            rules.append(f"Applied ISL SOV reordering: {verb_tok} moved after object")
    elif len(core_tokens) == 2 and core_tokens[0] in KNOWN_VERBS and core_tokens[1] not in KNOWN_VERBS:
        # Imperative/simple VO -> OV in ISL (e.g. "open door" -> "DOOR OPEN")
        reordered = [core_tokens[1], core_tokens[0]]
        rules.append("Applied ISL OV clause ordering")

    if time_markers:
        rules.append(f"Placed time topic first: {', '.join(time_markers)}")
    if neg_markers:
        rules.append("Placed negation marker at clause end (ISL grammar)")
    if wh_markers:
        rules.append(f"Placed WH-question marker at clause end: {', '.join(wh_markers)}")
    if not rules:
        rules.append("Applied ISL copula/article deletion & lemmatization")

    combined = time_markers + reordered + neg_markers + wh_markers
    final_tokens, comp_rules = _apply_include_compounds(combined)
    rules.extend(comp_rules)
    return final_tokens, rules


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
            "gloss_tokens": [],
            "play_tokens": [],
            "animations": [],
            "urls": [],
            "sign_status": {},
            "unsupported_words": [],
            "fingerspelled_words": [],
            "rules_applied": ["Empty input"],
        }

    if translation_mode == "WORD_BY_WORD_DEMO":
        raw_gloss = [re.sub(r"[^\w]", "", w).upper() for w in sentence.split()]
        gloss_tokens = [t for t in raw_gloss if t]
        rules_applied = ["ISL Word-by-Word Demo mode"]
    else:
        gloss_tokens, rules_applied = english_to_isl_gloss(sentence)

    play_tokens: List[str] = []
    animations: List[str] = []
    urls: List[str] = []
    sign_status: Dict[str, str] = {}
    unsupported_words: List[str] = []
    fingerspelled_words: List[str] = []

    for tok in gloss_tokens:
        tok_low = tok.lower()
        if tok_low in isl_index:
            sign_status[tok_low] = "verified_isl_include"
            play_tokens.append(tok_low)
            animations.append(f"{tok_low}.glb")
            urls.append(f"/api/isl/sign-motion/{tok_low}")
        else:
            unsupported_words.append(tok_low)
            if fingerspell_oov and tok_low.isalnum():
                sign_status[tok_low] = "unsupported"
                fingerspelled_words.append(tok_low)
                for ch in tok_low:
                    fs_tok = f"fs:{ch}"
                    sign_status[fs_tok] = "fingerspell"
                    play_tokens.append(fs_tok)
                    animations.append(f"{fs_tok}.glb")
                    urls.append(f"/api/isl/fingerspell/{ch}")
            else:
                sign_status[tok_low] = "unsupported"
                play_tokens.append(tok_low)
                animations.append(f"{tok_low}.glb")
                urls.append(f"/api/isl/sign-motion/{tok_low}")

    return {
        "gloss_tokens": [t.lower() for t in gloss_tokens],
        "play_tokens": play_tokens,
        "animations": animations,
        "urls": urls,
        "sign_status": sign_status,
        "unsupported_words": unsupported_words,
        "fingerspelled_words": fingerspelled_words,
        "rules_applied": rules_applied,
    }
