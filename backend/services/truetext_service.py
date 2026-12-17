"""
Microsoft TrueText Engine & Context-Aware ASL Translation Planner
================================================================
Reproduces the engineering principles demonstrated in Microsoft's 2016
Microsoft Research and ProDeaf Speech-to-Sign Language demonstration:
  1. TrueText Disfluency Removal (um, uh, er, ah, like, you know)
  2. False-start & Immediate Repetition Cleaning ("hello hello" -> "hello")
  3. Case and Punctuation Normalization
  4. Greedy Multi-Word Phrase Resolution ("thank you" -> THANK_YOU)
  5. Translation Planning Modes:
     - ASL_GRAMMATICAL: Natural ASL grammar (copula drop, article drop, pronoun mapping, lemmatization)
     - WORD_BY_WORD_DEMO: Literal sequential token demonstration mode
  6. Explicit Supported-Vocabulary Verification & Missing Sign Detection
"""

import re
import json
import unicodedata
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
LANDMARKS_DIR = DATASET_DIR / "WLASL" / "landmarks"

# Conversational disfluencies and fillers targeted by TrueText
DISFLUENCIES = {
    "um", "uh", "er", "ah", "like", "you know", "hmm", "well", "actually", "basically"
}

# English stop words omitted in grammatical ASL
ASL_STOP_WORDS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "the", "to", "of", "in", "on", "at", "for",
    "with", "about", "into", "through", "during", "before", "after",
    "above", "below", "from", "up", "down",
    "do", "does", "did", "have", "has", "had", "and"
}

PRONOUN_MAP = {
    "i": "ME",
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
    "eating": "EAT", "eats": "EAT", "ate": "EAT",
    "drinking": "DRINK", "drinks": "DRINK", "drank": "DRINK",
    "walking": "WALK", "walks": "WALK", "walked": "WALK",
    "running": "RUN", "runs": "RUN", "ran": "RUN",
    "studying": "STUDY", "studies": "STUDY", "studied": "STUDY",
    "learning": "LEARN", "learns": "LEARN", "learned": "LEARN",
    "working": "WORK", "works": "WORK", "worked": "WORK",
    "helping": "HELP", "helps": "HELP", "helped": "HELP",
    "sleeping": "SLEEP", "sleeps": "SLEEP", "slept": "SLEEP",
    "reading": "READ", "reads": "READ", "writing": "WRITE", "writes": "WRITE", "wrote": "WRITE",
    "waiting": "WAIT", "waits": "WAIT", "waited": "WAIT",
    "watching": "WATCH", "watches": "WATCH", "watched": "WATCH",
    "feeling": "FEEL", "feels": "FEEL", "felt": "FEEL",
    "making": "MAKE", "makes": "MAKE", "made": "MAKE",
    "seeing": "SEE", "sees": "SEE", "saw": "SEE", "seen": "SEE",
    "thinking": "THINK", "thinks": "THINK", "thought": "THINK",
    "talking": "TALK", "talks": "TALK", "talked": "TALK",
    "saying": "SAY", "says": "SAY", "said": "SAY",
    "telling": "TELL", "tells": "TELL", "told": "TELL",
    "buying": "BUY", "buys": "BUY", "bought": "BUY",
    "giving": "GIVE", "gives": "GIVE", "gave": "GIVE",
    "taking": "TAKE", "takes": "TAKE", "took": "TAKE",
    "asking": "ASK", "asks": "ASK", "asked": "ASK",
    "showing": "SHOW", "shows": "SHOW", "showed": "SHOW",
    "understanding": "KNOW", "understand": "KNOW", "understands": "KNOW", "understood": "KNOW",
}

CONTRACTIONS = {
    "don't": "do not", "dont": "do not",
    "doesn't": "does not", "doesnt": "does not",
    "didn't": "did not", "didnt": "did not",
    "can't": "cannot", "cant": "cannot", "cannot": "cannot",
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

# Verified high-priority multi-word phrases and their canonical token sequences
VERIFIED_PHRASES = {
    "thank you": ["thankyou.glb"],
    "thanks": ["thankyou.glb"],
    "good morning": ["good.glb", "morning.glb"],
    "good night": ["good.glb", "night.glb"],
    "goodbye": ["goodbye.glb"],
    "how are you": ["how.glb", "you.glb"],
    "what is your name": ["you.glb", "name.glb", "what.glb"],
    "i do not understand": ["me.glb", "not.glb", "understand.glb"],
    "please help me": ["please.glb", "help.glb", "me.glb"],
    "nice to meet you": ["nice.glb", "meet.glb", "you.glb"],
}

VERIFIED_PROCEDURAL_SET = {
    "thankyou", "thanks", "hello", "hi", "hey", "you", "your",
    "good", "morning", "me", "i", "my", "bye", "goodbye",
    "please", "sorry", "eat", "food", "drink", "water", "yes", "no",
    "happy", "sad", "help", "home", "school", "love", "friend", "family"
}


class TrueTextNormalizer:
    """
    Implements Microsoft TrueText-style conversational speech normalization.
    """

    @classmethod
    def clean_disfluencies(cls, text: str) -> Tuple[str, List[str]]:
        """
        Removes conversational fillers (e.g. 'um', 'uh', 'like') from the transcript.
        Returns cleaned text and the list of stripped disfluencies.
        """
        tokens = text.split()
        cleaned_tokens = []
        stripped = []

        i = 0
        n = len(tokens)
        while i < n:
            word = re.sub(r"[^\w\']", "", tokens[i]).lower()
            # Check 2-word disfluency like "you know"
            if i + 1 < n:
                next_clean = re.sub(r"[^\w\']", "", tokens[i+1]).lower()
                two_word = f"{word} {next_clean}"
                if two_word in DISFLUENCIES:
                    stripped.append(two_word)
                    i += 2
                    continue

            if word in DISFLUENCIES:
                stripped.append(word)
                i += 1
            else:
                cleaned_tokens.append(tokens[i])
                i += 1

        return " ".join(cleaned_tokens), stripped

    @classmethod
    def remove_immediate_repetitions(cls, text: str) -> Tuple[str, List[str]]:
        """
        Eliminates stutters and immediate word/phrase repetitions (e.g. 'hello hello', 'I want I want').
        Returns cleaned text and list of removed repetitions.
        """
        tokens = text.split()
        if not tokens:
            return "", []

        cleaned = []
        removed = []
        i = 0
        n = len(tokens)

        while i < n:
            word_i = re.sub(r"[^\w\']", "", tokens[i]).lower()
            
            # Check 2-word phrase repetition: (A B) (A B)
            if i + 3 < n:
                w1 = re.sub(r"[^\w\']", "", tokens[i]).lower()
                w2 = re.sub(r"[^\w\']", "", tokens[i+1]).lower()
                w3 = re.sub(r"[^\w\']", "", tokens[i+2]).lower()
                w4 = re.sub(r"[^\w\']", "", tokens[i+3]).lower()
                if (w1, w2) == (w3, w4):
                    removed.append(f"{tokens[i]} {tokens[i+1]}")
                    cleaned.extend([tokens[i], tokens[i+1]])
                    i += 4
                    continue

            # Check single word repetition: A A
            if i + 1 < n:
                word_next = re.sub(r"[^\w\']", "", tokens[i+1]).lower()
                if word_i and word_i == word_next:
                    removed.append(tokens[i+1])
                    cleaned.append(tokens[i])
                    i += 2
                    while i < n and re.sub(r"[^\w\']", "", tokens[i]).lower() == word_i:
                        removed.append(tokens[i])
                        i += 1
                    continue

            cleaned.append(tokens[i])
            i += 1

        return " ".join(cleaned), removed

    @classmethod
    def expand_contractions(cls, text: str) -> str:
        words = text.split()
        expanded = []
        for w in words:
            clean_w = re.sub(r"[^\w\']", "", w).lower()
            if clean_w in CONTRACTIONS:
                expanded.extend(CONTRACTIONS[clean_w].split())
            else:
                expanded.append(w)
        return " ".join(expanded)

    @classmethod
    def normalize(cls, raw_transcript: str) -> Dict[str, Any]:
        """
        Full TrueText Pipeline:
          1. Disfluency Removal
          2. Repetition & Stutter Cleaning
          3. Contraction Expansion
          4. Casing & Punctuation Cleanup
        """
        raw_clean = unicodedata.normalize("NFC", raw_transcript or "").strip()
        no_disfluency, disfluencies_removed = cls.clean_disfluencies(raw_clean)
        no_repeats, repetitions_removed = cls.remove_immediate_repetitions(no_disfluency)
        expanded = unicodedata.normalize("NFC", cls.expand_contractions(no_repeats))
        unicode_safe_text = " ".join(expanded.split())

        # Strip non-word punctuation while strictly preserving Unicode Letters (L*),
        # Combining Marks (M*, e.g. Tamil virama), Numbers (N*), whitespace, and time ':'
        safe_chars: List[str] = []
        for idx, ch in enumerate(unicode_safe_text):
            if ch.isspace():
                safe_chars.append(ch)
                continue
            if ch == ":" and 0 < idx < len(unicode_safe_text) - 1 and unicode_safe_text[idx - 1].isdigit() and unicode_safe_text[idx + 1].isdigit():
                safe_chars.append(ch)
                continue
            cat = unicodedata.category(ch)
            if cat[0] in ("L", "M", "N"):
                safe_chars.append(ch)
        clean_text = " ".join("".join(safe_chars).split())

        return {
            "raw_input": raw_transcript,
            "cleaned_text": clean_text,
            "unicode_safe_text": unicode_safe_text,
            "disfluencies_removed": disfluencies_removed,
            "repetitions_removed": repetitions_removed,
            "has_corrections": bool(disfluencies_removed or repetitions_removed),
        }


class ContextAwareTranslationPlanner:
    """
    Plans sign-language delivery from TrueText normalized English.
    Supports:
      - ASL_GRAMMATICAL: Natural American Sign Language translation.
      - WORD_BY_WORD_DEMO: Educational verbatim demonstration.
    """

    @classmethod
    def plan_translation(
        cls,
        normalized_text: str,
        mode: str = "ASL_GRAMMATICAL",
        catalog_phrases: Optional[Dict[str, Any]] = None,
        catalog_words: Optional[Dict[str, Any]] = None,
        anim_mapping: Optional[Dict[str, Any]] = None,
        alphabet_mapping: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Translates normalized text into ordered sign animation tokens,
        verifying each against the dataset catalog and signing-space constraints.
        """
        mode = mode.upper()
        if mode not in ("ASL_GRAMMATICAL", "WORD_BY_WORD_DEMO"):
            mode = "ASL_GRAMMATICAL"

        phrases = catalog_phrases or VERIFIED_PHRASES
        words_cat = catalog_words or {}
        anim_map = anim_mapping or {}
        alphabet = alphabet_mapping or {}

        norm_lower = normalized_text.lower().strip()
        if not norm_lower:
            return {
                "mode": mode,
                "input": normalized_text,
                "animations": [],
                "urls": [],
                "tokens": [],
                "gloss_sequence": "",
                "sign_status": {},
                "unsupported_tokens": [],
                "rules_applied": []
            }

        # 1. Direct Multi-Word Phrase Match (Greedy)
        if norm_lower in phrases:
            anims = list(phrases[norm_lower])
            tokens = [a.replace(".glb", "") for a in anims]
            status_map = {t: cls._check_sign_status(t) for t in tokens}
            return {
                "mode": mode,
                "input": normalized_text,
                "animations": anims,
                "urls": [f"/assets/animations/{a}" for a in anims],
                "tokens": tokens,
                "gloss_sequence": " ".join(tokens).upper(),
                "sign_status": status_map,
                "unsupported_tokens": [t for t, s in status_map.items() if s == "unsupported"],
                "rules_applied": [f"Direct Verified Phrase Match: '{norm_lower}' -> {tokens}"]
            }

        rules_applied = []
        raw_words = norm_lower.split()

        # 2. Translate according to selected mode
        if mode == "WORD_BY_WORD_DEMO":
            rules_applied.append("Word-By-Word Demo: literal token sequencing without grammatical reordering")
            selected_tokens = [w for w in raw_words]
        else:
            # ASL_GRAMMATICAL
            rules_applied.append("ASL Grammatical Planning: copula deletion, article removal, verb lemmatization")
            selected_tokens = []
            i = 0
            n = len(raw_words)
            while i < n:
                w = raw_words[i]

                # Check multi-word phrase window
                matched_phrase = False
                for plen in (3, 2):
                    if i + plen <= n:
                        candidate = " ".join(raw_words[i:i+plen])
                        if candidate in phrases:
                            p_anims = [a.replace(".glb", "") for a in phrases[candidate]]
                            selected_tokens.extend(p_anims)
                            rules_applied.append(f"Sub-phrase matched: '{candidate}'")
                            i += plen
                            matched_phrase = True
                            break
                if matched_phrase:
                    continue

                # Negation
                if w in ("not", "cannot", "no"):
                    selected_tokens.append("not")
                    rules_applied.append("Negation marker retained")
                    i += 1
                    continue

                # Stop word removal
                if w in ASL_STOP_WORDS:
                    rules_applied.append(f"Omitted English stop word: '{w}'")
                    i += 1
                    continue

                # Pronoun & Lemma mapping
                if w in PRONOUN_MAP:
                    mapped = PRONOUN_MAP[w].lower()
                    selected_tokens.append(mapped)
                    rules_applied.append(f"Pronoun mapped: '{w}' -> '{mapped}'")
                elif w in LEMMA_MAP:
                    mapped = LEMMA_MAP[w].lower()
                    selected_tokens.append(mapped)
                    rules_applied.append(f"Verb lemmatized: '{w}' -> '{mapped}'")
                else:
                    selected_tokens.append(w)
                i += 1

        # 3. Resolve Animations and Verify Vocabulary
        animations = []
        status_map = {}
        unsupported = []

        for tok in selected_tokens:
            tok_low = tok.lower()
            status = cls._check_sign_status(tok_low)
            status_map[tok_low] = status

            if status in ("verified_wlasl", "verified_procedural"):
                if tok_low in words_cat:
                    animations.append(words_cat[tok_low])
                elif tok_low in anim_map:
                    animations.append(anim_map[tok_low])
                else:
                    animations.append(f"{tok_low}.glb")
            elif status == "fingerspell":
                # Single letter or fingerspelling
                if tok_low in alphabet:
                    animations.append(alphabet[tok_low])
                else:
                    animations.append(f"{tok_low}.glb")
            else:
                # Unsupported vocabulary: attempt individual character fingerspell or flag unsupported
                unsupported.append(tok_low)
                # Check if can fingerspell
                spelled = False
                for ch in tok_low:
                    if ch in alphabet:
                        animations.append(alphabet[ch])
                        status_map[ch] = "fingerspell"
                        spelled = True
                if not spelled:
                    animations.append(f"{tok_low}.glb")

        urls = [f"/assets/animations/{a}" for a in animations]

        return {
            "mode": mode,
            "input": normalized_text,
            "animations": animations,
            "urls": urls,
            "tokens": selected_tokens,
            "gloss_sequence": " ".join(selected_tokens).upper(),
            "sign_status": status_map,
            "unsupported_tokens": unsupported,
            "rules_applied": rules_applied
        }

    @classmethod
    def _check_sign_status(cls, token: str) -> str:
        """
        Audits vocabulary against verified local datasets and canonical motions.
        """
        tok = token.lower().strip()
        cand = LANDMARKS_DIR / f"{tok}.json"
        has_specific = len([
            m for m in LANDMARKS_DIR.glob(f"{tok}_*.json")
            if not m.name.endswith("_interpolated.json")
        ]) > 0

        if cand.exists() or has_specific:
            return "verified_wlasl"
        elif tok in VERIFIED_PROCEDURAL_SET:
            return "verified_procedural"
        elif len(tok) == 1 and tok.isalnum():
            return "fingerspell"
        else:
            return "unsupported"
