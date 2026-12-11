import json
import re
from pathlib import Path
from .asl_grammar import english_to_asl_gloss, asl_gloss_string

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = BASE_DIR / "dataset"
DATA_DIR = BASE_DIR / "data"

def _load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def _get_catalog():
    phrases = _load_json(DATASET_DIR / "phrases.json")
    words = _load_json(DATASET_DIR / "words.json")
    alphabet = _load_json(DATASET_DIR / "alphabet.json")
    anim_map = _load_json(DATA_DIR / "animation_mapping.json")

    for k, v in anim_map.items():
        if k not in words:
            words[k] = v
    return phrases, words, alphabet, anim_map

def dataset_stats() -> dict:
    phrases, words, alphabet, anim_map = _get_catalog()
    return {
        "phrases": len(phrases),
        "words": len(words),
        "alphabet": len(alphabet),
        "animations": len(anim_map),
    }

def get_asl_gloss(sentence: str) -> str:
    return asl_gloss_string(sentence)

def _normalize(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^\w\s]", "", t)
    return " ".join(t.split())

def get_animations(sentence: str) -> list[str]:
    phrases, words, alphabet, anim_map = _get_catalog()
    raw_norm = _normalize(sentence)
    
    # 1. Direct phrase match on raw text
    if raw_norm in phrases:
        return list(phrases[raw_norm])

    # Check contractions like "i don't understand" -> "i do not understand"
    no_contractions = sentence.lower().replace("don't", "do not").replace("dont", "do not")
    no_cont_norm = _normalize(no_contractions)
    if no_cont_norm in phrases:
        return list(phrases[no_cont_norm])

    # 2. Convert to ASL gloss tokens
    gloss_tokens = english_to_asl_gloss(sentence)
    asl_str = " ".join(gloss_tokens).lower()
    
    if asl_str in phrases:
        return list(phrases[asl_str])

    # 3. Hybrid token-by-token resolution
    animations = []
    for tok in gloss_tokens:
        tok_lower = tok.lower()
        if tok_lower in words:
            animations.append(words[tok_lower])
        elif tok_lower in anim_map:
            animations.append(anim_map[tok_lower])
        else:
            # Fingerspell word
            spelled = False
            for ch in tok_lower:
                if ch in alphabet:
                    animations.append(alphabet[ch])
                    spelled = True
            if not spelled:
                animations.append(f"{tok_lower}.glb")

    return animations

def get_animations_with_urls(sentence: str) -> tuple[list[str], list[str]]:
    animations = get_animations(sentence)
    urls = [f"/assets/animations/{anim}" for anim in animations]
    return animations, urls
