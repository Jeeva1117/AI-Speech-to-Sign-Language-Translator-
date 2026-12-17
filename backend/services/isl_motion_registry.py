"""
Stage 4E — Canonical ISL Gloss Registry, Motion Representation & Sentence Orchestrator
====================================================================================
Connects Stage 4C structured English-to-ISL translation output with Stage 4D
Tahin 3D avatar kinematics (`TahinAnalyticTwoBoneIK` + `TahinHandPoseController`).

Strict Provenance Rules:
  - Dataset-derived INCLUDE signs (`262` classes) are marked `motion_status="dataset_derived"`,
    `linguistic_validation="not_reviewed"`, `expert_validated=False`.
  - Two-handed fingerspelling (`36` A-Z/0-9 specs) is marked `motion_status="reference_based_experimental_fk"`.
  - Missing or ambiguous terms are NEVER silently invented or substituted with unrelated signs.
"""

import math
from typing import Any, Dict, List, Optional

from backend.services.isl_fingerspelling import (
    _ISL_TWO_HANDED_SPECS,
    get_isl_fingerspelling_sequence,
)
from backend.services.isl_motion_service import (
    get_isl_motion_sequence,
    get_isl_word_index,
)

PRIORITY_VOCABULARY: Dict[str, List[str]] = {
    "greetings": ["HELLO", "GOOD", "GOOD MORNING", "GOOD NIGHT", "THANK YOU", "WELCOME"],
    "pronouns_people": ["I", "YOU", "WE", "THEY", "MY", "YOUR", "PERSON", "FRIEND"],
    "everyday_communication": ["WANT", "NEED", "LIKE", "LOVE", "KNOW", "UNDERSTAND", "HELP", "PLEASE", "SORRY"],
    "common_actions": ["GO", "COME", "EAT", "DRINK", "LIVE", "WORK", "STUDY", "LEARN", "SPEAK", "VISIT"],
    "questions_grammar": ["WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW", "NOT", "YES", "NO"],
    "technology_education": [
        "COMPUTER", "MOBILE", "INTERNET", "ARTIFICIAL INTELLIGENCE",
        "MACHINE LEARNING", "DATA", "SCIENCE", "TECHNOLOGY", "PROJECT",
    ],
}

# Exact normalized mapping from spaced priority phrases onto INCLUDE joined labels
_COMPOUND_TO_INCLUDE = {
    "GOOD MORNING": "goodmorning",
    "GOOD NIGHT": "goodnight",
    "THANK YOU": "thankyou",
    "MOBILE": "cellphone",
}


class CanonicalISLMotionRegistry:
    """Auditable canonical registry over INCLUDE (262) and ISL fingerspelling (36)."""

    def __init__(self) -> None:
        self.entries: Dict[str, Dict[str, Any]] = {}
        self._build()

    def _build(self) -> None:
        idx = get_isl_word_index()
        for word, paths in sorted(idx.items()):
            cat = paths[0].parent.parent.name if paths else "unknown"
            gid = word.upper()
            self.entries[gid] = {
                "gloss_id": gid,
                "canonical_gloss": gid,
                "display_label": word.title(),
                "source_dataset": "INCLUDE",
                "source_language": "ISL_SOURCE_BACKED",
                "provenance_label": "ISL_SOURCE_BACKED",
                "source_class": word,
                "category": cat,
                "motion_status": "dataset_derived",
                "motion_granularity": "sign_specific_dataset_derived",
                "has_sign_specific_motion": True,
                "has_generic_fk_only": False,
                "has_complete_hand_config": True,
                "has_complete_trajectory": True,
                "motion_available": True,
                "take_count": len(paths),
                "linguistic_validation": "not_reviewed",
                "animation_validation": "not_reviewed",
                "expert_validated": False,
            }

        for ch in sorted(_ISL_TWO_HANDED_SPECS.keys()):
            gid = f"FS:{ch.upper()}"
            self.entries[gid] = {
                "gloss_id": gid,
                "canonical_gloss": gid,
                "display_label": f"Fingerspell {ch.upper()} (BANZSL Ref)",
                "source_dataset": "BANZSL_REFERENCE",
                "source_language": "BANZSL_REFERENCE",
                "provenance_label": "BANZSL_REFERENCE",
                "source_class": ch,
                "category": "fingerspelling",
                "motion_status": "banzsl_reference_fk_unverified",
                "motion_granularity": "generic_reference_fk",
                "has_sign_specific_motion": False,
                "has_generic_fk_only": True,
                "has_complete_hand_config": False,
                "has_complete_trajectory": False,
                "motion_available": True,
                "take_count": 1,
                "linguistic_validation": "not_reviewed",
                "animation_validation": "not_reviewed",
                "expert_validated": False,
            }

    def validate_registry(self) -> Dict[str, Any]:
        seen_ids = set()
        duplicates = []
        missing_source = []
        invalid_validation = []
        invalid_provenance = []
        allowed_prov = {"ISL_SOURCE_BACKED", "BANZSL_REFERENCE", "UNVERIFIED"}
        for gid, rec in self.entries.items():
            if gid in seen_ids:
                duplicates.append(gid)
            seen_ids.add(gid)
            if not rec.get("source_dataset") or not rec.get("source_class") or not rec.get("source_language"):
                missing_source.append(gid)
            if rec.get("provenance_label") not in allowed_prov:
                invalid_provenance.append(gid)
            if rec.get("provenance_label") == "BANZSL_REFERENCE" and (
                rec.get("expert_validated") is True or rec.get("has_sign_specific_motion") is True
            ):
                invalid_provenance.append(gid)
            if rec.get("expert_validated") is not False and rec.get("linguistic_validation") == "not_reviewed":
                invalid_validation.append(gid)
        return {
            "total_entries": len(self.entries),
            "include_entries": sum(1 for r in self.entries.values() if r["source_dataset"] == "INCLUDE"),
            "banzsl_reference_entries": sum(1 for r in self.entries.values() if r["provenance_label"] == "BANZSL_REFERENCE"),
            "fingerspell_entries": sum(1 for r in self.entries.values() if r["category"] == "fingerspelling"),
            "duplicate_count": len(duplicates),
            "missing_source_count": len(missing_source),
            "invalid_provenance_count": len(invalid_provenance),
            "invalid_validation_count": len(invalid_validation),
            "valid": (
                len(duplicates) == 0
                and len(missing_source) == 0
                and len(invalid_provenance) == 0
                and len(invalid_validation) == 0
            ),
        }

    def compute_corrected_coverage_metrics(self, browser_validated_count: int = 0) -> Dict[str, Any]:
        """Compute strictly separated coverage counts without merging BANZSL into ISL."""
        vals = list(self.entries.values())
        return {
            "total_registry_entries": len(vals),
            "include_derived_isl_entries": sum(1 for r in vals if r["provenance_label"] == "ISL_SOURCE_BACKED"),
            "banzsl_reference_entries": sum(1 for r in vals if r["provenance_label"] == "BANZSL_REFERENCE"),
            "verified_isl_fingerspelling_entries": 0,
            "entries_with_sign_specific_motion": sum(1 for r in vals if r["has_sign_specific_motion"]),
            "entries_with_generic_fk_only": sum(1 for r in vals if r["has_generic_fk_only"]),
            "entries_with_complete_hand_config": sum(1 for r in vals if r["has_complete_hand_config"]),
            "entries_with_complete_trajectory": sum(1 for r in vals if r["has_complete_trajectory"]),
            "browser_validated_animations": browser_validated_count,
            "expert_validated_signs": sum(1 for r in vals if r["expert_validated"]),
        }

    def resolve_gloss(self, gloss: str, fingerspell_oov: bool = True) -> Dict[str, Any]:
        raw = (gloss or "").strip()
        up = raw.upper()
        if up.startswith("FS:") and up in self.entries:
            return {"resolution": "fingerspelling_entry", "entry": self.entries[up], "tokens": [up.lower()]}
        if up in self.entries:
            return {"resolution": "direct_dataset_derived", "entry": self.entries[up], "tokens": [up.lower()]}
        mapped = _COMPOUND_TO_INCLUDE.get(up)
        if mapped and mapped.upper() in self.entries:
            return {
                "resolution": "approved_alias",
                "entry": self.entries[mapped.upper()],
                "tokens": [mapped],
            }
        low = raw.lower()
        if fingerspell_oov and low.isascii() and low.isalnum():
            fs_toks = [f"fs:{c}" for c in low if f"FS:{c.upper()}" in self.entries]
            return {
                "resolution": "fingerspelling_fallback",
                "entry": None,
                "tokens": fs_toks,
            }
        return {"resolution": "unsupported", "entry": None, "tokens": []}


def build_sign_motion_profile(gloss: str) -> Optional[Dict[str, Any]]:
    """
    Wrap an INCLUDE or fingerspelling motion into the Stage 4E 16-component
    motion representation with explicit provenance per field.
    """
    low = (gloss or "").strip().lower()
    is_fs = low.startswith("fs:")
    motion = get_isl_fingerspelling_sequence(low) if is_fs else get_isl_motion_sequence(low)
    if not motion or not motion.get("frames"):
        return None
    frames = motion["frames"]
    n = len(frames)
    prep_end = max(1, int(n * 0.2))
    hold_start = max(prep_end + 1, int(n * 0.7))
    r0 = frames[0]["retargeting"]
    return {
        "gloss": low,
        "source": "reference_based_experimental_fk" if is_fs else "dataset_derived_include_unreviewed",
        "expert_validated": False,
        "requires_both_hands": bool(motion.get("requires_both_hands")),
        "duration_ms": motion.get("duration_ms"),
        "transition_ms": motion.get("transition_ms"),
        "total_frames": n,
        "phases": {
            "preparation_frames": [0, prep_end - 1],
            "stroke_frames": [prep_end, hold_start - 1],
            "hold_frames": [hold_start, max(hold_start, n - 2)],
            "relaxation_frames": [max(0, n - 1), n - 1],
        },
        "channels_available": {
            "left_hand_config": "left_fingers" in r0,
            "right_hand_config": "right_fingers" in r0,
            "thumb_opposition": "thumb_abduction" in r0.get("right_hand_detail", {}),
            "finger_flexion": "mcp_curls" in r0.get("right_hand_detail", {}),
            "finger_spread": "finger_spread" in r0.get("right_hand_detail", {}),
            "palm_wrist_orientation": "wrist_pitch" in r0.get("right_arm", {}),
            "elbow_shoulder_guidance": "elevation" in r0.get("right_arm", {}),
            "torso_relative_location": "wrist_rel_nose_y" in r0.get("right_arm", {}),
            "trajectory_frames": n > 1,
        },
        "field_provenance": {
            "landmarks_and_trajectory": "reference_based" if is_fs else "dataset_derived_available",
            "palm_and_curl_details": "inferred_from_landmarks",
            "facial_non_manual_markers": "manual_construction_required_blocked_0_morphs",
            "linguistic_and_animation_signoff": "expert_review_required",
        },
    }


def analyze_transition_sequence(gloss_list: List[str]) -> Dict[str, Any]:
    """Measure inter-sign displacement, angular jump, and handedness role changes across consecutive signs."""
    profiles = []
    for g in gloss_list:
        low = g.lower()
        m = get_isl_fingerspelling_sequence(low) if low.startswith("fs:") else get_isl_motion_sequence(low)
        if m and m.get("frames"):
            profiles.append((low, m))

    transitions = []
    for i in range(len(profiles) - 1):
        g_a, m_a = profiles[i]
        g_b, m_b = profiles[i + 1]
        ra_end = m_a["frames"][-1]["retargeting"]["right_arm"]
        rb_beg = m_b["frames"][0]["retargeting"]["right_arm"]
        dx = (rb_beg.get("wrist_rel_sh_x", 0.0) - ra_end.get("wrist_rel_sh_x", 0.0))
        dy = (rb_beg.get("wrist_rel_nose_y", 0.0) - ra_end.get("wrist_rel_nose_y", 0.0))
        wrist_disp = round(math.hypot(dx, dy), 4)
        ang_delta = round(max(
            abs(rb_beg.get("elevation", 0.0) - ra_end.get("elevation", 0.0)),
            abs(rb_beg.get("elbow_flex", 0.0) - ra_end.get("elbow_flex", 0.0)),
            abs(rb_beg.get("wrist_pitch", 0.0) - ra_end.get("wrist_pitch", 0.0)),
        ), 4)
        transitions.append({
            "from": g_a,
            "to": g_b,
            "handedness_change": bool(m_a.get("requires_both_hands")) != bool(m_b.get("requires_both_hands")),
            "wrist_norm_displacement": wrist_disp,
            "max_angular_delta_rad": ang_delta,
            "blend_ms": m_b.get("transition_ms", 200),
        })
    return {
        "sequence": [p[0] for p in profiles],
        "transition_count": len(transitions),
        "max_wrist_displacement": max((t["wrist_norm_displacement"] for t in transitions), default=0.0),
        "max_angular_delta_rad": max((t["max_angular_delta_rad"] for t in transitions), default=0.0),
        "transitions": transitions,
    }


def orchestrate_sentence_motion(plan: Dict[str, Any], registry: Optional[CanonicalISLMotionRegistry] = None) -> Dict[str, Any]:
    """Orchestrate Stage 4C `plan_isl_sequence` output through the canonical Stage 4E registry."""
    reg = registry or CanonicalISLMotionRegistry()
    scheduled: List[Dict[str, Any]] = []
    for tok in plan.get("play_tokens", []):
        res = reg.resolve_gloss(tok, fingerspell_oov=False)
        prof = build_sign_motion_profile(tok) if res["resolution"] != "unsupported" else None
        scheduled.append({
            "token": tok,
            "resolution": res["resolution"],
            "has_motion": prof is not None,
            "requires_both_hands": prof["requires_both_hands"] if prof else False,
            "duration_ms": prof["duration_ms"] if prof else 0,
            "provenance": prof["source"] if prof else "unsupported",
            "expert_validated": False,
        })
    return {
        "original_input": plan.get("original_input", ""),
        "sentence_type": plan.get("sentence_type", "declarative"),
        "scheduled_items": scheduled,
        "transition_analysis": analyze_transition_sequence([s["token"] for s in scheduled if s["has_motion"]]),
        "expert_validated": False,
    }
