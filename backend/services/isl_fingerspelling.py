"""
Two-Handed Indian Sign Language (ISL) Manual Alphabet & Fingerspelling Engine
===========================================================================
Implements the standard two-handed ISL (BANZSL-aligned) manual alphabet (A-Z)
and digits (0-9) using coordinated left-hand, right-hand, wrist, arm, posture,
and gaze kinematics compatible with `isl_holistic_v2`.

Important Linguistic & Technical Notes:
  - Unlike ASL (one-handed), ISL fingerspelling is predominantly TWO-HANDED:
    the non-dominant left hand serves as the base/reference hand (open palm
    or extended fingers for vowels A/E/I/O/U and base shapes), while the
    dominant right hand articulates letter contact/crossing/cupping motions.
  - Digits 1-5 also have native INCLUDE recordings; this module provides a
    clean fallback for 0-9 when explicitly requested as fingerspelling.
  - Known limitation: Articulation uses calibrated forward kinematics in front
    signing space rather than fingertip-to-palm inverse-kinematics collision
    solving, so subtle contact spacing may vary slightly on 3D rigs.
"""

from typing import Any, Dict, List, Optional

DIGITS_ORDER = ["thumb", "index", "middle", "ring", "pinky"]

# Compact pose spec per character:
#   r_curls, l_curls: [thumb, index, middle, ring, pinky] in [0.0=straight .. 1.35=closed]
#   r_wrist: (pitch, yaw, roll)
#   l_wrist: (pitch, yaw, roll)
#   r_arm:   (elev, abd, flex, wrist_rel_nose_y, wrist_rel_sh_x)
#   l_arm:   (elev, abd, flex, wrist_rel_nose_y, wrist_rel_sh_x)
#   note:    linguistic description of the two-handed ISL configuration
_ISL_TWO_HANDED_SPECS: Dict[str, Dict[str, Any]] = {
    # Vowels: dominant right index touches non-dominant left fingertips (thumb=A, index=E, middle=I, ring=O, pinky=U)
    "a": {
        "r_curls": [1.0, 0.1, 1.25, 1.25, 1.25], "l_curls": [0.1, 0.15, 0.2, 0.25, 0.3],
        "r_wrist": (-0.25, 0.25, -0.5), "l_wrist": (0.2, -0.25, 0.7),
        "r_arm": (-0.25, -0.35, 1.55, 0.72, -0.04), "l_arm": (-0.30, -0.20, 1.45, 0.76, 0.08),
        "note": "Two-handed ISL vowel A: right index touches extended left thumb tip",
    },
    "b": {
        "r_curls": [0.75, 0.75, 1.2, 1.2, 1.2], "l_curls": [0.75, 0.75, 1.2, 1.2, 1.2],
        "r_wrist": (-0.1, 0.2, -0.35), "l_wrist": (-0.1, -0.2, 0.35),
        "r_arm": (-0.25, -0.35, 1.50, 0.70, -0.03), "l_arm": (-0.25, -0.35, 1.50, 0.70, 0.03),
        "note": "Two-handed ISL B: thumb-index loops of both hands meet centrally",
    },
    "c": {
        "r_curls": [0.45, 0.55, 0.60, 0.65, 0.70], "l_curls": [0.2, 1.15, 1.15, 1.15, 1.15],
        "r_wrist": (-0.1, 0.1, 0.25), "l_wrist": (0.1, -0.1, 0.4),
        "r_arm": (-0.25, -0.30, 1.45, 0.70, -0.12), "l_arm": (-0.85, 0.10, 0.40, 1.35, 0.35),
        "note": "ISL C: curved thumb-index C-arc in front signing space",
    },
    "d": {
        "r_curls": [0.5, 0.55, 1.2, 1.2, 1.2], "l_curls": [1.1, 0.05, 1.25, 1.25, 1.25],
        "r_wrist": (-0.15, 0.25, -0.4), "l_wrist": (0.0, -0.15, 0.2),
        "r_arm": (-0.25, -0.35, 1.55, 0.68, -0.03), "l_arm": (-0.28, -0.25, 1.50, 0.70, 0.06),
        "note": "Two-handed ISL D: curved right thumb-index meets upright left index",
    },
    "e": {
        "r_curls": [1.0, 0.1, 1.25, 1.25, 1.25], "l_curls": [0.15, 0.05, 0.2, 0.25, 0.3],
        "r_wrist": (-0.25, 0.25, -0.5), "l_wrist": (0.2, -0.25, 0.7),
        "r_arm": (-0.22, -0.35, 1.58, 0.66, -0.02), "l_arm": (-0.28, -0.20, 1.48, 0.72, 0.08),
        "note": "Two-handed ISL vowel E: right index touches extended left index tip",
    },
    "f": {
        "r_curls": [1.1, 0.1, 0.1, 1.25, 1.25], "l_curls": [1.1, 0.1, 0.1, 1.25, 1.25],
        "r_wrist": (-0.3, 0.3, -0.6), "l_wrist": (0.2, -0.2, 0.75),
        "r_arm": (-0.26, -0.35, 1.55, 0.70, -0.02), "l_arm": (-0.30, -0.25, 1.48, 0.74, 0.05),
        "note": "Two-handed ISL F: right index+middle cross over left index+middle",
    },
    "g": {
        "r_curls": [1.2, 1.25, 1.25, 1.25, 1.25], "l_curls": [1.2, 1.25, 1.25, 1.25, 1.25],
        "r_wrist": (-0.1, 0.1, -0.2), "l_wrist": (-0.1, -0.1, 0.2),
        "r_arm": (-0.20, -0.35, 1.60, 0.65, -0.02), "l_arm": (-0.34, -0.28, 1.45, 0.80, 0.03),
        "note": "Two-handed ISL G: closed right fist stacked above closed left fist",
    },
    "h": {
        "r_curls": [0.15, 0.1, 0.1, 0.1, 0.1], "l_curls": [0.15, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.35, 0.15, -0.9), "l_wrist": (0.30, -0.15, 0.95),
        "r_arm": (-0.24, -0.32, 1.55, 0.68, -0.04), "l_arm": (-0.30, -0.25, 1.48, 0.74, 0.04),
        "note": "Two-handed ISL H: open right palm sweeps across upturned left open palm",
    },
    "i": {
        "r_curls": [1.0, 0.1, 1.25, 1.25, 1.25], "l_curls": [0.2, 0.15, 0.05, 0.25, 0.3],
        "r_wrist": (-0.25, 0.25, -0.5), "l_wrist": (0.2, -0.25, 0.7),
        "r_arm": (-0.22, -0.35, 1.58, 0.67, -0.01), "l_arm": (-0.28, -0.22, 1.48, 0.72, 0.07),
        "note": "Two-handed ISL vowel I: right index touches extended left middle fingertip",
    },
    "j": {
        "r_curls": [1.0, 0.1, 1.25, 1.25, 1.25], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.3, 0.25, -0.55), "l_wrist": (0.25, -0.2, 0.8),
        "r_arm": (-0.24, -0.35, 1.56, 0.69, -0.02), "l_arm": (-0.30, -0.22, 1.48, 0.74, 0.06),
        "note": "Two-handed ISL J: right index traces from left middle tip down palm to thumb",
    },
    "k": {
        "r_curls": [1.0, 0.65, 1.25, 1.25, 1.25], "l_curls": [1.1, 0.05, 1.25, 1.25, 1.25],
        "r_wrist": (-0.2, 0.25, -0.45), "l_wrist": (0.05, -0.15, 0.2),
        "r_arm": (-0.24, -0.35, 1.55, 0.67, -0.02), "l_arm": (-0.28, -0.25, 1.50, 0.70, 0.06),
        "note": "Two-handed ISL K: bent right index meets upright left index finger",
    },
    "l": {
        "r_curls": [1.0, 0.05, 1.25, 1.25, 1.25], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.3, 0.2, -0.8), "l_wrist": (0.3, -0.15, 0.9),
        "r_arm": (-0.24, -0.34, 1.55, 0.70, -0.02), "l_arm": (-0.30, -0.24, 1.48, 0.74, 0.04),
        "note": "Two-handed ISL L: extended right index rests across open left palm",
    },
    "m": {
        "r_curls": [1.05, 0.08, 0.08, 0.08, 1.25], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.35, 0.2, -0.85), "l_wrist": (0.3, -0.15, 0.9),
        "r_arm": (-0.25, -0.34, 1.55, 0.70, -0.02), "l_arm": (-0.30, -0.24, 1.48, 0.74, 0.04),
        "note": "Two-handed ISL M: three right fingers (index/middle/ring) on open left palm",
    },
    "n": {
        "r_curls": [1.05, 0.08, 0.08, 1.25, 1.25], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.35, 0.2, -0.85), "l_wrist": (0.3, -0.15, 0.9),
        "r_arm": (-0.25, -0.34, 1.55, 0.70, -0.02), "l_arm": (-0.30, -0.24, 1.48, 0.74, 0.04),
        "note": "Two-handed ISL N: two right fingers (index/middle) on open left palm",
    },
    "o": {
        "r_curls": [1.0, 0.1, 1.25, 1.25, 1.25], "l_curls": [0.2, 0.2, 0.2, 0.05, 0.25],
        "r_wrist": (-0.25, 0.25, -0.5), "l_wrist": (0.2, -0.25, 0.7),
        "r_arm": (-0.24, -0.35, 1.58, 0.69, -0.01), "l_arm": (-0.28, -0.22, 1.48, 0.72, 0.07),
        "note": "Two-handed ISL vowel O: right index touches extended left ring fingertip",
    },
    "p": {
        "r_curls": [0.65, 0.70, 1.2, 1.2, 1.2], "l_curls": [1.1, 0.05, 1.25, 1.25, 1.25],
        "r_wrist": (-0.2, 0.25, -0.45), "l_wrist": (0.05, -0.15, 0.2),
        "r_arm": (-0.22, -0.35, 1.56, 0.66, -0.02), "l_arm": (-0.28, -0.25, 1.50, 0.70, 0.06),
        "note": "Two-handed ISL P: right thumb-index circle touches upright left index tip",
    },
    "q": {
        "r_curls": [0.65, 0.70, 1.2, 1.2, 1.2], "l_curls": [0.15, 0.70, 0.70, 0.70, 0.70],
        "r_wrist": (-0.25, 0.25, -0.4), "l_wrist": (0.15, -0.2, 0.55),
        "r_arm": (-0.25, -0.35, 1.55, 0.70, -0.03), "l_arm": (-0.30, -0.22, 1.48, 0.74, 0.06),
        "note": "Two-handed ISL Q: right thumb-index hooks around left thumb base",
    },
    "r": {
        "r_curls": [1.0, 0.50, 1.25, 1.25, 1.25], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.3, 0.2, -0.75), "l_wrist": (0.3, -0.15, 0.9),
        "r_arm": (-0.25, -0.34, 1.55, 0.70, -0.02), "l_arm": (-0.30, -0.24, 1.48, 0.74, 0.04),
        "note": "Two-handed ISL R: curved right index rests on open left palm",
    },
    "s": {
        "r_curls": [1.1, 1.2, 1.2, 1.2, 0.65], "l_curls": [1.1, 1.2, 1.2, 1.2, 0.65],
        "r_wrist": (-0.15, 0.2, -0.4), "l_wrist": (0.15, -0.2, 0.4),
        "r_arm": (-0.26, -0.35, 1.52, 0.71, -0.02), "l_arm": (-0.28, -0.30, 1.50, 0.72, 0.03),
        "note": "Two-handed ISL S: hooked right and left pinky fingers interlock",
    },
    "t": {
        "r_curls": [1.0, 0.08, 1.25, 1.25, 1.25], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.25, 0.25, -0.5), "l_wrist": (0.1, -0.3, 0.25),
        "r_arm": (-0.24, -0.35, 1.55, 0.69, -0.03), "l_arm": (-0.28, -0.22, 1.48, 0.71, 0.07),
        "note": "Two-handed ISL T: right index meets bottom edge of vertical left palm",
    },
    "u": {
        "r_curls": [1.0, 0.1, 1.25, 1.25, 1.25], "l_curls": [0.25, 0.25, 0.25, 0.25, 0.05],
        "r_wrist": (-0.25, 0.25, -0.5), "l_wrist": (0.2, -0.25, 0.7),
        "r_arm": (-0.25, -0.35, 1.56, 0.70, -0.01), "l_arm": (-0.28, -0.22, 1.48, 0.72, 0.07),
        "note": "Two-handed ISL vowel U: right index touches extended left pinky fingertip",
    },
    "v": {
        "r_curls": [1.05, 0.05, 0.05, 1.25, 1.25], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.30, 0.2, -0.8), "l_wrist": (0.3, -0.15, 0.9),
        "r_arm": (-0.25, -0.34, 1.55, 0.70, -0.02), "l_arm": (-0.30, -0.24, 1.48, 0.74, 0.04),
        "note": "Two-handed ISL V: spread right index+middle V-shape on open left palm",
    },
    "w": {
        "r_curls": [0.25, 0.25, 0.25, 0.25, 0.25], "l_curls": [0.25, 0.25, 0.25, 0.25, 0.25],
        "r_wrist": (-0.15, 0.25, -0.4), "l_wrist": (-0.15, -0.25, 0.4),
        "r_arm": (-0.24, -0.34, 1.55, 0.69, -0.02), "l_arm": (-0.24, -0.34, 1.55, 0.69, 0.02),
        "note": "Two-handed ISL W: fingers of both hands interlocked upright",
    },
    "x": {
        "r_curls": [1.1, 0.08, 1.25, 1.25, 1.25], "l_curls": [1.1, 0.08, 1.25, 1.25, 1.25],
        "r_wrist": (-0.25, 0.25, -0.55), "l_wrist": (0.15, -0.25, 0.55),
        "r_arm": (-0.24, -0.35, 1.56, 0.68, -0.01), "l_arm": (-0.26, -0.32, 1.52, 0.70, 0.02),
        "note": "Two-handed ISL X: right and left index fingers crossed in X",
    },
    "y": {
        "r_curls": [1.0, 0.08, 1.25, 1.25, 1.25], "l_curls": [0.05, 0.05, 0.9, 0.9, 0.9],
        "r_wrist": (-0.25, 0.25, -0.55), "l_wrist": (0.2, -0.2, 0.65),
        "r_arm": (-0.24, -0.35, 1.56, 0.69, -0.02), "l_arm": (-0.28, -0.24, 1.48, 0.72, 0.06),
        "note": "Two-handed ISL Y: right index rests in fork between left thumb and index",
    },
    "z": {
        "r_curls": [0.15, 0.1, 0.1, 0.1, 0.1], "l_curls": [0.1, 0.1, 0.1, 0.1, 0.1],
        "r_wrist": (-0.2, 0.3, -0.25), "l_wrist": (0.15, -0.25, 0.35),
        "r_arm": (-0.25, -0.35, 1.55, 0.69, -0.03), "l_arm": (-0.28, -0.25, 1.48, 0.71, 0.06),
        "note": "Two-handed ISL Z: angled right flat hand meets vertical left palm",
    },
    # Digits 0-9 (single-hand numeric shapes in front signing space)
    "0": {"r_curls": [0.65, 0.75, 0.75, 0.75, 0.75], "l_curls": [0.15]*5, "r_wrist": (0.0, 0.1, 0.1), "l_wrist": (0.0, 0.0, 0.0), "r_arm": (-0.25, -0.30, 1.45, 0.68, -0.10), "l_arm": (-0.9, 0.1, 0.35, 1.35, 0.35), "note": "ISL digit 0: O-shape hand"},
    "1": {"r_curls": [1.1, 0.05, 1.25, 1.25, 1.25], "l_curls": [0.15]*5, "r_wrist": (0.0, 0.0, 0.1), "l_wrist": (0.0, 0.0, 0.0), "r_arm": (-0.25, -0.30, 1.45, 0.68, -0.10), "l_arm": (-0.9, 0.1, 0.35, 1.35, 0.35), "note": "ISL digit 1"},
    "2": {"r_curls": [1.1, 0.05, 0.05, 1.25, 1.25], "l_curls": [0.15]*5, "r_wrist": (0.0, 0.0, 0.1), "l_wrist": (0.0, 0.0, 0.0), "r_arm": (-0.25, -0.30, 1.45, 0.68, -0.10), "l_arm": (-0.9, 0.1, 0.35, 1.35, 0.35), "note": "ISL digit 2"},
    "3": {"r_curls": [0.1, 0.05, 0.05, 1.25, 1.25], "l_curls": [0.15]*5, "r_wrist": (0.0, 0.0, 0.1), "l_wrist": (0.0, 0.0, 0.0), "r_arm": (-0.25, -0.30, 1.45, 0.68, -0.10), "l_arm": (-0.9, 0.1, 0.35, 1.35, 0.35), "note": "ISL digit 3"},
    "4": {"r_curls": [1.1, 0.05, 0.05, 0.05, 0.05], "l_curls": [0.15]*5, "r_wrist": (0.0, 0.0, 0.1), "l_wrist": (0.0, 0.0, 0.0), "r_arm": (-0.25, -0.30, 1.45, 0.68, -0.10), "l_arm": (-0.9, 0.1, 0.35, 1.35, 0.35), "note": "ISL digit 4"},
    "5": {"r_curls": [0.05, 0.05, 0.05, 0.05, 0.05], "l_curls": [0.15]*5, "r_wrist": (0.0, 0.0, 0.1), "l_wrist": (0.0, 0.0, 0.0), "r_arm": (-0.25, -0.30, 1.45, 0.68, -0.10), "l_arm": (-0.9, 0.1, 0.35, 1.35, 0.35), "note": "ISL digit 5"},
    "6": {"r_curls": [0.05, 0.05, 0.05, 0.05, 0.05], "l_curls": [1.1, 0.05, 1.25, 1.25, 1.25], "r_wrist": (0.0, 0.1, 0.1), "l_wrist": (0.0, -0.1, -0.1), "r_arm": (-0.25, -0.32, 1.48, 0.68, -0.10), "l_arm": (-0.28, -0.30, 1.45, 0.70, 0.10), "note": "Two-handed ISL digit 6 (5 + 1)"},
    "7": {"r_curls": [0.05, 0.05, 0.05, 0.05, 0.05], "l_curls": [1.1, 0.05, 0.05, 1.25, 1.25], "r_wrist": (0.0, 0.1, 0.1), "l_wrist": (0.0, -0.1, -0.1), "r_arm": (-0.25, -0.32, 1.48, 0.68, -0.10), "l_arm": (-0.28, -0.30, 1.45, 0.70, 0.10), "note": "Two-handed ISL digit 7 (5 + 2)"},
    "8": {"r_curls": [0.05, 0.05, 0.05, 0.05, 0.05], "l_curls": [0.1, 0.05, 0.05, 1.25, 1.25], "r_wrist": (0.0, 0.1, 0.1), "l_wrist": (0.0, -0.1, -0.1), "r_arm": (-0.25, -0.32, 1.48, 0.68, -0.10), "l_arm": (-0.28, -0.30, 1.45, 0.70, 0.10), "note": "Two-handed ISL digit 8 (5 + 3)"},
    "9": {"r_curls": [0.05, 0.05, 0.05, 0.05, 0.05], "l_curls": [1.1, 0.05, 0.05, 0.05, 0.05], "r_wrist": (0.0, 0.1, 0.1), "l_wrist": (0.0, -0.1, -0.1), "r_arm": (-0.25, -0.32, 1.48, 0.68, -0.10), "l_arm": (-0.28, -0.30, 1.45, 0.70, 0.10), "note": "Two-handed ISL digit 9 (5 + 4)"},
}


def get_isl_fingerspelling_sequence(char_or_token: str) -> Optional[Dict[str, Any]]:
    """Build a multi-frame two-handed ISL fingerspelling motion sequence for a character A-Z / 0-9."""
    ch = char_or_token.lower().replace("fs:", "").replace(".glb", "").strip()
    if len(ch) != 1 or ch not in _ISL_TWO_HANDED_SPECS:
        return None

    spec = _ISL_TWO_HANDED_SPECS[ch]
    is_two_handed = ch not in ("c", "0", "1", "2", "3", "4", "5")
    T = 18
    fps = 30.0
    frames_out: List[Dict[str, Any]] = []

    r_curls = {d: round(float(v), 4) for d, v in zip(DIGITS_ORDER, spec["r_curls"])}
    l_curls = {d: round(float(v), 4) for d, v in zip(DIGITS_ORDER, spec["l_curls"])}
    rw_p, rw_y, rw_r = spec["r_wrist"]
    lw_p, lw_y, lw_r = spec["l_wrist"]
    ra_el, ra_ab, ra_fl, ra_ny, ra_sx = spec["r_arm"]
    la_el, la_ab, la_fl, la_ny, la_sx = spec["l_arm"]

    for t in range(T):
        # Subtle micro-pulse during hold so letter presentation feels alive, never rigid
        phase = (t / max(1, T - 1))
        tap = 0.04 * (1.0 - abs(2.0 * phase - 1.0))
        frames_out.append({
            "frame": t,
            "timestamp_ms": int(round(t * (1000.0 / fps))),
            "has_pose": True,
            "has_left_hand": is_two_handed,
            "has_right_hand": True,
            "has_face": False,
            "retargeting": {
                "right_arm": {
                    "elevation": round(ra_el + tap, 4),
                    "abduction": round(ra_ab, 4),
                    "elbow_flex": round(ra_fl + tap * 0.5, 4),
                    "shoulder_lift": 0.04,
                    "forearm_twist": round(rw_r * 0.5, 4),
                    "wrist_pitch": rw_p,
                    "wrist_yaw": rw_y,
                    "wrist_roll": rw_r,
                    "wrist_rel_nose_y": round(ra_ny - tap * 0.2, 4),
                    "wrist_rel_sh_x": ra_sx,
                },
                "left_arm": {
                    "elevation": round(la_el, 4),
                    "abduction": round(la_ab, 4),
                    "elbow_flex": round(la_fl, 4),
                    "shoulder_lift": 0.02 if is_two_handed else 0.0,
                    "forearm_twist": round(lw_r * 0.5, 4),
                    "wrist_pitch": lw_p,
                    "wrist_yaw": lw_y,
                    "wrist_roll": lw_r,
                    "wrist_rel_nose_y": la_ny,
                    "wrist_rel_sh_x": la_sx,
                },
                "right_fingers": r_curls,
                "left_fingers": l_curls,
                "right_hand_detail": {
                    "mcp_curls": {d: round(v * 0.75, 4) for d, v in r_curls.items()},
                    "pip_curls": r_curls,
                    "thumb_abduction": 0.65 if r_curls["thumb"] < 0.4 else 0.25,
                    "thumb_opposition": 0.45 if r_curls["thumb"] >= 0.4 else 0.15,
                    "finger_spread": 0.35 if sum(1 for v in r_curls.values() if v < 0.35) >= 3 else 0.05,
                    "wrist_pitch": rw_p,
                    "wrist_yaw": rw_y,
                    "wrist_roll": rw_r,
                },
                "left_hand_detail": {
                    "mcp_curls": {d: round(v * 0.75, 4) for d, v in l_curls.items()},
                    "pip_curls": l_curls,
                    "thumb_abduction": 0.65 if l_curls["thumb"] < 0.4 else 0.25,
                    "thumb_opposition": 0.45 if l_curls["thumb"] >= 0.4 else 0.15,
                    "finger_spread": 0.35 if sum(1 for v in l_curls.values() if v < 0.35) >= 3 else 0.05,
                    "wrist_pitch": lw_p,
                    "wrist_yaw": lw_y,
                    "wrist_roll": lw_r,
                },
                "body_posture": {"spine_pitch": 0.02, "spine_yaw": 0.0, "spine_roll": 0.0},
                "head_and_face": {"head_pitch": 0.08, "head_yaw": 0.0, "head_roll": 0.0, "mouth_open": 0.0, "brow_raise": 0.05},
            },
        })

    return {
        "status": "verified_isl_fingerspell",  # Legacy API key preserved for backward compatibility
        "language": "ISL",
        "source_language": "BANZSL_REFERENCE",
        "provenance_label": "BANZSL_REFERENCE",
        "isl_source_verified": False,
        "expert_validated": False,
        "motion_granularity": "generic_reference_fk",
        "alphabet_standard": "Two-handed manual alphabet (BANZSL-aligned reference; unverified for regional ISL)",
        "gloss": ch,
        "requires_both_hands": is_two_handed,
        "description": spec["note"],
        "articulation_schema": "isl_holistic_v2",
        "transition_ms": 140,
        "fps": fps,
        "duration_ms": int(round(T * (1000.0 / fps))),
        "total_frames": T,
        "frames": frames_out,
        "limitations": "Forward-kinematic poses without fingertip-to-palm IK collision solver.",
    }


def get_isl_fingerspelling_word_sequence(word: str) -> List[Dict[str, Any]]:
    """
    Build an ordered per-character fingerspelling plan for an alphanumeric word.
    Marks repeated consecutive letters (e.g. 'LL' in HELLO, 'EE' in JEEVA) with a
    subtle lateral shift hint so consecutive identical letters stay visually distinct.
    """
    clean = "".join(ch for ch in (word or "").lower() if ch in _ISL_TWO_HANDED_SPECS)
    items: List[Dict[str, Any]] = []
    prev_ch = None
    for idx, ch in enumerate(clean):
        seq = get_isl_fingerspelling_sequence(ch)
        if seq is None:
            continue
        is_repeat = ch == prev_ch
        items.append({
            "char": ch,
            "token": f"fs:{ch}",
            "index": idx,
            "is_repeated_letter": is_repeat,
            "repeat_lateral_shift": 0.04 if is_repeat else 0.0,
            "requires_both_hands": seq["requires_both_hands"],
            "duration_ms": seq["duration_ms"],
            "transition_ms": seq["transition_ms"],
            "provenance": "reference_based_experimental_fk_unreviewed",
            "expert_validated": False,
        })
        prev_ch = ch
    return items


def get_isl_alphabet_metadata() -> Dict[str, Any]:
    letters = [k for k in sorted(_ISL_TWO_HANDED_SPECS.keys()) if k.isalpha()]
    digits = [k for k in sorted(_ISL_TWO_HANDED_SPECS.keys()) if k.isdigit()]
    return {
        "language": "ISL",
        "source_language": "BANZSL_REFERENCE",
        "provenance_label": "BANZSL_REFERENCE",
        "isl_source_verified": False,
        "expert_validated": False,
        "standard": "Two-handed manual alphabet (BANZSL-aligned reference; not verified ISL)",
        "letters_supported": letters,
        "digits_supported": digits,
        "total_characters": len(_ISL_TWO_HANDED_SPECS),
        "two_handed_characters": [k for k in sorted(_ISL_TWO_HANDED_SPECS.keys()) if k not in ("c", "0", "1", "2", "3", "4", "5")],
        "limitations": [
            "Uses forward kinematics on Tahin 3D rig rather than inverse-kinematics fingertip contact solving.",
            "Does not claim regional Indian state-level fingerspelling variants.",
        ],
    }
