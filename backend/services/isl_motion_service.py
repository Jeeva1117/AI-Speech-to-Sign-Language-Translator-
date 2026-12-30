"""
SignAI ISL Motion & Recognition Service
=======================================
Handles Indian Sign Language (ISL) separately from ASL (WLASL):
  1. Indexes and retrieves verified INCLUDE MediaPipe Holistic Parquet takes
     under `dataset/isl/include_holistic/keypoints/`.
  2. Converts Parquet landmark frames into 3D Tahin avatar kinematics frames
     (preserving arm elevation, abduction, elbow flexion, wrist-to-nose height,
     and 5-digit finger curls).
  3. Runs real-time inference using the trained ISL neural classifier
     (`models/isl_classifier/checkpoint.pt`) with confidence scoring and
     explicit `UNKNOWN` / `UNCERTAIN` handling when confidence is below threshold.
"""

import base64
import json
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.isl_preprocess import (
    FACE_INDICES,
    POSE_INDICES,
    SEQ_LEN,
    _compute_finger_curls,
    _interpolate_nans,
    _resample_sequence,
    find_dataset_root,
    parse_parquet_to_features,
)
from training.compare_isl_models import build_model

ISL_RAW_DIR = ROOT / "dataset" / "isl" / "include_holistic"
ISL_V1_MODELS_DIR = ROOT / "models" / "isl_classifier"
ISL_V2_DEFAULT_DIR = Path(os.getenv("ISL_V2_MODEL_DIR", r"D:\ISL_Experiments_V2\BiLSTM_hands_pose"))


def _resolve_initial_model_dir() -> Path:
    explicit = os.getenv("ISL_MODEL_DIR", "").strip()
    if explicit:
        p = Path(explicit)
        if (p / "checkpoint.pt").exists():
            return p
    req_ver = os.getenv("ISL_MODEL_VERSION", "auto").strip().lower()
    if req_ver == "v1":
        return ISL_V1_MODELS_DIR
    if (ISL_V2_DEFAULT_DIR / "checkpoint.pt").exists():
        return ISL_V2_DEFAULT_DIR
    return ISL_V1_MODELS_DIR


ISL_MODELS_DIR = _resolve_initial_model_dir()

# Lazy-loaded caches
_isl_word_index: Optional[Dict[str, List[Path]]] = None
_isl_model_bundle: Optional[Dict[str, Any]] = None
_isl_model_cache: Dict[str, Dict[str, Any]] = {}
_model_lock = threading.Lock()
_mp_lock = threading.Lock()
_mp_image_detectors: Optional[Tuple[Any, Any]] = None
_webcam_sessions: Dict[str, "WebcamSequenceSession"] = {}


def get_isl_word_index() -> Dict[str, List[Path]]:
    """Build or return cached map: lowercase ISL gloss -> list of verified Parquet takes."""
    global _isl_word_index
    if _isl_word_index is not None:
        return _isl_word_index

    index: Dict[str, List[Path]] = {}
    try:
        ds_root = find_dataset_root()
        kp_dir = ds_root / "keypoints"
        for pf in sorted(kp_dir.rglob("*.parquet")):
            word = pf.parent.name.strip().lower()
            index.setdefault(word, []).append(pf)
    except FileNotFoundError:
        pass
    _isl_word_index = index
    return index


ENABLE_BRIDGECONN_STAGE2B: bool = os.getenv("ISL_ENABLE_BRIDGECONN_STAGE2B", "1").strip().lower() not in {
    "0", "false", "no", "off"
}
_bridgeconn_stage2b_index: Optional[Dict[str, Path]] = None
_BRIDGECONN_STAGE2B_MAP: Dict[str, str] = {
    "help": "BC_shard_00001-train_10.parquet",
    "name": "BC_shard_00001-train_1112.parquet",
    "named": "BC_shard_00001-train_1112.parquet",
    "where": "BC_shard_00005-train_2811.parquet",
    "not": "BC_shard_00002-train_1482.parquet",
    "what": "BC_shard_00005-train_3084.parquet",
    "who": "BC_shard_00007-train_93.parquet",
    "why": "BC_shard_00006-train_43.parquet",
    "understand": "BC_shard_00007-train_831.parquet",
    "want": "BC_shard_00005-train_2942.parquet",
    "from": "BC_shard_00005-train_2820.parquet",
    "go": "BC_shard_00001-train_1067.parquet",
    "come": "BC_shard_00004-train_2377.parquet",
    "know": "BC_shard_00006-train_608.parquet",
    "read": "BC_shard_00005-train_3132.parquet",
    "study": "BC_shard_00004-train_2615.parquet",
    "yes": "BC_shard_00003-train_2265.parquet",
    "sorry": "BC_shard_00006-train_49.parquet",
    "news": "BC_shard_00006-train_518.parquet",
    "plate": "BC_shard_00003-train_2093.parquet",
    "cup": "BC_shard_00004-train_2486.parquet",
    "floor": "BC_shard_00003-train_2105.parquet",
    "glass": "BC_shard_00003-train_2205.parquet",
    "need": "BC_shard_00001-train_1068.parquet",
    "important": "BC_shard_00007-train_94.parquet",
    "language": "BC_shard_00003-train_1931.parquet",
    "learn": "BC_shard_00004-train_2604.parquet",
    "explain": "BC_shard_00003-train_1907.parquet",
    "question": "BC_shard_00005-train_2856.parquet",
    "problem": "BC_shard_00006-train_641.parquet",
    "see": "BC_shard_00004-train_2448.parquet",
    "use": "BC_shard_00005-train_2812.parquet",
    "start": "BC_shard_00003-train_2188.parquet",
    "finish": "BC_shard_00001-train_1241.parquet",
    "meet": "BC_shard_00003-train_2109.parquet",
    "show": "BC_shard_00004-train_2394.parquet",
    "find": "BC_shard_00007-train_749.parquet",
    "here": "BC_shard_00001-train_1335.parquet",
    "now": "BC_shard_00002-train_1781.parquet",
    "later": "BC_shard_00002-train_178.parquet",
    "soon": "BC_shard_00001-train_1302.parquet",
    "have": "BC_shard_00005-train_3105.parquet",
    "me": "BC_shard_00001-train_1237.parquet",
    "how": "BC_shard_00004-train_2390.parquet",
    "your": "BC_shard_00004-train_2481.parquet",
    "drink": "BC_shard_00001-train_1160.parquet",
    "give": "BC_shard_00006-train_397.parquet",
    "next": "BC_shard_00001-train_1029.parquet",
    "open": "BC_shard_00007-train_898.parquet",
    "play": "BC_shard_00003-train_2037.parquet",
    "sleep": "BC_shard_00007-train_902.parquet",
    "tell": "BC_shard_00003-train_2231.parquet",
    "wait": "BC_shard_00006-train_579.parquet",
    "water": "BC_shard_00002-train_1581.parquet",
    "work": "BC_shard_00005-train_3147.parquet",
    "her": "BC_shard_00003-train_1994.parquet",
    "his": "BC_shard_00002-train_1759.parquet",
    "their": "BC_shard_00004-train_2452.parquet",
    "early": "BC_shard_00005-train_2784.parquet",
    "before": "BC_shard_00003-train_2183.parquet",
    "class": "BC_shard_00006-train_652.parquet",
    "exam": "BC_shard_00004-train_2673.parquet",
    "forget": "BC_shard_00002-train_1708.parquet",
    "leave": "BC_shard_00004-train_2577.parquet",
    "arrive": "BC_shard_00005-train_2817.parquet",
    "take": "BC_shard_00006-train_726.parquet",
    "model": "BC_shard_00007-train_740.parquet",
    # Task 10: 102 verified clean single-sense BridgeConn_ISL concepts (CC BY-SA 4.0)
    "humans": "BC_shard_00001-train_100.parquet",
    "agabus": "BC_shard_00001-train_1001.parquet",
    "rehoboam": "BC_shard_00001-train_1002.parquet",
    "confident": "BC_shard_00001-train_1004.parquet",
    "manasseh": "BC_shard_00001-train_1005.parquet",
    "fawns": "BC_shard_00001-train_1006.parquet",
    "insulted": "BC_shard_00001-train_1007.parquet",
    "barabbas": "BC_shard_00001-train_1008.parquet",
    "capernaum": "BC_shard_00001-train_101.parquet",
    "oh": "BC_shard_00001-train_1010.parquet",
    "bribes": "BC_shard_00001-train_1012.parquet",
    "beg": "BC_shard_00001-train_1014.parquet",
    "wrestle": "BC_shard_00001-train_1015.parquet",
    "pay": "BC_shard_00001-train_1017.parquet",
    "coals": "BC_shard_00001-train_1018.parquet",
    "kiriath jearim": "BC_shard_00001-train_1019.parquet",
    "unlike": "BC_shard_00001-train_102.parquet",
    "miletus": "BC_shard_00001-train_1020.parquet",
    "secundus": "BC_shard_00001-train_1022.parquet",
    "feels": "BC_shard_00001-train_1024.parquet",
    "covenant box": "BC_shard_00001-train_1025.parquet",
    "hear": "BC_shard_00001-train_1026.parquet",
    "organizes": "BC_shard_00001-train_1027.parquet",
    "king sihon": "BC_shard_00001-train_1028.parquet",
    "arabia": "BC_shard_00001-train_1031.parquet",
    "crete": "BC_shard_00001-train_1032.parquet",
    "word": "BC_shard_00001-train_1033.parquet",
    "fashion": "BC_shard_00001-train_1035.parquet",
    "joseph carpenter": "BC_shard_00001-train_1036.parquet",
    "done": "BC_shard_00001-train_1038.parquet",
    "escape": "BC_shard_00001-train_1039.parquet",
    "saved": "BC_shard_00001-train_104.parquet",
    "honour": "BC_shard_00001-train_1042.parquet",
    "fellow": "BC_shard_00001-train_1043.parquet",
    "included": "BC_shard_00001-train_1045.parquet",
    "king melchizedek": "BC_shard_00001-train_1046.parquet",
    "order": "BC_shard_00001-train_1047.parquet",
    "rage": "BC_shard_00001-train_1048.parquet",
    "cream": "BC_shard_00001-train_1049.parquet",
    "king nebuchadnezzar": "BC_shard_00001-train_105.parquet",
    "murder": "BC_shard_00001-train_1051.parquet",
    "juice": "BC_shard_00001-train_1053.parquet",
    "cares": "BC_shard_00001-train_1054.parquet",
    "ittai": "BC_shard_00001-train_1055.parquet",
    "king of persia": "BC_shard_00001-train_1057.parquet",
    "camp": "BC_shard_00001-train_1059.parquet",
    "found": "BC_shard_00001-train_106.parquet",
    "block": "BC_shard_00001-train_1060.parquet",
    "sent": "BC_shard_00001-train_1061.parquet",
    "abarim mountains": "BC_shard_00001-train_1062.parquet",
    "storm": "BC_shard_00001-train_1063.parquet",
    "shouting": "BC_shard_00001-train_1064.parquet",
    "experience": "BC_shard_00001-train_1065.parquet",
    "singer": "BC_shard_00001-train_1066.parquet",
    "pet": "BC_shard_00001-train_1069.parquet",
    "example": "BC_shard_00001-train_107.parquet",
    "babylonia": "BC_shard_00001-train_1070.parquet",
    "haran": "BC_shard_00001-train_1071.parquet",
    "check": "BC_shard_00001-train_1072.parquet",
    "feast & party": "BC_shard_00001-train_1075.parquet",
    "tamar": "BC_shard_00001-train_1076.parquet",
    "purple": "BC_shard_00001-train_1077.parquet",
    "branches": "BC_shard_00001-train_1078.parquet",
    "asia": "BC_shard_00001-train_1079.parquet",
    "faithful": "BC_shard_00001-train_108.parquet",
    "mordecai": "BC_shard_00001-train_1082.parquet",
    "insects": "BC_shard_00001-train_1084.parquet",
    "roof": "BC_shard_00001-train_1085.parquet",
    "stayed": "BC_shard_00001-train_1086.parquet",
    "earth": "BC_shard_00001-train_1089.parquet",
    "stole": "BC_shard_00001-train_109.parquet",
    "know well": "BC_shard_00001-train_1093.parquet",
    "biggest": "BC_shard_00001-train_1094.parquet",
    "ways": "BC_shard_00001-train_1095.parquet",
    "naked": "BC_shard_00001-train_1098.parquet",
    "one": "BC_shard_00001-train_1099.parquet",
    "aristobulus": "BC_shard_00001-train_11.parquet",
    "habit": "BC_shard_00001-train_110.parquet",
    "rephidim": "BC_shard_00001-train_1100.parquet",
    "salim": "BC_shard_00001-train_1101.parquet",
    "person": "BC_shard_00001-train_1218.parquet",
    "listen": "BC_shard_00001-train_1419.parquet",
    "feel": "BC_shard_00002-train_1815.parquet",
    "food": "BC_shard_00002-train_1826.parquet",
    "try": "BC_shard_00003-train_1906.parquet",
    "stop": "BC_shard_00003-train_2059.parquet",
    "write": "BC_shard_00003-train_206.parquet",
    "call": "BC_shard_00003-train_223.parquet",
    "win": "BC_shard_00003-train_2284.parquet",
    "like": "BC_shard_00004-train_2415.parquet",
    "love": "BC_shard_00004-train_2484.parquet",
    "stand": "BC_shard_00004-train_2513.parquet",
    "wash": "BC_shard_00004-train_2595.parquet",
    "ask": "BC_shard_00004-train_2644.parquet",
    "walk": "BC_shard_00005-train_2813.parquet",
    "think": "BC_shard_00005-train_3.parquet",
    "close": "BC_shard_00005-train_3104.parquet",
    "buy": "BC_shard_00006-train_382.parquet",
    "speak": "BC_shard_00006-train_411.parquet",
    "eat": "BC_shard_00006-train_59.parquet",
    "cook": "BC_shard_00007-train_895.parquet",
    "run": "BC_shard_00007-train_950.parquet",
    # Task 13: 10 verified BridgeConn_ISL gap-closure concepts (CC BY-SA 4.0)
    "very": "BC_shard_00006-train_72.parquet",
    "everyone": "BC_shard_00004-train_2458.parquet",
    "drop": "BC_shard_00002-train_1592.parquet",
    "tonight": "BC_shard_00001-train_1318.parquet",
    "dinner": "BC_shard_00004-train_2344.parquet",
    "together": "BC_shard_00002-train_1726.parquet",
    "clearly": "BC_shard_00004-train_2665.parquet",
    "when": "BC_shard_00006-train_605.parquet",
    "hands": "BC_shard_00001-train_1151.parquet",
    "music": "BC_shard_00002-train_1516.parquet",
    # Task 24: 19 verified everyday BridgeConn_ISL concepts (CC BY-SA 4.0)
    "again": "BC_shard_00003-train_2115.parquet",
    "all": "BC_shard_00003-train_2162.parquet",
    "believe": "BC_shard_00001-train_1372.parquet",
    "bread": "BC_shard_00003-train_2246.parquet",
    "bring": "BC_shard_00002-train_1856.parquet",
    "build": "BC_shard_00002-train_1712.parquet",
    "busy": "BC_shard_00006-train_632.parquet",
    "change": "BC_shard_00002-train_1777.parquet",
    "choose": "BC_shard_00003-train_2038.parquet",
    "correct": "BC_shard_00004-train_2320.parquet",
    "country": "BC_shard_00003-train_193.parquet",
    "different": "BC_shard_00004-train_2317.parquet",
    "difficult": "BC_shard_00004-train_2692.parquet",
    "enough": "BC_shard_00004-train_2601.parquet",
    "people": "BC_shard_00001-train_1313.parquet",
    "remember": "BC_shard_00006-train_651.parquet",
    "send": "BC_shard_00006-train_643.parquet",
    "share": "BC_shard_00006-train_527.parquet",
    "welcome": "BC_shard_00007-train_786.parquet",
    # Task 34 vetted AVATAR_PASS BridgeConn_ISL additions (+21 playable, unreviewed)
    "teeth": "BC_shard_00003-train_1909.parquet",
    "health": "BC_shard_00001-train_1256.parquet",
    "born": "BC_shard_00003-train_1983.parquet",
    "broke": "BC_shard_00006-train_538.parquet",
    "couple": "BC_shard_00004-train_2370.parquet",
    "cute": "BC_shard_00003-train_2249.parquet",
    "divorced": "BC_shard_00006-train_458.parquet",
    "eggs": "BC_shard_00006-train_675.parquet",
    "eyes": "BC_shard_00005-train_2940.parquet",
    "five": "BC_shard_00001-train_1211.parquet",
    "fresh": "BC_shard_00005-train_2976.parquet",
    "get": "BC_shard_00004-train_2541.parquet",
    "hair": "BC_shard_00005-train_2914.parquet",
    "hungry": "BC_shard_00002-train_1810.parquet",
    "near": "BC_shard_00002-train_1626.parquet",
    "out": "BC_shard_00007-train_747.parquet",
    "room": "BC_shard_00004-train_2473.parquet",
    "silver": "BC_shard_00001-train_1110.parquet",
    "spoon": "BC_shard_00006-train_342.parquet",
    "sun": "BC_shard_00001-train_1246.parquet",
    "ticket": "BC_shard_00003-train_2157.parquet",
}


def is_bridgeconn_project_care_enabled() -> bool:
    """Feature flag for controlled Stage 4F BridgeConn PROJECT and CARE integration (default OFF)."""
    return os.getenv("ISL_ENABLE_BRIDGECONN_PROJECT_CARE", "0").strip().lower() in ("1", "true", "yes", "on")


def is_bridgeconn_stage4g_enabled() -> bool:
    """Feature flag for controlled Stage 4G BridgeConn FOLLOW, PLAN, and WATCH integration (default OFF)."""
    return os.getenv("ISL_ENABLE_BRIDGECONN_STAGE4G", "0").strip().lower() in ("1", "true", "yes", "on")


_BRIDGECONN_STAGE4F_MAP: Dict[str, str] = {
    "project": "BC_shard_00004-train_2398.parquet",
    "care": "BC_shard_00001-train_1351.parquet",
}
_BRIDGECONN_STAGE4G_MAP: Dict[str, str] = {
    "follow": "BC_shard_00001-train_1423.parquet",
    "plan": "BC_shard_00003-train_2154.parquet",
    "watch": "BC_shard_00003-train_2083.parquet",
}
_BRIDGECONN_STAGE4F_DIR = Path(r"D:\ISL_Research_2026\experiments\stage4e_five_sign_motion_validation\parquets")


def get_bridgeconn_stage2b_index() -> Dict[str, Path]:
    """Return cached map of Stage 2B.1-verified BridgeConn_ISL Parquets (CC BY-SA 4.0)."""
    global _bridgeconn_stage2b_index
    if not ENABLE_BRIDGECONN_STAGE2B:
        return {}
    if _bridgeconn_stage2b_index is None:
        found: Dict[str, Path] = {}
        search_dirs = [
            Path(r"D:\ISL_Research_2026\experiments\stage2A_preprocessing\samples"),
            Path(r"D:\ISL_Research_2026\experiments\stage2B_motion_generation\parquets"),
            Path(r"D:\ISL_Research_2026\experiments\stage3_bridgeconn_motion_expansion\parquets"),
            Path(r"D:\ISL_Research_2026\experiments\stage4_remaining_extraction\parquets"),
            Path(r"D:\ISL_Research_2026\experiments\sentence_vocabulary_gap_closure\parquets"),
            Path(r"D:\ISL_Research_2026\experiments\bridgeconn_vocabulary_expansion\parquets"),
            Path(r"D:\ISL_Research_2026\experiments\bridgeconn_candidate_motion_extraction\parquets"),
        ]
        for gloss_key, fname in _BRIDGECONN_STAGE2B_MAP.items():
            for sd in search_dirs:
                cand = sd / fname
                if cand.exists():
                    found[gloss_key] = cand
                    break
        _bridgeconn_stage2b_index = found

    if not is_bridgeconn_project_care_enabled() and not is_bridgeconn_stage4g_enabled():
        return _bridgeconn_stage2b_index

    merged = dict(_bridgeconn_stage2b_index)
    if is_bridgeconn_project_care_enabled():
        for gloss_key, fname in _BRIDGECONN_STAGE4F_MAP.items():
            cand = _BRIDGECONN_STAGE4F_DIR / fname
            if cand.exists() and gloss_key not in merged:
                merged[gloss_key] = cand
    if is_bridgeconn_stage4g_enabled():
        for gloss_key, fname in _BRIDGECONN_STAGE4G_MAP.items():
            cand = _BRIDGECONN_STAGE4F_DIR / fname
            if cand.exists() and gloss_key not in merged:
                merged[gloss_key] = cand
    return merged


# Scoped motion-stability feature flags (enabled ONLY for TEST_STABILITY_GLOSSES)
ENABLE_ONE_EURO_TEST_PHRASES: bool = True
ENABLE_PALM_CONTINUITY_GUARD: bool = True
TEST_STABILITY_GLOSSES = frozenset({
    "hello",
    "thankyou",
    "goodmorning",
    "howareyou",
    "you",
    "happy",
    "school",
    "doctor",
    "book",
})


def _one_euro_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
    return 1.0 / (1.0 + tau / max(1e-4, dt))


def _apply_one_euro_series(
    values: List[float],
    timestamps_ms: List[float],
    min_cutoff: float = 1.8,
    beta: float = 0.08,
    d_cutoff: float = 1.0,
) -> List[float]:
    """Fresh, stateless One-Euro adaptive low-pass filter on a 1D sequence."""
    n = len(values)
    if n < 2:
        return list(values)
    out = [float(values[0])]
    dx_prev = 0.0
    for i in range(1, n):
        v = values[i]
        if v is None or not math.isfinite(float(v)):
            out.append(out[-1])
            continue
        dt_ms = float(timestamps_ms[i]) - float(timestamps_ms[i - 1])
        dt = (dt_ms / 1000.0) if dt_ms > 1.0 else (1.0 / 30.0)
        dx = (float(v) - out[-1]) / dt
        a_d = _one_euro_alpha(d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        cutoff = min_cutoff + beta * abs(dx_hat)
        a = _one_euro_alpha(cutoff, dt)
        out.append(a * float(v) + (1.0 - a) * out[-1])
        dx_prev = dx_hat
    return out


def _apply_one_euro_to_frames(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply One-Euro filtering to normalized wrist positions and finger curls."""
    if len(frames) < 2:
        return frames
    import copy
    filtered = copy.deepcopy(frames)
    ts = [float(f.get("timestamp_ms", i * (1000.0 / 30.0))) for i, f in enumerate(filtered)]

    for arm_key in ("right_arm", "left_arm"):
        for field in ("wrist_rel_nose_y", "wrist_rel_sh_x", "wrist_rel_sh_z"):
            series = [f["retargeting"][arm_key][field] for f in filtered]
            sm = _apply_one_euro_series(series, ts, min_cutoff=1.8, beta=0.08, d_cutoff=1.0)
            for f, val in zip(filtered, sm):
                f["retargeting"][arm_key][field] = round(val, 4)

    for fin_key in ("right_fingers", "left_fingers"):
        for digit in ("thumb", "index", "middle", "ring", "pinky"):
            series = [f["retargeting"][fin_key][digit] for f in filtered]
            sm = _apply_one_euro_series(series, ts, min_cutoff=2.5, beta=0.05, d_cutoff=1.0)
            for f, val in zip(filtered, sm):
                f["retargeting"][fin_key][digit] = round(max(0.0, val), 4)

    return filtered


def _vec_angle_deg(v1: List[float], v2: List[float]) -> float:
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def _norm_vec(v: np.ndarray) -> List[float]:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return [0.0, 0.0, 1.0]
    u = v / n
    return [round(float(u[0]), 4), round(float(u[1]), 4), round(float(u[2]), 4)]


def _apply_palm_continuity_guard(frames: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """
    Guard palm_normal against invalid vectors, isolated 1-frame spikes (>90 deg),
    and cross-product sign flips (>120 deg) while preserving genuine forearm rotations.
    """
    if len(frames) < 3:
        return frames, 0
    import copy
    guarded = copy.deepcopy(frames)
    interventions = 0

    for hand_key, flag_key in (("right_hand_detail", "has_right_hand"), ("left_hand_detail", "has_left_hand")):
        # Pass 1: invalid/near-zero palm_normal repair
        for i in range(1, len(guarded)):
            if not guarded[i].get(flag_key):
                continue
            p_curr = guarded[i]["retargeting"][hand_key].get("palm_normal")
            p_prev = guarded[i - 1]["retargeting"][hand_key].get("palm_normal")
            if p_prev is not None and (p_curr is None or float(np.linalg.norm(p_curr)) < 1e-6):
                guarded[i]["retargeting"][hand_key]["palm_normal"] = list(p_prev)
                interventions += 1

        # Pass 2: isolated 1-frame spike & sign-ambiguity guard
        for i in range(1, len(guarded)):
            if not guarded[i].get(flag_key):
                continue
            p_prev = guarded[i - 1]["retargeting"][hand_key].get("palm_normal")
            p_curr = guarded[i]["retargeting"][hand_key].get("palm_normal")
            f_prev = guarded[i - 1]["retargeting"][hand_key].get("finger_dir")
            f_curr = guarded[i]["retargeting"][hand_key].get("finger_dir")
            if p_prev is None or p_curr is None:
                continue

            ang_prev = _vec_angle_deg(p_prev, p_curr)
            ang_f = _vec_angle_deg(f_prev, f_curr) if (f_prev and f_curr) else 0.0

            # Isolated 1-frame spike: prev and next agree (<60 deg), curr jumps >90 deg from both
            if i + 1 < len(guarded) and guarded[i + 1].get(flag_key):
                p_next = guarded[i + 1]["retargeting"][hand_key].get("palm_normal")
                if p_next is not None:
                    ang_next = _vec_angle_deg(p_curr, p_next)
                    ang_span = _vec_angle_deg(p_prev, p_next)
                    if ang_prev > 90.0 and ang_next > 90.0 and ang_span < 60.0:
                        mid = np.asarray(p_prev, dtype=float) + np.asarray(p_next, dtype=float)
                        guarded[i]["retargeting"][hand_key]["palm_normal"] = _norm_vec(mid)
                        interventions += 1
                        continue

            # Cross-product sign ambiguity (>120 deg flip while finger_dir changed <45 deg)
            if ang_prev > 120.0 and ang_f < 45.0:
                flipped = -np.asarray(p_curr, dtype=float)
                guarded[i]["retargeting"][hand_key]["palm_normal"] = _norm_vec(flipped)
                interventions += 1
            elif ang_prev > 120.0:
                # Extreme onset/offset snap (>120 deg): soften 1-frame transition via normalized midpoint
                blend = 0.5 * np.asarray(p_prev, dtype=float) + 0.5 * np.asarray(p_curr, dtype=float)
                guarded[i]["retargeting"][hand_key]["palm_normal"] = _norm_vec(blend)
                interventions += 1

    return guarded, interventions


def get_isl_motion_sequence(
    gloss: str,
    trim_active_window: bool = True,
    use_one_euro: Optional[bool] = None,
    use_palm_guard: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """
    Retrieve a verified ISL INCLUDE Parquet take and convert it to
    avatar-compatible kinematics frames.
    """
    clean = gloss.lower().replace(".glb", "").strip()
    if clean == "tv":
        clean = "television"
    index = get_isl_word_index()
    takes = index.get(clean)
    source_dataset = "INCLUDE"
    source_license = "CC BY 4.0"
    if takes:
        # Prefer the median-length take for clean, representative motion
        target_path = takes[len(takes) // 2]
    else:
        bc_index = get_bridgeconn_stage2b_index()
        if clean not in bc_index:
            return None
        target_path = bc_index[clean]
        source_dataset = "BridgeConn_ISL"
        source_license = "CC BY-SA 4.0"
    df = pd.read_parquet(target_path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    if df.empty:
        return None

    frames_idx = np.sort(df["frame"].unique())
    T = len(frames_idx)
    f_map = {int(f): i for i, f in enumerate(frames_idx)}
    f_arr = df["frame"].map(f_map).to_numpy()
    types = df["type"].to_numpy()
    lm_idx = df["landmark_index"].to_numpy()
    xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float32)

    lh = np.full((T, 21, 3), np.nan, dtype=np.float32)
    rh = np.full((T, 21, 3), np.nan, dtype=np.float32)
    pose = np.full((T, 33, 3), np.nan, dtype=np.float32)
    face = np.full((T, len(FACE_INDICES), 3), np.nan, dtype=np.float32)

    m_lh = types == "left_hand"
    if np.any(m_lh):
        lh[f_arr[m_lh], lm_idx[m_lh]] = xyz[m_lh]
    m_rh = types == "right_hand"
    if np.any(m_rh):
        rh[f_arr[m_rh], lm_idx[m_rh]] = xyz[m_rh]
    m_pose = types == "pose"
    if np.any(m_pose):
        pose[f_arr[m_pose], lm_idx[m_pose]] = xyz[m_pose]

    face_map = {orig: new for new, orig in enumerate(FACE_INDICES)}
    m_face = (types == "face") & np.isin(lm_idx, FACE_INDICES)
    if np.any(m_face):
        mapped_face = np.vectorize(face_map.get)(lm_idx[m_face])
        face[f_arr[m_face], mapped_face] = xyz[m_face]

    lh_pres = ~np.isnan(lh[:, 0, 0])
    rh_pres = ~np.isnan(rh[:, 0, 0])
    face_pres = ~np.isnan(face[:, 0, 0])

    lh_c = _interpolate_nans(lh, max_gap=8)
    rh_c = _interpolate_nans(rh, max_gap=8)
    pose_c = _interpolate_nans(pose, max_gap=8)
    face_c = _interpolate_nans(face, max_gap=8)

    # Recompute presence after short-gap interpolation so brief motion-blur dropouts stay smooth
    lh_pres = ~np.isnan(lh_c[:, 0, 0])
    rh_pres = ~np.isnan(rh_c[:, 0, 0])

    # Compute overall + proximal/distal finger curls
    lh_curls = _compute_finger_curls(lh_c)
    rh_curls = _compute_finger_curls(rh_c)

    def _angle_3pt(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
        v1 = p0 - p1
        v2 = p2 - p1
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cos_v = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
        return math.acos(cos_v)

    def _hand_detail(h_pts: np.ndarray, is_right: bool, present: bool) -> Dict[str, Any]:
        digits = ["thumb", "index", "middle", "ring", "pinky"]
        chains = [
            (0, 1, 2, 3, 4),
            (0, 5, 6, 7, 8),
            (0, 9, 10, 11, 12),
            (0, 13, 14, 15, 16),
            (0, 17, 18, 19, 20),
        ]
        if not present:
            return {
                "mcp_curls": {d: 0.0 for d in digits},
                "pip_curls": {d: 0.0 for d in digits},
                "thumb_abduction": 0.0,
                "wrist_pitch": 0.0,
                "wrist_yaw": 0.0,
                "wrist_roll": 0.0,
            }

        mcp_c, pip_c = {}, {}
        for d, (i0, i1, i2, i3, i4) in zip(digits, chains):
            # Straight = pi rad -> 0 curl; bent = smaller angle -> positive flexion
            a_mcp = max(0.0, min(1.4, math.pi - _angle_3pt(h_pts[i0], h_pts[i1], h_pts[i2])))
            a_pip = max(0.0, min(1.4, math.pi - _angle_3pt(h_pts[i1], h_pts[i2], h_pts[i3])))
            mcp_c[d] = round(a_mcp, 4)
            pip_c[d] = round(a_pip, 4)

        # Thumb abduction relative to palm span (wrist->index MCP)
        v_th = h_pts[2] - h_pts[1]
        v_ix = h_pts[5] - h_pts[0]
        nth, nix = float(np.linalg.norm(v_th)), float(np.linalg.norm(v_ix))
        th_abd = 0.0
        if nth > 1e-6 and nix > 1e-6:
            th_abd = math.acos(max(-1.0, min(1.0, float(np.dot(v_th, v_ix)) / (nth * nix))))
        th_abd = max(0.0, min(1.2, th_abd))

        # Palm basis from wrist(0), index MCP(5), middle MCP(9), pinky MCP(17)
        # Convert MediaPipe (+x right, +y down, -z toward cam) -> Tahin World (+X, -Y, -Z)
        def _mp_to_tahin(v: np.ndarray) -> np.ndarray:
            return np.array([float(v[0]), -float(v[1]), -float(v[2])], dtype=np.float32)

        fwd = h_pts[9] - h_pts[0]
        nf = float(np.linalg.norm(fwd))
        across = (h_pts[5] - h_pts[17]) if is_right else (h_pts[17] - h_pts[5])
        na = float(np.linalg.norm(across))
        w_pitch, w_yaw, w_roll = 0.0, 0.0, 0.0
        finger_dir_w = [0.0, -1.0, 0.0]
        palm_n_w = [1.0, 0.0, 0.0] if is_right else [-1.0, 0.0, 0.0]
        if nf > 1e-5 and na > 1e-5:
            fwd_n = fwd / nf
            acc_n = across / na
            palm_n = np.cross(acc_n, fwd_n)
            npn = float(np.linalg.norm(palm_n))
            if npn > 1e-5:
                palm_n = palm_n / npn
                w_pitch = max(-0.9, min(0.9, math.atan2(-float(fwd_n[2]), max(1e-3, -float(fwd_n[1])))))
                w_yaw = max(-0.9, min(0.9, math.atan2(float(fwd_n[0]), max(1e-3, math.hypot(float(fwd_n[1]), float(fwd_n[2]))))))
                w_roll = max(-1.2, min(1.2, math.atan2(float(palm_n[0]), float(palm_n[2]))))

            # Tahin world-space orthonormal finger direction (+Y_local) & palmar normal (+Z_local)
            fw_w = _mp_to_tahin(fwd)
            nfw = float(np.linalg.norm(fw_w))
            rad_w = _mp_to_tahin(h_pts[5] - h_pts[17])
            nrd = float(np.linalg.norm(rad_w))
            if nfw > 1e-5 and nrd > 1e-5:
                fw_u = fw_w / nfw
                rad_u = rad_w / nrd
                pn_raw = np.cross(rad_u, fw_u) if is_right else np.cross(fw_u, rad_u)
                npnw = float(np.linalg.norm(pn_raw))
                if npnw > 1e-5:
                    pn_u = pn_raw / npnw
                    finger_dir_w = [round(float(fw_u[0]), 4), round(float(fw_u[1]), 4), round(float(fw_u[2]), 4)]
                    palm_n_w = [round(float(pn_u[0]), 4), round(float(pn_u[1]), 4), round(float(pn_u[2]), 4)]

        return {
            "mcp_curls": mcp_c,
            "pip_curls": pip_c,
            "thumb_abduction": round(th_abd, 4),
            "wrist_pitch": round(w_pitch, 4),
            "wrist_yaw": round(w_yaw, 4),
            "wrist_roll": round(w_roll, 4),
            "finger_dir": finger_dir_w,
            "palm_normal": palm_n_w,
        }

    frames_out: List[Dict[str, Any]] = []
    for t in range(T):
        l_sh = pose_c[t, 11]
        r_sh = pose_c[t, 12]
        l_el = pose_c[t, 13]
        r_el = pose_c[t, 14]
        l_wr = pose_c[t, 15]
        r_wr = pose_c[t, 16]
        l_hip = pose_c[t, 23]
        r_hip = pose_c[t, 24]
        nose = pose_c[t, 0]

        sh_w = max(0.08, float(np.linalg.norm(r_sh[:2] - l_sh[:2])))
        sh_mid = (l_sh + r_sh) * 0.5
        hip_mid = (l_hip + r_hip) * 0.5

        r_elev = max(-1.5, min(1.8, float((r_sh[1] - r_el[1]) / sh_w)))
        r_abd = max(-1.5, min(1.5, float((r_el[0] - r_sh[0]) / sh_w)))
        r_flex = max(0.0, min(2.8, _angle_3pt(r_sh, r_el, r_wr)))

        l_elev = max(-1.5, min(1.8, float((l_sh[1] - l_el[1]) / sh_w)))
        l_abd = max(-1.5, min(1.5, float((l_sh[0] - l_el[0]) / sh_w)))
        l_flex = max(0.0, min(2.8, _angle_3pt(l_sh, l_el, l_wr)))

        r_sh_lift = max(-0.25, min(0.35, float((l_sh[1] - r_sh[1]) / sh_w)))
        l_sh_lift = max(-0.25, min(0.35, float((r_sh[1] - l_sh[1]) / sh_w)))

        r_det = _hand_detail(rh_c[t], is_right=True, present=bool(rh_pres[t]))
        l_det = _hand_detail(lh_c[t], is_right=False, present=bool(lh_pres[t]))

        # Normalized wrist positions relative to shoulders & nose (Tahin-compatible 3D axes)
        r_wr_y_rel_nose = float((r_wr[1] - nose[1]) / sh_w)
        l_wr_y_rel_nose = float((l_wr[1] - nose[1]) / sh_w)
        r_wr_x_rel_sh = float((r_wr[0] - sh_mid[0]) / sh_w)
        l_wr_x_rel_sh = float((l_wr[0] - sh_mid[0]) / sh_w)
        # Positive z_rel_sh means wrist reaches forward toward the camera (-z in MediaPipe)
        r_wr_z_rel_sh = float((r_sh[2] - r_wr[2]) / sh_w)
        l_wr_z_rel_sh = float((l_sh[2] - l_wr[2]) / sh_w)

        # Upper-body torso posture
        sp_roll = max(-0.30, min(0.30, float((r_sh[1] - l_sh[1]) / sh_w)))
        sp_yaw = max(-0.35, min(0.35, float((r_sh[2] - l_sh[2]) / sh_w) * 0.5))
        sp_pitch = max(-0.25, min(0.25, float((hip_mid[2] - sh_mid[2]) / sh_w) * 0.4))

        # Head orientation & non-manual facial features (INCLUDE face landmarks)
        # FACE_INDICES: 0:nose(1), 1:forehead(10), 2:chin(152), 3:mouthL(61), 4:mouthR(291),
        #               5:upLip(13), 6:loLip(14), 7:browL(105), 8:browR(334), 9:eyeL(159), 10:eyeR(386)
        hd_pitch, hd_yaw, hd_roll, mouth_open, brow_raise = 0.0, 0.0, 0.0, 0.0, 0.0
        if face_pres[t]:
            fc = face_c[t]
            face_h = max(0.03, float(np.linalg.norm(fc[2, :2] - fc[1, :2])))
            eye_mid_x = 0.5 * float(fc[9, 0] + fc[10, 0])
            hd_yaw = max(-0.45, min(0.45, (float(fc[0, 0]) - eye_mid_x) / face_h * 1.4))
            hd_roll = max(-0.35, min(0.35, (float(fc[9, 1]) - float(fc[10, 1])) / face_h * 1.2))
            nose_rel = (float(fc[0, 1]) - float(fc[1, 1])) / face_h
            hd_pitch = max(-0.35, min(0.35, (nose_rel - 0.52) * 1.5))
            mouth_open = max(0.0, min(1.0, (float(fc[6, 1]) - float(fc[5, 1])) / face_h * 5.0))
            brow_gap = 0.5 * ((float(fc[9, 1]) - float(fc[7, 1])) + (float(fc[10, 1]) - float(fc[8, 1])))
            brow_raise = max(0.0, min(1.0, (brow_gap / face_h - 0.05) * 6.0))
        else:
            hd_yaw = max(-0.35, min(0.35, float((nose[0] - sh_mid[0]) / sh_w) * 0.8))

        frames_out.append({
            "frame": int(frames_idx[t]),
            "timestamp_ms": int(round(t * (1000.0 / 30.0))),
            "has_pose": True,
            "has_left_hand": bool(lh_pres[t]),
            "has_right_hand": bool(rh_pres[t]),
            "has_face": bool(face_pres[t]),
            "retargeting": {
                "right_arm": {
                    "elevation": round(r_elev, 4),
                    "abduction": round(r_abd, 4),
                    "elbow_flex": round(r_flex, 4),
                    "shoulder_lift": round(r_sh_lift, 4),
                    "forearm_twist": round(r_det["wrist_roll"] * 0.5, 4),
                    "wrist_pitch": r_det["wrist_pitch"],
                    "wrist_yaw": r_det["wrist_yaw"],
                    "wrist_roll": r_det["wrist_roll"],
                    "wrist_rel_nose_y": round(r_wr_y_rel_nose, 4),
                    "wrist_rel_sh_x": round(r_wr_x_rel_sh, 4),
                    "wrist_rel_sh_z": round(r_wr_z_rel_sh, 4),
                },
                "left_arm": {
                    "elevation": round(l_elev, 4),
                    "abduction": round(l_abd, 4),
                    "elbow_flex": round(l_flex, 4),
                    "shoulder_lift": round(l_sh_lift, 4),
                    "forearm_twist": round(l_det["wrist_roll"] * 0.5, 4),
                    "wrist_pitch": l_det["wrist_pitch"],
                    "wrist_yaw": l_det["wrist_yaw"],
                    "wrist_roll": l_det["wrist_roll"],
                    "wrist_rel_nose_y": round(l_wr_y_rel_nose, 4),
                    "wrist_rel_sh_x": round(l_wr_x_rel_sh, 4),
                    "wrist_rel_sh_z": round(l_wr_z_rel_sh, 4),
                },
                "right_fingers": {
                    "thumb": round(float(rh_curls[t, 0]), 4),
                    "index": round(float(rh_curls[t, 1]), 4),
                    "middle": round(float(rh_curls[t, 2]), 4),
                    "ring": round(float(rh_curls[t, 3]), 4),
                    "pinky": round(float(rh_curls[t, 4]), 4),
                },
                "left_fingers": {
                    "thumb": round(float(lh_curls[t, 0]), 4),
                    "index": round(float(lh_curls[t, 1]), 4),
                    "middle": round(float(lh_curls[t, 2]), 4),
                    "ring": round(float(lh_curls[t, 3]), 4),
                    "pinky": round(float(lh_curls[t, 4]), 4),
                },
                "right_hand_detail": r_det,
                "left_hand_detail": l_det,
                "body_posture": {
                    "spine_pitch": round(sp_pitch, 4),
                    "spine_yaw": round(sp_yaw, 4),
                    "spine_roll": round(sp_roll, 4),
                },
                "head_and_face": {
                    "head_pitch": round(hd_pitch, 4),
                    "head_yaw": round(hd_yaw, 4),
                    "head_roll": round(hd_roll, 4),
                    "mouth_open": round(mouth_open, 4),
                    "brow_raise": round(brow_raise, 4),
                },
            },
        })

    lh_active = [bool(f["has_left_hand"]) and f["retargeting"]["left_arm"]["wrist_rel_nose_y"] < 1.8 for f in frames_out]
    rh_active = [bool(f["has_right_hand"]) and f["retargeting"]["right_arm"]["wrist_rel_nose_y"] < 1.8 for f in frames_out]

    source_total_frames = T
    source_duration_ms = int(round(T * (1000.0 / 30.0)))
    active_window_applied = False
    active_window_indices = [0, max(0, T - 1)]
    frames_final = frames_out

    if trim_active_window and T >= 16:
        any_active = [i for i in range(T) if lh_active[i] or rh_active[i]]
        if len(any_active) < 4:
            # Fallback for low-space signs: detect relative lift/forward reach from clip baseline
            ry_vals = [f["retargeting"]["right_arm"]["wrist_rel_nose_y"] for f in frames_out]
            ly_vals = [f["retargeting"]["left_arm"]["wrist_rel_nose_y"] for f in frames_out]
            rz_vals = [f["retargeting"]["right_arm"]["wrist_rel_sh_z"] for f in frames_out]
            lz_vals = [f["retargeting"]["left_arm"]["wrist_rel_sh_z"] for f in frames_out]
            ry_rest = float(np.percentile(ry_vals, 90))
            ly_rest = float(np.percentile(ly_vals, 90))
            rz_rest = float(np.percentile(rz_vals, 10))
            lz_rest = float(np.percentile(lz_vals, 10))
            any_active = [
                i for i in range(T)
                if (ry_rest - ry_vals[i] > 0.35)
                or (ly_rest - ly_vals[i] > 0.35)
                or (rz_vals[i] - rz_rest > 0.50)
                or (lz_vals[i] - lz_rest > 0.50)
            ]

        if len(any_active) >= 4:
            start_idx = max(0, any_active[0] - 2)
            end_idx = min(T - 1, any_active[-1] + 2)
            if (end_idx - start_idx + 1) >= 12 and (end_idx - start_idx + 1) < T:
                active_window_applied = True
                active_window_indices = [start_idx, end_idx]
                frames_final = []
                for rel_i, f in enumerate(frames_out[start_idx : end_idx + 1]):
                    f_copy = dict(f)
                    f_copy["source_timestamp_ms"] = f["timestamp_ms"]
                    f_copy["timestamp_ms"] = int(round(rel_i * (1000.0 / 30.0)))
                    frames_final.append(f_copy)

    lh_active_final = [bool(f["has_left_hand"]) and f["retargeting"]["left_arm"]["wrist_rel_nose_y"] < 1.8 for f in frames_final]
    rh_active_final = [bool(f["has_right_hand"]) and f["retargeting"]["right_arm"]["wrist_rel_nose_y"] < 1.8 for f in frames_final]

    one_euro_enabled = ENABLE_ONE_EURO_TEST_PHRASES if use_one_euro is None else bool(use_one_euro)
    palm_guard_enabled = ENABLE_PALM_CONTINUITY_GUARD if use_palm_guard is None else bool(use_palm_guard)
    in_test_scope = clean in TEST_STABILITY_GLOSSES

    one_euro_applied = False
    palm_guard_applied = False
    palm_guard_interventions = 0

    if in_test_scope and one_euro_enabled:
        frames_final = _apply_one_euro_to_frames(frames_final)
        one_euro_applied = True

    if (in_test_scope or (is_bridgeconn_stage4g_enabled() and clean in _BRIDGECONN_STAGE4G_MAP)) and palm_guard_enabled:
        frames_final, palm_guard_interventions = _apply_palm_continuity_guard(frames_final)
        palm_guard_applied = True

    final_T = len(frames_final)

    is_glass_ambiguous = source_dataset == "BridgeConn_ISL" and clean == "glass"
    return {
        "status": "verified_isl_include" if source_dataset == "INCLUDE" else "bridgeconn_isl_unreviewed",
        "language": "ISL",
        "source_dataset": source_dataset,
        "license": source_license,
        "review_status": "DATASET_DERIVED_UNREVIEWED",
        "expert_validated": False,
        "quality_status": "PASS_WITH_LIMITATIONS" if is_glass_ambiguous else "PASS",
        "ambiguous": is_glass_ambiguous,
        "production_ready": False,
        "ambiguity_note": (
            "Ambiguous English gloss (drinking vessel vs spectacles/material); limited hand detection (LH 37.0%, RH 62.5%); requires linguistic review."
            if is_glass_ambiguous
            else None
        ),
        "gloss": clean,
        "category": target_path.parent.parent.name if source_dataset == "INCLUDE" else "bridgeconn_stage2b",
        "source_sample": target_path.name,
        "articulation_schema": "isl_holistic_v2",
        "requires_both_hands": bool(np.mean(lh_active_final) > 0.15 and np.mean(rh_active_final) > 0.15),
        "transition_ms": 220,
        "fps": 30.0,
        "duration_ms": int(round(final_T * (1000.0 / 30.0))),
        "total_frames": final_T,
        "source_total_frames": source_total_frames,
        "source_duration_ms": source_duration_ms,
        "active_window_applied": active_window_applied,
        "active_window_indices": active_window_indices,
        "stability_flags": {
            "one_euro_applied": one_euro_applied,
            "palm_guard_applied": palm_guard_applied,
            "palm_guard_interventions": palm_guard_interventions,
            "test_scope_only": True,
        },
        "frames": frames_final,
    }


def _version_for_dir(model_dir: Path) -> str:
    resolved = model_dir.resolve()
    if resolved == ISL_V1_MODELS_DIR.resolve():
        return "v1"
    if ISL_V2_DEFAULT_DIR.exists() and resolved == ISL_V2_DEFAULT_DIR.resolve():
        return "v2"
    return "custom"


def get_active_isl_model_info() -> Dict[str, Any]:
    """Return active ISL model version/path and available V1/V2 checkpoints."""
    v2_ready = (ISL_V2_DEFAULT_DIR / "checkpoint.pt").exists() and (ISL_V2_DEFAULT_DIR / "label_map.json").exists()
    v1_ready = (ISL_V1_MODELS_DIR / "checkpoint.pt").exists() and (ISL_V1_MODELS_DIR / "label_map.json").exists()
    return {
        "active_version": _version_for_dir(ISL_MODELS_DIR),
        "active_dir": str(ISL_MODELS_DIR),
        "available_models": {
            "v2": {
                "dir": str(ISL_V2_DEFAULT_DIR),
                "ready": v2_ready,
                "arch": "BiLSTM",
                "feature_set": "hands_pose",
                "input_dim": 360,
            },
            "v1": {
                "dir": str(ISL_V1_MODELS_DIR),
                "ready": v1_ready,
                "arch": "CNN_LSTM",
                "feature_set": "hands_pose_face",
                "input_dim": 426,
            },
        },
    }


def set_active_isl_model(version_or_path: str) -> Dict[str, Any]:
    """Switch active ISL classifier cleanly between 'v2', 'v1', or an explicit checkpoint dir."""
    global ISL_MODELS_DIR, _isl_model_bundle
    key = version_or_path.strip().lower()
    if key == "v2":
        target = ISL_V2_DEFAULT_DIR
    elif key == "v1":
        target = ISL_V1_MODELS_DIR
    else:
        target = Path(version_or_path)

    if not (target / "checkpoint.pt").exists() or not (target / "label_map.json").exists():
        raise FileNotFoundError(f"ISL checkpoint.pt or label_map.json not found in '{target}'.")

    with _model_lock:
        ISL_MODELS_DIR = target
        _isl_model_bundle = None
    bundle = load_isl_classifier()
    info = get_active_isl_model_info()
    info["eval_summary"] = bundle.get("eval_summary", {}) if bundle else {}
    return info


def _load_bundle_from_dir(model_dir: Path) -> Optional[Dict[str, Any]]:
    ckpt_path = model_dir / "checkpoint.pt"
    label_path = model_dir / "label_map.json"
    if not ckpt_path.exists() or not label_path.exists():
        return None

    cache_key = str(model_dir.resolve())
    if cache_key in _isl_model_cache:
        return _isl_model_cache[cache_key]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    with open(label_path, "r", encoding="utf-8") as f:
        lmap = json.load(f)

    arch = ckpt["arch"]
    input_dim = int(ckpt["input_dim"])
    seq_len = int(ckpt["seq_len"])
    num_classes = int(ckpt["num_classes"])
    model = build_model(arch, input_dim, num_classes, seq_len=seq_len)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    eval_summary = {}
    eval_path = model_dir / "eval_summary.json"
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_summary = json.load(f)

    bundle = {
        "model": model,
        "arch": arch,
        "feature_set": ckpt["feature_set"],
        "input_dim": input_dim,
        "seq_len": seq_len,
        "num_classes": num_classes,
        "mean": np.array(ckpt["mean"], dtype=np.float32),
        "std": np.array(ckpt["std"], dtype=np.float32),
        "idx_to_label": lmap["idx_to_label"],
        "eval_summary": eval_summary,
        "model_dir": str(model_dir),
        "model_version": _version_for_dir(model_dir),
    }
    _isl_model_cache[cache_key] = bundle
    return bundle


def load_isl_classifier(model_version: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Lazy-load the active ISL classifier (defaults to V2 BiLSTM hands_pose when available)."""
    global _isl_model_bundle
    if model_version:
        mv = model_version.strip().lower()
        target_dir = ISL_V2_DEFAULT_DIR if mv == "v2" else (ISL_V1_MODELS_DIR if mv == "v1" else Path(model_version))
        return _load_bundle_from_dir(target_dir)

    with _model_lock:
        if _isl_model_bundle is not None and Path(_isl_model_bundle["model_dir"]).resolve() == ISL_MODELS_DIR.resolve():
            return _isl_model_bundle
        bundle = _load_bundle_from_dir(ISL_MODELS_DIR)
        _isl_model_bundle = bundle
        return bundle


def build_features_from_landmark_sequences(
    lh: np.ndarray,
    rh: np.ndarray,
    pose: np.ndarray,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Build normalized temporal features (hands_only=276, hands_pose=360, hands_pose_face=426)
    from raw (T, 21, 3) hands and (T, 33, 3) pose sequences using exact training parity.
    """
    T = len(pose)
    if T < 5:
        return None

    lh_present = (~np.isnan(lh[:, 0, 0])).astype(np.float32)[:, None]
    rh_present = (~np.isnan(rh[:, 0, 0])).astype(np.float32)[:, None]
    if np.sum(lh_present) + np.sum(rh_present) == 0:
        return None

    lh_c = _interpolate_nans(lh, max_gap=5)
    rh_c = _interpolate_nans(rh, max_gap=5)
    pose_c = _interpolate_nans(pose, max_gap=8)

    l_sh, r_sh = pose_c[:, 11], pose_c[:, 12]
    sh_mid = (l_sh + r_sh) * 0.5
    sh_width = np.clip(np.linalg.norm(r_sh[:, :2] - l_sh[:, :2], axis=1, keepdims=True), 0.08, 1.5)[:, :, None]

    pose_flat = ((pose_c[:, POSE_INDICES] - sh_mid[:, None, :]) / sh_width).reshape(T, -1)
    lw_rel_sh = (lh_c[:, 0] - sh_mid) / sh_width[:, 0] * lh_present
    rw_rel_sh = (rh_c[:, 0] - sh_mid) / sh_width[:, 0] * rh_present

    def norm_hand(h_arr: np.ndarray, pres: np.ndarray) -> np.ndarray:
        wrist = h_arr[:, 0:1, :]
        palm_scale = np.clip(np.linalg.norm(h_arr[:, 9, :2] - h_arr[:, 0, :2], axis=1, keepdims=True), 0.02, 0.8)[:, :, None]
        return ((h_arr - wrist) / palm_scale) * pres[:, :, None]

    lh_norm = norm_hand(lh_c, lh_present)
    rh_norm = norm_hand(rh_c, rh_present)
    lh_curls = _compute_finger_curls(lh_norm) * lh_present
    rh_curls = _compute_finger_curls(rh_norm) * rh_present

    hands_static = np.concatenate(
        [lh_norm.reshape(T, -1), rh_norm.reshape(T, -1), lh_curls, rh_curls, lh_present, rh_present],
        axis=1,
    )

    nose = pose_c[:, 0]
    lw_rel_nose = (lh_c[:, 0] - nose) / sh_width[:, 0] * lh_present
    rw_rel_nose = (rh_c[:, 0] - nose) / sh_width[:, 0] * rh_present
    inter_hand = (rh_c[:, 0] - lh_c[:, 0]) / sh_width[:, 0] * (lh_present * rh_present)
    pose_extra = np.concatenate([pose_flat, lw_rel_sh, rw_rel_sh, lw_rel_nose, rw_rel_nose, inter_hand], axis=1)

    def with_vel(static_seq: np.ndarray) -> np.ndarray:
        res = _resample_sequence(static_seq, SEQ_LEN)
        vel = np.zeros_like(res)
        vel[1:] = res[1:] - res[:-1]
        return np.concatenate([res, vel], axis=1).astype(np.float32)

    hands_only_seq = with_vel(hands_static)
    hands_pose_seq = with_vel(np.concatenate([hands_static, pose_extra], axis=1))
    hands_pose_face_seq = np.concatenate(
        [
            hands_pose_seq[:, :180],
            np.zeros((SEQ_LEN, 33), dtype=np.float32),
            hands_pose_seq[:, 180:],
            np.zeros((SEQ_LEN, 33), dtype=np.float32),
        ],
        axis=1,
    )

    return {
        "hands_only": hands_only_seq,
        "hands_pose": hands_pose_seq,
        "hands_pose_face": hands_pose_face_seq,
    }


def _assign_hands_by_pose_wrists(
    h_res: Any,
    p_arr: np.ndarray,
    fy: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assign MediaPipe HandLandmarker detections to anatomical left_hand / right_hand
    matching INCLUDE Parquet conventions (left_hand->pose[15], right_hand->pose[16]).
    Falls back to MediaPipe handedness only when pose wrists are absent.
    """
    lh_arr = np.full((21, 3), np.nan, dtype=np.float32)
    rh_arr = np.full((21, 3), np.nan, dtype=np.float32)
    if not (h_res.hand_landmarks and len(h_res.hand_landmarks) > 0):
        return lh_arr, rh_arr

    hands_pts = [
        np.array([[lm.x, lm.y * fy, lm.z] for lm in h_pts], dtype=np.float32)
        for h_pts in h_res.hand_landmarks
    ]
    l_wr_ok = not np.isnan(p_arr[15, 0])
    r_wr_ok = not np.isnan(p_arr[16, 0])

    if l_wr_ok and r_wr_ok:
        l_wr = p_arr[15, :2]
        r_wr = p_arr[16, :2]
        if len(hands_pts) == 1:
            w0 = hands_pts[0][0, :2]
            if float(np.linalg.norm(w0 - l_wr)) <= float(np.linalg.norm(w0 - r_wr)):
                lh_arr = hands_pts[0]
            else:
                rh_arr = hands_pts[0]
            return lh_arr, rh_arr
        else:
            h0, h1 = hands_pts[0], hands_pts[1]
            cost_0L_1R = float(np.linalg.norm(h0[0, :2] - l_wr) + np.linalg.norm(h1[0, :2] - r_wr))
            cost_0R_1L = float(np.linalg.norm(h0[0, :2] - r_wr) + np.linalg.norm(h1[0, :2] - l_wr))
            if cost_0L_1R <= cost_0R_1L:
                return h0, h1
            return h1, h0

    for hi, arr_pts in enumerate(hands_pts[:2]):
        side = "right"
        if h_res.handedness and hi < len(h_res.handedness) and h_res.handedness[hi]:
            side = h_res.handedness[hi][0].category_name.lower()
        if side == "left":
            lh_arr = arr_pts
        else:
            rh_arr = arr_pts
    return lh_arr, rh_arr


def _get_image_landmarkers():
    """Lazy-init persistent MediaPipe IMAGE-mode detectors for low-latency webcam frames."""
    global _mp_image_detectors
    with _mp_lock:
        if _mp_image_detectors is not None:
            return _mp_image_detectors
        import mediapipe as mp

        hand_model = ROOT / "hand_landmarker.task"
        pose_model = ROOT / "pose_landmarker.task"
        if not hand_model.exists() or not pose_model.exists():
            raise FileNotFoundError("MediaPipe task models (hand_landmarker.task / pose_landmarker.task) missing.")

        BaseOptions = mp.tasks.BaseOptions
        RunningMode = mp.tasks.vision.RunningMode
        h_opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model)),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        p_opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model)),
            running_mode=RunningMode.IMAGE,
            min_pose_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        h_mk = mp.tasks.vision.HandLandmarker.create_from_options(h_opts)
        p_mk = mp.tasks.vision.PoseLandmarker.create_from_options(p_opts)
        _mp_image_detectors = (h_mk, p_mk)
        return _mp_image_detectors


def extract_frame_landmarks_from_bgr(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract (lh_21x3, rh_21x3, pose_33x3, hand_detected) from a BGR image using persistent detectors."""
    import cv2
    import mediapipe as mp

    h_px, w_px = frame_bgr.shape[:2]
    fy = float(h_px) / max(1.0, float(w_px))
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    h_mk, p_mk = _get_image_landmarkers()
    with _mp_lock:
        h_res = h_mk.detect(mp_img)
        p_res = p_mk.detect(mp_img)

    p_arr = np.full((33, 3), np.nan, dtype=np.float32)
    if p_res.pose_landmarks and len(p_res.pose_landmarks) > 0:
        for idx_p, lm in enumerate(p_res.pose_landmarks[0]):
            p_arr[idx_p] = [lm.x, lm.y * fy, lm.z]

    lh_arr, rh_arr = _assign_hands_by_pose_wrists(h_res, p_arr, fy)
    hand_detected = bool((not np.isnan(lh_arr[0, 0])) or (not np.isnan(rh_arr[0, 0])))
    return lh_arr, rh_arr, p_arr, hand_detected


def extract_features_from_landmark_dicts(frames: List[Dict[str, Any]]) -> Optional[Dict[str, np.ndarray]]:
    """
    Convert a list of JSON landmark frames:
      [{"left_hand": [[x,y,z] x21] | None, "right_hand": ..., "pose": [[x,y,z] x33] | None}, ...]
    into normalized temporal feature tensors.
    """
    T = len(frames)
    if T < 5:
        return None
    lh = np.full((T, 21, 3), np.nan, dtype=np.float32)
    rh = np.full((T, 21, 3), np.nan, dtype=np.float32)
    pose = np.full((T, 33, 3), np.nan, dtype=np.float32)
    for t, fr in enumerate(frames):
        if fr.get("left_hand") is not None:
            arr = np.asarray(fr["left_hand"], dtype=np.float32)
            if arr.shape == (21, 3):
                lh[t] = arr
        if fr.get("right_hand") is not None:
            arr = np.asarray(fr["right_hand"], dtype=np.float32)
            if arr.shape == (21, 3):
                rh[t] = arr
        if fr.get("pose") is not None:
            arr = np.asarray(fr["pose"], dtype=np.float32)
            if arr.shape == (33, 3):
                pose[t] = arr
    return build_features_from_landmark_sequences(lh, rh, pose)


def predict_isl_from_features(
    feats_dict: Optional[Dict[str, np.ndarray]],
    confidence_threshold: float = 0.45,
    model_version: Optional[str] = None,
    invalid_reason: str = "Too few valid frames or zero hand landmarks detected.",
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """Run active ISL classifier on precomputed feature dict and return (response_dict, probs_np)."""
    bundle = load_isl_classifier(model_version=model_version)
    if bundle is None:
        raise RuntimeError("Trained ISL classifier checkpoint is not available yet.")

    t0 = time.perf_counter()
    if feats_dict is None:
        return (
            {
                "status": "invalid_input",
                "language": "ISL",
                "model_version": bundle["model_version"],
                "model_architecture": bundle["arch"],
                "feature_set": bundle["feature_set"],
                "predicted_sign": "UNKNOWN",
                "raw_top_sign": "UNKNOWN",
                "confidence": 0.0,
                "confidence_threshold": confidence_threshold,
                "is_uncertain": True,
                "reason": invalid_reason,
                "top_5": [],
                "model_latency_ms": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            None,
        )

    feat_key = bundle["feature_set"]
    x_raw = feats_dict[feat_key].astype(np.float32).copy()
    if feat_key == "hands_pose_face" and x_raw.shape[1] == 426:
        # Fallback if face landmarks are zeroed (e.g. video input without face_landmarker.task)
        if np.all(x_raw[:, 180:213] == 0.0) and np.all(x_raw[:, 393:426] == 0.0):
            x_raw[:, 180:213] = bundle["mean"][180:213]
            x_raw[:, 393:426] = bundle["mean"][393:426]

    x_norm = (x_raw - bundle["mean"]) / bundle["std"]
    tensor = torch.from_numpy(x_norm).unsqueeze(0)

    t_m0 = time.perf_counter()
    with torch.no_grad():
        logits = bundle["model"](tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top_vals, top_idxs = torch.topk(probs, k=min(5, len(probs)))
    model_ms = (time.perf_counter() - t_m0) * 1000.0

    idx_to_label = bundle["idx_to_label"]
    top_5 = [
        {"sign": idx_to_label[str(int(idx.item()))], "confidence": round(float(val.item()), 4)}
        for val, idx in zip(top_vals, top_idxs)
    ]

    best_sign = top_5[0]["sign"]
    best_conf = top_5[0]["confidence"]
    is_uncertain = best_conf < confidence_threshold

    return (
        {
            "status": "uncertain" if is_uncertain else "recognized",
            "language": "ISL",
            "model_version": bundle["model_version"],
            "model_architecture": bundle["arch"],
            "feature_set": feat_key,
            "input_dim": bundle["input_dim"],
            "predicted_sign": "UNKNOWN" if is_uncertain else best_sign,
            "raw_top_sign": best_sign,
            "confidence": best_conf,
            "confidence_threshold": confidence_threshold,
            "is_uncertain": is_uncertain,
            "reason": (
                f"Top confidence ({best_conf:.2%}) below threshold ({confidence_threshold:.0%})"
                if is_uncertain
                else "Recognized with confident match"
            ),
            "top_5": top_5,
            "model_latency_ms": round(model_ms, 2),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
        probs.numpy(),
    )


def predict_isl_from_parquet(
    parquet_path: Path,
    confidence_threshold: float = 0.45,
    model_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Run active ISL classifier on a Holistic Parquet sequence."""
    t0 = time.perf_counter()
    feats_dict = parse_parquet_to_features(parquet_path)
    res, _ = predict_isl_from_features(
        feats_dict,
        confidence_threshold=confidence_threshold,
        model_version=model_version,
        invalid_reason="Too few valid frames or zero hand landmarks detected.",
    )
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


def extract_features_from_video_frames(video_path: Path) -> Optional[Dict[str, np.ndarray]]:
    """
    Extract MediaPipe Pose + Left/Right Hand landmarks from a video file (.mp4/.avi/.webm)
    matching INCLUDE's isotropic aspect-ratio scaling and anatomical wrist handedness.
    """
    import cv2
    import mediapipe as mp

    hand_model = ROOT / "hand_landmarker.task"
    pose_model = ROOT / "pose_landmarker.task"
    if not hand_model.exists() or not pose_model.exists():
        raise FileNotFoundError("MediaPipe task models (hand_landmarker.task / pose_landmarker.task) missing.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    hand_opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_model)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    pose_opts = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model)),
        running_mode=RunningMode.VIDEO,
        min_pose_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    lh_list, rh_list, pose_list = [], [], []
    frame_idx = 0
    with HandLandmarker.create_from_options(hand_opts) as h_mk, PoseLandmarker.create_from_options(pose_opts) as p_mk:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h_px, w_px = frame.shape[:2]
            fy = float(h_px) / max(1.0, float(w_px))
            ts_ms = int(round(frame_idx * 1000.0 / max(1.0, fps)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            h_res = h_mk.detect_for_video(mp_img, ts_ms)
            p_res = p_mk.detect_for_video(mp_img, ts_ms)

            p_arr = np.full((33, 3), np.nan, dtype=np.float32)
            if p_res.pose_landmarks and len(p_res.pose_landmarks) > 0:
                for idx_p, lm in enumerate(p_res.pose_landmarks[0]):
                    p_arr[idx_p] = [lm.x, lm.y * fy, lm.z]

            lh_arr, rh_arr = _assign_hands_by_pose_wrists(h_res, p_arr, fy)
            pose_list.append(p_arr)
            lh_list.append(lh_arr)
            rh_list.append(rh_arr)
            frame_idx += 1

    cap.release()
    if len(pose_list) < 5:
        return None

    return build_features_from_landmark_sequences(np.stack(lh_list), np.stack(rh_list), np.stack(pose_list))


def predict_isl_from_video(
    video_path: Path,
    confidence_threshold: float = 0.45,
    model_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Run active ISL classifier on an uploaded video file."""
    t0 = time.perf_counter()
    t_ext0 = time.perf_counter()
    feats = extract_features_from_video_frames(video_path)
    extract_ms = (time.perf_counter() - t_ext0) * 1000.0

    res, _ = predict_isl_from_features(
        feats,
        confidence_threshold=confidence_threshold,
        model_version=model_version,
        invalid_reason="Video could not be decoded or contained insufficient hand landmarks.",
    )
    res["extract_latency_ms"] = round(extract_ms, 2)
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


class PredictionStabilizer:
    """Smooths rolling probabilities and requires streak agreement to prevent flickering."""

    def __init__(self, window_size: int = 5, min_streak: int = 2):
        self.window_size = window_size
        self.min_streak = min_streak
        self._probs_hist: deque = deque(maxlen=window_size)
        self._last_raw_sign: str = "UNKNOWN"
        self._streak: int = 0
        self._uncertain_streak: int = 0
        self._stable_sign: str = "UNKNOWN"
        self._stable_conf: float = 0.0

    def reset(self) -> None:
        self._probs_hist.clear()
        self._last_raw_sign = "UNKNOWN"
        self._streak = 0
        self._uncertain_streak = 0
        self._stable_sign = "UNKNOWN"
        self._stable_conf = 0.0

    def update(
        self,
        probs: Optional[np.ndarray],
        idx_to_label: Dict[str, str],
        confidence_threshold: float,
    ) -> Tuple[str, float, bool]:
        if probs is None:
            return self._stable_sign, self._stable_conf, self._stable_sign == "UNKNOWN"

        self._probs_hist.append(probs)
        avg_probs = np.mean(np.stack(self._probs_hist), axis=0)
        best_idx = int(np.argmax(avg_probs))
        smoothed_conf = round(float(avg_probs[best_idx]), 4)
        cand_sign = idx_to_label[str(best_idx)]

        if smoothed_conf < confidence_threshold:
            self._uncertain_streak += 1
            self._streak = 0
            if self._uncertain_streak >= self.min_streak:
                self._stable_sign = "UNKNOWN"
                self._stable_conf = smoothed_conf
            return self._stable_sign, self._stable_conf, True

        self._uncertain_streak = 0
        if cand_sign == self._last_raw_sign:
            self._streak += 1
        else:
            self._last_raw_sign = cand_sign
            self._streak = 1

        if self._streak >= self.min_streak or self._stable_sign == "UNKNOWN":
            self._stable_sign = cand_sign
            self._stable_conf = smoothed_conf

        return self._stable_sign, self._stable_conf, self._stable_sign == "UNKNOWN"


class WebcamSequenceSession:
    """Maintains a rolling 64-frame landmark sequence and runs BiLSTM + stabilization."""

    def __init__(self, max_frames: int = SEQ_LEN, min_frames: int = 12):
        self.max_frames = max_frames
        self.min_frames = min_frames
        self.lh_buf: deque = deque(maxlen=max_frames)
        self.rh_buf: deque = deque(maxlen=max_frames)
        self.pose_buf: deque = deque(maxlen=max_frames)
        self.timestamps: deque = deque(maxlen=30)
        self.stabilizer = PredictionStabilizer(window_size=5, min_streak=2)
        self.total_frames_seen = 0

    def reset(self) -> None:
        self.lh_buf.clear()
        self.rh_buf.clear()
        self.pose_buf.clear()
        self.timestamps.clear()
        self.stabilizer.reset()
        self.total_frames_seen = 0

    def effective_fps(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        dt = self.timestamps[-1] - self.timestamps[0]
        if dt <= 1e-6:
            return 0.0
        return round((len(self.timestamps) - 1) / dt, 2)

    def add_bgr_frame_and_predict(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 0.45,
        model_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        self.timestamps.append(t_start)
        self.total_frames_seen += 1

        t_ext0 = time.perf_counter()
        lh_arr, rh_arr, pose_arr, hand_detected = extract_frame_landmarks_from_bgr(frame_bgr)
        extract_ms = (time.perf_counter() - t_ext0) * 1000.0

        self.lh_buf.append(lh_arr)
        self.rh_buf.append(rh_arr)
        self.pose_buf.append(pose_arr)

        bundle = load_isl_classifier(model_version=model_version)
        if bundle is None:
            raise RuntimeError("Trained ISL classifier checkpoint is not available yet.")

        buf_len = len(self.pose_buf)
        if buf_len < self.min_frames:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "type": "prediction",
                "status": "buffering",
                "language": "ISL",
                "model_version": bundle["model_version"],
                "model_architecture": bundle["arch"],
                "feature_set": bundle["feature_set"],
                "predicted_sign": "UNKNOWN",
                "raw_top_sign": "UNKNOWN",
                "confidence": 0.0,
                "stabilized_sign": "UNKNOWN",
                "stabilized_confidence": 0.0,
                "is_uncertain": True,
                "hand_detected": hand_detected,
                "buffer_frames": buf_len,
                "min_frames": self.min_frames,
                "max_frames": self.max_frames,
                "top_5": [],
                "reason": f"Buffering rolling sequence ({buf_len}/{self.min_frames} frames)",
                "extract_latency_ms": round(extract_ms, 2),
                "model_latency_ms": 0.0,
                "pipeline_latency_ms": round(total_ms, 2),
                "effective_fps": self.effective_fps(),
            }

        feats = build_features_from_landmark_sequences(
            np.stack(self.lh_buf),
            np.stack(self.rh_buf),
            np.stack(self.pose_buf),
        )
        res, probs = predict_isl_from_features(
            feats,
            confidence_threshold=confidence_threshold,
            model_version=model_version,
            invalid_reason="No hands detected in rolling webcam window.",
        )
        stab_sign, stab_conf, stab_uncertain = self.stabilizer.update(
            probs, bundle["idx_to_label"], confidence_threshold
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0
        res.update({
            "type": "prediction",
            "stabilized_sign": stab_sign,
            "stabilized_confidence": stab_conf,
            "stabilized_uncertain": stab_uncertain,
            "hand_detected": hand_detected,
            "buffer_frames": buf_len,
            "min_frames": self.min_frames,
            "max_frames": self.max_frames,
            "extract_latency_ms": round(extract_ms, 2),
            "pipeline_latency_ms": round(total_ms, 2),
            "effective_fps": self.effective_fps(),
        })
        return res


def get_webcam_session(session_id: str) -> WebcamSequenceSession:
    if session_id not in _webcam_sessions:
        _webcam_sessions[session_id] = WebcamSequenceSession()
    return _webcam_sessions[session_id]


def clear_webcam_session(session_id: str) -> None:
    _webcam_sessions.pop(session_id, None)


def decode_base64_image_to_bgr(data_url_or_b64: str) -> Optional[np.ndarray]:
    import cv2

    raw = data_url_or_b64.split(",", 1)[1] if "," in data_url_or_b64 else data_url_or_b64
    img_bytes = base64.b64decode(raw)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

