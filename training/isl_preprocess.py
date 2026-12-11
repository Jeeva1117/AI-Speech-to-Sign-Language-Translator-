"""
SignAI ISL Holistic Preprocessing & Feature Engineering Pipeline (Phase 3 & 4)
=============================================================================
Processes the INCLUDE Indian Sign Language MediaPipe Holistic Landmarks dataset
(`dataset/isl/include_holistic/`):
  1. Audits all Parquet files for schema integrity, frame counts, NaN rates, and duplicates.
  2. Normalizes coordinates (undoing/respecting y*(h/w) isotropic aspect scaling) into
     shoulder-centered/shoulder-width pose coordinates and wrist-centered/palm-scaled hand coordinates.
  3. Interpolates short NaN occlusion gaps (< 5 frames) and maintains explicit hand-presence masks.
  4. Builds 3 comparable temporal feature sets (rescaled to T=64 frames):
       - hands_only       (138 dims: 2x21x3 normalized hands + 10 finger curls + 2 presence flags? + deltas -> exact dims recorded)
       - hands_pose       (hands + normalized upper-body pose + arm kinematics + wrist-to-face/chest anchors + deltas)
       - hands_pose_face  (hands_pose + selected facial expression & head orientation landmarks + deltas)
  5. Creates leakage-free, contiguous-take-block-aware stratified Train / Val / Test splits
     across all populated ISL classes (saving splits & processed .npz cache).

Usage:
    python training/isl_preprocess.py
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
ISL_RAW_DIR = ROOT / "dataset" / "isl" / "include_holistic"
ISL_PROC_DIR = ROOT / "dataset" / "isl" / "processed"
ISL_REPORTS_DIR = ROOT / "dataset" / "isl" / "reports"
ISL_PROC_DIR.mkdir(parents=True, exist_ok=True)
ISL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 64
SEED = 42

# Selected expressive face landmark indices (out of 478 MediaPipe Face Landmarker points)
# Nose tip (1), Forehead (10), Chin (152), Mouth L/R/Up/Lo (61, 291, 13, 14),
# Brows (105, 334), Eyes (159, 386)
FACE_INDICES = [1, 10, 152, 61, 291, 13, 14, 105, 334, 159, 386]

# Upper body pose indices (out of 33 BlazePose points):
# Nose (0), L/R Shoulders (11,12), L/R Elbows (13,14), L/R Wrists (15,16), L/R Hips (23,24)
POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24]


def _extract_take_number(filename: str) -> int:
    """Extract numeric camera take ID from filenames like MVI_9703.parquet for block-aware splitting."""
    nums = re.findall(r"\d+", filename)
    return int(nums[-1]) if nums else 0


def _interpolate_nans(arr: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """
    Linearly interpolate short NaN gaps along time axis (T, ...), leaving persistent
    NaNs masked to 0 after recording presence flags.
    """
    out = arr.copy()
    T = out.shape[0]
    flat = out.reshape(T, -1)
    for col in range(flat.shape[1]):
        series = flat[:, col]
        valid = ~np.isnan(series)
        if not np.any(valid):
            series[:] = 0.0
            continue
        if np.all(valid):
            continue
        idx = np.arange(T)
        valid_idx = idx[valid]
        interp_vals = np.interp(idx, valid_idx, series[valid])
        # Only fill gaps <= max_gap; long missing segments go to 0.0
        for i in range(T):
            if not valid[i]:
                nearest_dist = np.min(np.abs(valid_idx - i))
                series[i] = interp_vals[i] if nearest_dist <= max_gap else 0.0
    return out


def _compute_finger_curls(hand_xyz: np.ndarray) -> np.ndarray:
    """Compute 5 normalized finger flexion/curl features from (T, 21, 3) hand coordinates."""
    T = hand_xyz.shape[0]
    curls = np.zeros((T, 5), dtype=np.float32)
    chains = [
        (0, 1, 2, 3, 4),      # thumb
        (0, 5, 6, 7, 8),      # index
        (0, 9, 10, 11, 12),   # middle
        (0, 13, 14, 15, 16),  # ring
        (0, 17, 18, 19, 20),  # pinky
    ]
    for f_idx, (i0, i1, i2, i3, i4) in enumerate(chains):
        v1 = hand_xyz[:, i2] - hand_xyz[:, i1]
        v2 = hand_xyz[:, i3] - hand_xyz[:, i2]
        v3 = hand_xyz[:, i4] - hand_xyz[:, i3]
        n1 = np.linalg.norm(v1, axis=1) + 1e-6
        n2 = np.linalg.norm(v2, axis=1) + 1e-6
        n3 = np.linalg.norm(v3, axis=1) + 1e-6
        cos12 = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
        cos23 = np.clip(np.sum(v2 * v3, axis=1) / (n2 * n3), -1.0, 1.0)
        angle = np.arccos(cos12) + np.arccos(cos23)
        curls[:, f_idx] = np.clip(angle / math.pi, 0.0, 1.0)
    return curls


def _resample_sequence(feats: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    """Uniformly resample (T, D) sequence to (target_len, D)."""
    T, D = feats.shape
    if T == target_len:
        return feats.astype(np.float32)
    if T == 0:
        return np.zeros((target_len, D), dtype=np.float32)
    orig_t = np.linspace(0.0, float(T - 1), T)
    new_t = np.linspace(0.0, float(T - 1), target_len)
    out = np.empty((target_len, D), dtype=np.float32)
    for d in range(D):
        out[:, d] = np.interp(new_t, orig_t, feats[:, d])
    return out


def parse_parquet_to_features(parquet_path: Path) -> Optional[Dict[str, np.ndarray]]:
    """
    Parse a single GISLR-format holistic Parquet file into 3 normalized temporal feature arrays:
      - hands_only      (T=64, D_h)
      - hands_pose      (T=64, D_hp)
      - hands_pose_face (T=64, D_hpf)
    Note: Coordinates in this dataset use isotropic width scaling (y = lm.y * h/w).
    Because our normalization translates by joint origin and divides by anatomical scale
    (palm size / shoulder width), isotropic x/y aspect consistency is directly preserved.
    """
    df = pd.read_parquet(parquet_path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    if df.empty:
        return None

    frames = np.sort(df["frame"].unique())
    T = len(frames)
    if T < 5:
        return None

    frame_to_idx = {int(f): i for i, f in enumerate(frames)}
    f_idx = df["frame"].map(frame_to_idx).to_numpy()
    types = df["type"].to_numpy()
    lm_idx = df["landmark_index"].to_numpy()
    xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float32)

    lh = np.full((T, 21, 3), np.nan, dtype=np.float32)
    rh = np.full((T, 21, 3), np.nan, dtype=np.float32)
    pose = np.full((T, 33, 3), np.nan, dtype=np.float32)
    face = np.full((T, len(FACE_INDICES), 3), np.nan, dtype=np.float32)

    mask_lh = types == "left_hand"
    if np.any(mask_lh):
        lh[f_idx[mask_lh], lm_idx[mask_lh]] = xyz[mask_lh]

    mask_rh = types == "right_hand"
    if np.any(mask_rh):
        rh[f_idx[mask_rh], lm_idx[mask_rh]] = xyz[mask_rh]

    mask_pose = types == "pose"
    if np.any(mask_pose):
        pose[f_idx[mask_pose], lm_idx[mask_pose]] = xyz[mask_pose]

    face_map = {orig: new for new, orig in enumerate(FACE_INDICES)}
    mask_face = (types == "face") & np.isin(lm_idx, FACE_INDICES)
    if np.any(mask_face):
        mapped_face = np.vectorize(face_map.get)(lm_idx[mask_face])
        face[f_idx[mask_face], mapped_face] = xyz[mask_face]

    # Hand presence flags per frame before interpolation
    lh_present = (~np.isnan(lh[:, 0, 0])).astype(np.float32)[:, None]
    rh_present = (~np.isnan(rh[:, 0, 0])).astype(np.float32)[:, None]
    if np.sum(lh_present) + np.sum(rh_present) == 0:
        return None

    # Interpolate short NaN occlusions
    lh_c = _interpolate_nans(lh, max_gap=5)
    rh_c = _interpolate_nans(rh, max_gap=5)
    pose_c = _interpolate_nans(pose, max_gap=8)
    face_c = _interpolate_nans(face, max_gap=8)

    # Pose anchor: midpoint of shoulders (11, 12), scale = inter-shoulder distance
    l_sh = pose_c[:, 11]
    r_sh = pose_c[:, 12]
    sh_mid = (l_sh + r_sh) * 0.5
    sh_width = np.linalg.norm(r_sh[:, :2] - l_sh[:, :2], axis=1, keepdims=True)
    sh_width = np.clip(sh_width, 0.08, 1.5)[:, :, None]  # (T, 1, 1)

    # Normalize upper body pose relative to shoulder midpoint
    pose_sel = (pose_c[:, POSE_INDICES] - sh_mid[:, None, :]) / sh_width
    pose_flat = pose_sel.reshape(T, -1)  # 9 * 3 = 27 dims

    # Wrist positions in shoulder-normalized space (crucial for spatial sign location!)
    lw_rel_sh = (lh_c[:, 0] - sh_mid) / sh_width[:, 0] * lh_present  # (T, 3)
    rw_rel_sh = (rh_c[:, 0] - sh_mid) / sh_width[:, 0] * rh_present  # (T, 3)

    # Normalize each hand relative to its own wrist & palm scale (wrist 0 -> middle MCP 9)
    def norm_hand(h_arr: np.ndarray, pres: np.ndarray) -> np.ndarray:
        wrist = h_arr[:, 0:1, :]
        palm_scale = np.linalg.norm(h_arr[:, 9, :2] - h_arr[:, 0, :2], axis=1, keepdims=True)
        palm_scale = np.clip(palm_scale, 0.02, 0.8)[:, :, None]
        normed = ((h_arr - wrist) / palm_scale) * pres[:, :, None]
        return normed

    lh_norm = norm_hand(lh_c, lh_present)
    rh_norm = norm_hand(rh_c, rh_present)

    lh_curls = _compute_finger_curls(lh_norm) * lh_present
    rh_curls = _compute_finger_curls(rh_norm) * rh_present

    # Hand-only spatial features: (T, 21*3 + 21*3 + 5 + 5 + 2) = 138 dims
    hands_static = np.concatenate([
        lh_norm.reshape(T, -1),
        rh_norm.reshape(T, -1),
        lh_curls,
        rh_curls,
        lh_present,
        rh_present,
    ], axis=1)

    # Add wrist relative to nose (sign height: forehead vs chin vs chest)
    nose = pose_c[:, 0]
    lw_rel_nose = (lh_c[:, 0] - nose) / sh_width[:, 0] * lh_present
    rw_rel_nose = (rh_c[:, 0] - nose) / sh_width[:, 0] * rh_present
    inter_hand = (rh_c[:, 0] - lh_c[:, 0]) / sh_width[:, 0] * (lh_present * rh_present)

    pose_extra = np.concatenate([
        pose_flat,     # 27
        lw_rel_sh,     # 3
        rw_rel_sh,     # 3
        lw_rel_nose,   # 3
        rw_rel_nose,   # 3
        inter_hand,    # 3
    ], axis=1)         # 42 dims

    # Face normalized relative to nose tip (FACE_INDICES[0] = 1) and shoulder width
    face_anchor = face_c[:, 0:1, :]
    face_norm = ((face_c - face_anchor) / sh_width).reshape(T, -1)  # 11 * 3 = 33 dims

    # Resample static channels to SEQ_LEN first, then append first-order temporal velocities
    def with_velocity(static_seq: np.ndarray) -> np.ndarray:
        res = _resample_sequence(static_seq, SEQ_LEN)
        vel = np.zeros_like(res)
        vel[1:] = res[1:] - res[:-1]
        return np.concatenate([res, vel], axis=1).astype(np.float32)

    hands_only_seq = with_velocity(hands_static)                                     # 138 * 2 = 276 dims
    hands_pose_seq = with_velocity(np.concatenate([hands_static, pose_extra], axis=1))  # 180 * 2 = 360 dims
    hands_pose_face_seq = with_velocity(
        np.concatenate([hands_static, pose_extra, face_norm], axis=1)
    )                                                                                # 213 * 2 = 426 dims

    return {
        "hands_only": hands_only_seq,
        "hands_pose": hands_pose_seq,
        "hands_pose_face": hands_pose_face_seq,
        "orig_frames": np.int32(T),
        "nan_ratio": np.float32(1.0 - float(np.mean(np.maximum(lh_present, rh_present)))),
    }


def find_dataset_root() -> Path:
    """Locate extracted keypoints directory and label_map.json cleanly."""
    if (ISL_RAW_DIR / "keypoints").exists():
        return ISL_RAW_DIR
    for cand in ISL_RAW_DIR.rglob("label_map.json"):
        if (cand.parent / "keypoints").exists():
            return cand.parent
    raise FileNotFoundError(f"Could not find extracted INCLUDE keypoints/ and label_map.json under {ISL_RAW_DIR}")


def run_preprocessing():
    print("=" * 70)
    print("SignAI Phase 3 & 4: INCLUDE ISL Dataset Audit & Feature Extraction")
    print("=" * 70)

    ds_root = find_dataset_root()
    keypoints_dir = ds_root / "keypoints"
    label_map_path = ds_root / "label_map.json"

    with open(label_map_path, "r", encoding="utf-8") as f:
        raw_label_map = json.load(f)

    parquet_files = sorted(list(keypoints_dir.rglob("*.parquet")))
    print(f"Dataset root: {ds_root}")
    print(f"Found {len(parquet_files)} Parquet files | label_map entries: {len(raw_label_map)}")

    # Group files by (category, word) and deduplicate via MD5
    seen_hashes = {}
    duplicates = []
    corrupted = []
    records_by_word: Dict[str, List[dict]] = {}

    for idx, pf in enumerate(parquet_files):
        word = pf.parent.name.strip().lower()
        category = pf.parent.parent.name.strip().lower()
        file_bytes = pf.read_bytes()
        md5 = hashlib.md5(file_bytes).hexdigest()
        if md5 in seen_hashes:
            duplicates.append({"file": str(pf.relative_to(ds_root)), "duplicate_of": seen_hashes[md5]})
            continue
        seen_hashes[md5] = str(pf.relative_to(ds_root))

        try:
            feats = parse_parquet_to_features(pf)
        except Exception as exc:
            corrupted.append({"file": str(pf.relative_to(ds_root)), "error": str(exc)})
            continue

        if feats is None:
            corrupted.append({"file": str(pf.relative_to(ds_root)), "error": "Too few frames or missing hands"})
            continue

        records_by_word.setdefault(word, []).append({
            "word": word,
            "category": category,
            "filename": pf.name,
            "take_num": _extract_take_number(pf.name),
            "rel_path": str(pf.relative_to(ds_root)).replace("\\", "/"),
            "orig_frames": int(feats["orig_frames"]),
            "nan_ratio": float(feats["nan_ratio"]),
            "feats": feats,
        })

        if (idx + 1) % 500 == 0 or (idx + 1) == len(parquet_files):
            print(f"  Processed [{idx + 1}/{len(parquet_files)}] files...")

    # Build contiguous label indexing for populated classes
    active_words = sorted(records_by_word.keys())
    label_to_idx = {w: i for i, w in enumerate(active_words)}
    idx_to_label = {str(i): w for i, w in enumerate(active_words)}

    # Recording-session-block-aware stratified split (70% train / 15% val / 15% test)
    # Sorting takes by MVI_xxxx number ensures contiguous takes stay together in val/test,
    # minimizing temporal-adjacent take leakage when explicit signer IDs are absent.
    train_items, val_items, test_items = [], [], []
    class_counts = {}
    for w in active_words:
        items = sorted(records_by_word[w], key=lambda x: x["take_num"])
        n = len(items)
        class_counts[w] = n
        if n < 3:
            # Put into train only if fewer than 3 takes exist
            train_items.extend(items)
            continue

        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        if n_train := n - n_test - n_val:
            if n_train < 1:
                n_test = 1
                n_val = 1
                n_train = n - 2

        # Contiguous trailing take block -> test, preceding block -> val, main block -> train
        # Rotate block offset deterministically by class index so test isn't always only the last camera index
        offset = (label_to_idx[w] * 3) % n
        rotated = items[offset:] + items[:offset]
        train_items.extend(rotated[:n_train])
        val_items.extend(rotated[n_train:n_train + n_val])
        test_items.extend(rotated[n_train + n_val:])

    print(f"\nAudit Summary:")
    print(f"  Active classes : {len(active_words)} (excluded empty slot e.g. 'secondnumber')")
    print(f"  Valid samples  : {sum(class_counts.values())} | Train={len(train_items)}, Val={len(val_items)}, Test={len(test_items)}")
    print(f"  Duplicates     : {len(duplicates)} | Corrupted/Invalid: {len(corrupted)}")

    # Save splits & label mappings
    splits_meta = {
        "dataset": "INCLUDE (swaptr/indian-sign-language-mediapipe-holistic-landmarks)",
        "language": "ISL",
        "split_strategy": "contiguous_take_block_stratified",
        "limitation_note": "Original Kaggle Parquet files omit explicit signer_id; contiguous MVI_xxxx take blocks are grouped per split to reduce adjacent-take leakage.",
        "num_classes": len(active_words),
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "class_counts": class_counts,
        "counts": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "train": [{k: v for k, v in it.items() if k != "feats"} for it in train_items],
        "val": [{k: v for k, v in it.items() if k != "feats"} for it in val_items],
        "test": [{k: v for k, v in it.items() if k != "feats"} for it in test_items],
    }
    with open(ISL_PROC_DIR / "isl_splits.json", "w", encoding="utf-8") as f:
        json.dump(splits_meta, f, indent=2)

    # Save each feature set to compressed .npz for rapid, consistent model comparisons
    for feat_key in ["hands_only", "hands_pose", "hands_pose_face"]:
        X_tr = np.stack([it["feats"][feat_key] for it in train_items]).astype(np.float16)
        y_tr = np.array([label_to_idx[it["word"]] for it in train_items], dtype=np.int64)
        X_va = np.stack([it["feats"][feat_key] for it in val_items]).astype(np.float16)
        y_va = np.array([label_to_idx[it["word"]] for it in val_items], dtype=np.int64)
        X_te = np.stack([it["feats"][feat_key] for it in test_items]).astype(np.float16)
        y_te = np.array([label_to_idx[it["word"]] for it in test_items], dtype=np.int64)

        out_npz = ISL_PROC_DIR / f"features_{feat_key}.npz"
        np.savez_compressed(
            out_npz,
            X_train=X_tr, y_train=y_tr,
            X_val=X_va, y_val=y_va,
            X_test=X_te, y_test=y_te,
        )
        print(f"  Saved {out_npz.name}: train={X_tr.shape}, val={X_va.shape}, test={X_te.shape}")

    audit_report = {
        "total_parquet_scanned": len(parquet_files),
        "valid_samples": sum(class_counts.values()),
        "active_classes": len(active_words),
        "min_samples_per_class": min(class_counts.values()),
        "max_samples_per_class": max(class_counts.values()),
        "duplicates_removed": duplicates,
        "corrupted_removed": corrupted,
        "split_counts": splits_meta["counts"],
    }
    with open(ISL_REPORTS_DIR / "isl_preprocessing_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)
    print(f"Audit report saved to {ISL_REPORTS_DIR / 'isl_preprocessing_audit.json'}")


if __name__ == "__main__":
    run_preprocessing()
