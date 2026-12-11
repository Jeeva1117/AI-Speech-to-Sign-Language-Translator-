"""
SignAI ISL Leakage-Free Preprocessing & Whole-Burst Split Pipeline (v2)
=======================================================================
Creates versioned outputs strictly in:
  - dataset/isl/processed_v2/
  - reports/audit_v2/

Does NOT overwrite dataset/isl/processed/ or existing checkpoints/reports.

Grouping & Split Strategy:
  1. Within each class, sort recordings by numeric camera take ID (`MVI_xxxx`)
     extracted from filename.
  2. Group consecutive takes with `|take_i - take_{i-1}| <= BURST_GAP (10)` into
     atomic recording bursts (`burst_id`).
  3. Assign ENTIRE bursts to train / val / test — never splitting an identified
     burst across different sets.
  4. Edge cases (< 3 bursts):
       - 1-burst classes: assigned to train only (cannot be split without leakage).
       - 2-burst classes: larger burst -> train; 2nd burst alternates deterministically
         between test and val (cannot appear in all 3 splits simultaneously).
  5. Note: Explicit signer IDs are absent in the Kaggle INCLUDE Parquet files, so
     this pipeline enforces burst-level isolation rather than claiming full signer
     independence.
"""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.isl_preprocess import (
    _extract_take_number,
    find_dataset_root,
    parse_parquet_to_features,
)

PROC_V2_DIR = ROOT / "dataset" / "isl" / "processed_v2"
AUDIT_V2_DIR = ROOT / "reports" / "audit_v2"
BURST_GAP = 10


def group_into_bursts(items: List[dict], gap: int = BURST_GAP) -> List[List[dict]]:
    """Group class recordings sorted by take_num into contiguous recording bursts."""
    ordered = sorted(items, key=lambda x: (x["take_num"], x["filename"]))
    if not ordered:
        return []
    bursts: List[List[dict]] = [[ordered[0]]]
    for item in ordered[1:]:
        if abs(item["take_num"] - bursts[-1][-1]["take_num"]) <= gap:
            bursts[-1].append(item)
        else:
            bursts.append([item])
    for b_idx, burst in enumerate(bursts):
        t_min, t_max = burst[0]["take_num"], burst[-1]["take_num"]
        bid = f"{burst[0]['word']}__b{b_idx:02d}_{t_min}_{t_max}"
        for it in burst:
            it["burst_id"] = bid
    return bursts


def _array_hash(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()


def run_v2_preprocessing() -> None:
    PROC_V2_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_V2_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SignAI Stage 2A: Leakage-Free Whole-Burst ISL Preprocessing (v2)")
    print("=" * 72)

    ds_root = find_dataset_root()
    keypoints_dir = ds_root / "keypoints"
    parquet_files = sorted(list(keypoints_dir.rglob("*.parquet")))
    print(f"Dataset root: {ds_root} | Parquet files found: {len(parquet_files)}")

    seen_md5: Dict[str, str] = {}
    duplicates: List[dict] = []
    corrupted: List[dict] = []
    records_by_word: Dict[str, List[dict]] = defaultdict(list)

    for idx, pf in enumerate(parquet_files):
        word = pf.parent.name.strip().lower()
        category = pf.parent.parent.name.strip().lower()
        file_bytes = pf.read_bytes()
        md5 = hashlib.md5(file_bytes).hexdigest()
        rel_path = str(pf.relative_to(ds_root)).replace("\\", "/")

        if md5 in seen_md5:
            duplicates.append({"file": rel_path, "duplicate_of": seen_md5[md5], "md5": md5})
            continue
        seen_md5[md5] = rel_path

        try:
            feats = parse_parquet_to_features(pf)
        except Exception as exc:
            corrupted.append({"file": rel_path, "error": str(exc)})
            continue

        if feats is None:
            corrupted.append({"file": rel_path, "error": "Too few frames or missing hands"})
            continue

        records_by_word[word].append({
            "word": word,
            "category": category,
            "filename": pf.name,
            "take_num": _extract_take_number(pf.name),
            "rel_path": rel_path,
            "md5": md5,
            "orig_frames": int(feats["orig_frames"]),
            "nan_ratio": float(feats["nan_ratio"]),
            "feats": feats,
        })

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(parquet_files):
            print(f"  Parsed [{idx + 1}/{len(parquet_files)}] Parquet files...")

    active_words = sorted(records_by_word.keys())
    label_to_idx = {w: i for i, w in enumerate(active_words)}
    idx_to_label = {str(i): w for i, w in enumerate(active_words)}

    train_items, val_items, test_items = [], [], []
    per_class_dist: Dict[str, dict] = {}
    insufficient_classes = {
        "one_burst_train_only": [],
        "two_burst_train_and_test_only": [],
        "two_burst_train_and_val_only": [],
    }
    two_burst_counter = 0

    for cls_idx, w in enumerate(active_words):
        bursts = group_into_bursts(records_by_word[w], gap=BURST_GAP)
        nb = len(bursts)
        total_w = sum(len(b) for b in bursts)

        if nb == 1:
            tr_b, va_b, te_b = bursts, [], []
            insufficient_classes["one_burst_train_only"].append({
                "word": w, "samples": total_w, "bursts": 1,
                "reason": "Only 1 recording burst exists; cannot split without burst leakage.",
            })
        elif nb == 2:
            b_sorted = sorted(bursts, key=len, reverse=True)
            tr_b = [b_sorted[0]]
            two_burst_counter += 1
            if two_burst_counter % 2 == 1:
                va_b, te_b = [], [b_sorted[1]]
                insufficient_classes["two_burst_train_and_test_only"].append({
                    "word": w, "samples": total_w, "bursts": 2,
                    "reason": "Only 2 recording bursts exist; assigned to train+test (0 val).",
                })
            else:
                va_b, te_b = [b_sorted[1]], []
                insufficient_classes["two_burst_train_and_val_only"].append({
                    "word": w, "samples": total_w, "bursts": 2,
                    "reason": "Only 2 recording bursts exist; assigned to train+val (0 test).",
                })
        else:
            offset = (cls_idx * 3) % nb
            rot = bursts[offset:] + bursts[:offset]
            target = 0.15 * total_w
            best_ij: Tuple[int, int] = (1, 2)
            best_err = 1e9
            for i in range(1, nb - 1):
                for j in range(i + 1, nb):
                    c_tr = sum(len(b) for b in rot[:i])
                    c_va = sum(len(b) for b in rot[i:j])
                    c_te = sum(len(b) for b in rot[j:])
                    err = abs(c_va - target) + abs(c_te - target) + (100.0 if c_tr < total_w * 0.4 else 0.0)
                    if err < best_err:
                        best_err = err
                        best_ij = (i, j)
            i, j = best_ij
            tr_b, va_b, te_b = rot[:i], rot[i:j], rot[j:]

        for b in tr_b:
            train_items.extend(b)
        for b in va_b:
            val_items.extend(b)
        for b in te_b:
            test_items.extend(b)

        per_class_dist[w] = {
            "total_samples": total_w,
            "total_bursts": nb,
            "train_samples": sum(len(b) for b in tr_b),
            "val_samples": sum(len(b) for b in va_b),
            "test_samples": sum(len(b) for b in te_b),
            "train_bursts": len(tr_b),
            "val_bursts": len(va_b),
            "test_bursts": len(te_b),
        }

    # Integrity & leakage assertions
    tr_bursts = {it["burst_id"] for it in train_items}
    va_bursts = {it["burst_id"] for it in val_items}
    te_bursts = {it["burst_id"] for it in test_items}
    assert not (tr_bursts & va_bursts), "Burst overlap between train and val!"
    assert not (tr_bursts & te_bursts), "Burst overlap between train and test!"
    assert not (va_bursts & te_bursts), "Burst overlap between val and test!"

    tr_md5s = {it["md5"] for it in train_items}
    va_md5s = {it["md5"] for it in val_items}
    te_md5s = {it["md5"] for it in test_items}
    assert not (tr_md5s & va_md5s), "MD5 overlap between train and val!"
    assert not (tr_md5s & te_md5s), "MD5 overlap between train and test!"
    assert not (va_md5s & te_md5s), "MD5 overlap between val and test!"

    # Verify within-class take gap > BURST_GAP between train and val/test
    min_cross_gap = 10**9
    for w in active_words:
        tr_t = [it["take_num"] for it in train_items if it["word"] == w]
        te_t = [it["take_num"] for it in test_items if it["word"] == w]
        va_t = [it["take_num"] for it in val_items if it["word"] == w]
        for t in te_t + va_t:
            if tr_t:
                g = min(abs(t - x) for x in tr_t)
                if g < min_cross_gap:
                    min_cross_gap = g
    assert min_cross_gap > BURST_GAP, f"Found within-class take gap {min_cross_gap} <= {BURST_GAP}"

    # Save isl_splits_v2.json
    strip = lambda lst: [{k: v for k, v in it.items() if k != "feats"} for it in lst]
    splits_meta = {
        "version": "v2",
        "dataset": "INCLUDE (swaptr/indian-sign-language-mediapipe-holistic-landmarks)",
        "language": "ISL",
        "split_strategy": "whole_recording_burst_grouped",
        "burst_grouping_rule": f"Within each class, sort by MVI take number; consecutive takes with |delta| <= {BURST_GAP} form an atomic burst assigned whole to a single split.",
        "limitation_note": "Original Kaggle Parquet files omit explicit signer_id. Signer independence is NOT claimed; burst-level isolation is enforced.",
        "num_classes": len(active_words),
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "counts": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "burst_counts": {"train": len(tr_bursts), "val": len(va_bursts), "test": len(te_bursts)},
        "train": strip(train_items),
        "val": strip(val_items),
        "test": strip(test_items),
    }
    with open(PROC_V2_DIR / "isl_splits_v2.json", "w", encoding="utf-8") as f:
        json.dump(splits_meta, f, indent=2)

    # Save 360-dim (hands_pose) and 426-dim (hands_pose_face) caches + verify zero array hash overlap
    array_overlap_report = {}
    for feat_key in ["hands_pose", "hands_pose_face"]:
        X_tr = np.stack([it["feats"][feat_key] for it in train_items]).astype(np.float16)
        y_tr = np.array([label_to_idx[it["word"]] for it in train_items], dtype=np.int64)
        X_va = np.stack([it["feats"][feat_key] for it in val_items]).astype(np.float16)
        y_va = np.array([label_to_idx[it["word"]] for it in val_items], dtype=np.int64)
        X_te = np.stack([it["feats"][feat_key] for it in test_items]).astype(np.float16)
        y_te = np.array([label_to_idx[it["word"]] for it in test_items], dtype=np.int64)

        tr_h = {_array_hash(X_tr[i]) for i in range(len(X_tr))}
        va_h = {_array_hash(X_va[i]) for i in range(len(X_va))}
        te_h = {_array_hash(X_te[i]) for i in range(len(X_te))}
        assert not (tr_h & va_h), f"{feat_key}: feature hash overlap train/val!"
        assert not (tr_h & te_h), f"{feat_key}: feature hash overlap train/test!"
        assert not (va_h & te_h), f"{feat_key}: feature hash overlap val/test!"

        array_overlap_report[feat_key] = {
            "feature_dim": int(X_tr.shape[2]),
            "seq_len": int(X_tr.shape[1]),
            "train_val_overlap": len(tr_h & va_h),
            "train_test_overlap": len(tr_h & te_h),
            "val_test_overlap": len(va_h & te_h),
        }

        out_npz = PROC_V2_DIR / f"features_{feat_key}.npz"
        np.savez_compressed(
            out_npz,
            X_train=X_tr, y_train=y_tr,
            X_val=X_va, y_val=y_va,
            X_test=X_te, y_test=y_te,
        )
        print(f"  Saved {out_npz.name}: train={X_tr.shape}, val={X_va.shape}, test={X_te.shape}")

    audit_report = {
        "version": "v2",
        "total_parquet_scanned": len(parquet_files),
        "valid_samples": len(train_items) + len(val_items) + len(test_items),
        "active_classes": len(active_words),
        "duplicates_removed": len(duplicates),
        "corrupted_removed": len(corrupted),
        "burst_gap_threshold": BURST_GAP,
        "sample_counts": splits_meta["counts"],
        "burst_counts": splits_meta["burst_counts"],
        "same_burst_overlap_train_val": len(tr_bursts & va_bursts),
        "same_burst_overlap_train_test": len(tr_bursts & te_bursts),
        "same_burst_overlap_val_test": len(va_bursts & te_bursts),
        "md5_overlap_across_splits": 0,
        "min_within_class_take_gap_train_vs_eval": int(min_cross_gap),
        "array_hash_overlap": array_overlap_report,
        "classes_in_train": sum(1 for v in per_class_dist.values() if v["train_samples"] > 0),
        "classes_in_val": sum(1 for v in per_class_dist.values() if v["val_samples"] > 0),
        "classes_in_test": sum(1 for v in per_class_dist.values() if v["test_samples"] > 0),
        "insufficient_burst_classes": insufficient_classes,
        "per_class_distribution": per_class_dist,
        "signer_independence_claimed": False,
        "signer_note": "Kaggle INCLUDE Parquet files lack signer_id; whole-burst grouping removes take-burst leakage but does not guarantee unseen-signer splits.",
    }
    with open(AUDIT_V2_DIR / "split_audit_v2.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print(f"\nSplit audit saved to {AUDIT_V2_DIR / 'split_audit_v2.json'}")
    print(f"  Counts: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}")
    print(f"  Bursts: train={len(tr_bursts)}, val={len(va_bursts)}, test={len(te_bursts)}")
    print(f"  Min within-class take gap (train vs val/test): {min_cross_gap}")


if __name__ == "__main__":
    run_v2_preprocessing()
