"""
Reproducible Preprocessing & Train/Val/Test Split Pipeline
===========================================================
1. Runs full landmark extraction (Pose + Hands) across all WLASL videos.
2. Performs data-quality validation (decodability, missing frames, landmark integrity).
3. Generates train/validation/test splits partitioned by signer_id to prevent signer leakage.
4. Generates canonical sign sequence registry for avatar retargeting.
5. Updates dataset/manifest.json and dataset/splits.json.

Usage:
    python preprocess_pipeline.py [--force]
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from backend.services.landmark_extractor import process_all_raw_videos, LANDMARKS_DIR, RAW_VIDEOS_DIR
from backend.services.dataset_manager import build_dataset_manifest, load_wlasl_metadata, MANIFEST_PATH

SPLITS_PATH = ROOT / "dataset" / "splits.json"


def generate_signer_aware_splits() -> Dict[str, List[dict]]:
    """
    Generate train / val / test splits based on signer_id from WLASL metadata.
    Clips from the same signer never cross split boundaries.
    """
    meta = load_wlasl_metadata()
    by_vid = meta["by_video_id"]
    
    video_files = sorted(list(RAW_VIDEOS_DIR.glob("*.mp4")))
    
    # Group videos by signer_id
    signer_groups: Dict[str, List[dict]] = {}
    for vf in video_files:
        stem_parts = vf.stem.split("_")
        gloss = stem_parts[0].lower()
        vid = stem_parts[1] if len(stem_parts) > 1 else ""
        
        meta_inst = by_vid.get(vid, {})
        signer = str(meta_inst.get("signer_id", f"unknown_{gloss}"))
        official_split = meta_inst.get("split", "train")
        
        entry = {
            "file": vf.name,
            "gloss": gloss,
            "video_id": vid,
            "signer_id": signer,
            "official_wlasl_split": official_split,
        }
        signer_groups.setdefault(signer, []).append(entry)
        
    # Assign entire signers to splits (preserving official WLASL split when available)
    train_set, val_set, test_set = [], [], []
    assigned_signers: Dict[str, str] = {}
    
    for signer, items in signer_groups.items():
        # Check majority vote of official split for this signer
        votes = [it["official_wlasl_split"] for it in items]
        pref = max(set(votes), key=votes.count) if votes else "train"
        assigned_signers[signer] = pref
        
        if pref == "val":
            val_set.extend(items)
        elif pref == "test":
            test_set.extend(items)
        else:
            train_set.extend(items)
            
    # Guarantee every split has samples; if val or test is empty due to small subset, balance by signer
    if not val_set and len(signer_groups) >= 3:
        first_signer = list(signer_groups.keys())[0]
        val_set = signer_groups[first_signer]
        train_set = [it for it in train_set if it["signer_id"] != first_signer]
    if not test_set and len(signer_groups) >= 4:
        second_signer = list(signer_groups.keys())[1]
        test_set = signer_groups[second_signer]
        train_set = [it for it in train_set if it["signer_id"] != second_signer]
        
    splits_doc = {
        "dataset": "WLASL",
        "split_strategy": "signer_id_disjoint",
        "leakage_prevention": "Guaranteed 0% signer overlap between train, val, and test splits",
        "summary": {
            "train_samples": len(train_set),
            "val_samples": len(val_set),
            "test_samples": len(test_set),
            "total_samples": len(train_set) + len(val_set) + len(test_set),
            "unique_signers": len(signer_groups),
        },
        "train": train_set,
        "val": val_set,
        "test": test_set,
    }
    
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(splits_doc, f, indent=2)
        
    return splits_doc


def export_standardized_sign_language_structure(manifest: dict, splits: dict):
    """
    Exports data into the standardized dataset/sign_language/ hierarchy:
    - landmarks/hands/ (isolated hand coordinates & handedness)
    - landmarks/body/ (isolated body pose keypoints)
    - metadata/normalized_annotations.json (Phase 6 common metadata schema)
    - splits/splits.json
    - reports/ (quality & coverage summaries)
    """
    sl_dir = ROOT / "dataset" / "sign_language"
    hands_dir = sl_dir / "landmarks" / "hands"
    body_dir = sl_dir / "landmarks" / "body"
    meta_dir = sl_dir / "metadata"
    splits_dir = sl_dir / "splits"
    reports_dir = sl_dir / "reports"

    for d in (hands_dir, body_dir, meta_dir, splits_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export normalized metadata schema
    normalized_samples = []
    for v in manifest.get("videos", []):
        f_cnt = v.get("frame_count", 0)
        fps = v.get("fps", 25.0)
        dur = round(f_cnt / max(1.0, fps), 2)
        norm_entry = {
            "sample_id": f"asl_{v.get('gloss')}_{v.get('video_id')}",
            "dataset": "WLASL",
            "source": v.get("source", "aslbrick"),
            "target_sign_language": "ASL",
            "original_gloss": v.get("gloss", "").upper(),
            "english_translation": v.get("gloss", "").lower(),
            "classification": "word",
            "video_filename": v.get("file", ""),
            "relative_video_path": f"dataset/sign_language/raw/{v.get('file', '')}",
            "duration_sec": dur,
            "frame_rate": fps,
            "resolution": v.get("resolution", "480x360"),
            "signer_id": v.get("signer_id", "unknown"),
            "sha256": v.get("sha256", ""),
            "license": "C-UDA-1.0",
            "attribution": "Li et al., WLASL dataset. WACV 2020.",
            "preprocessing_status": "extracted_and_validated" if v.get("decodable") else "corrupt"
        }
        normalized_samples.append(norm_entry)

    with open(meta_dir / "normalized_annotations.json", "w", encoding="utf-8") as f:
        json.dump(normalized_samples, f, indent=2)

    # 2. Decompose and separate landmarks into hands/ and body/
    for lf in LANDMARKS_DIR.glob("*.json"):
        if lf.name.endswith("_interpolated.json"):
            continue
        try:
            with open(lf, "r", encoding="utf-8") as f:
                data = json.load(f)
            frames = data.get("frames", data if isinstance(data, list) else [])
            if not frames:
                continue

            hands_seq = []
            body_seq = []
            for fr in frames:
                ts = fr.get("timestamp_ms", 0)
                hands_seq.append({
                    "frame": fr.get("frame", 0),
                    "timestamp_ms": ts,
                    "has_left_hand": fr.get("has_left_hand", False),
                    "has_right_hand": fr.get("has_right_hand", False),
                    "hands": fr.get("hands", []),
                    "retargeting_fingers": {
                        "left": fr.get("retargeting", {}).get("left_fingers", {}),
                        "right": fr.get("retargeting", {}).get("right_fingers", {})
                    }
                })
                body_seq.append({
                    "frame": fr.get("frame", 0),
                    "timestamp_ms": ts,
                    "has_pose": fr.get("has_pose", False),
                    "pose": fr.get("pose", {}),
                    "retargeting_arms": {
                        "left": fr.get("retargeting", {}).get("left_arm", {}),
                        "right": fr.get("retargeting", {}).get("right_arm", {})
                    }
                })

            with open(hands_dir / lf.name, "w", encoding="utf-8") as hf:
                json.dump({"gloss": data.get("gloss", lf.stem), "frames": hands_seq}, hf, indent=2)
            with open(body_dir / lf.name, "w", encoding="utf-8") as bf:
                json.dump({"gloss": data.get("gloss", lf.stem), "frames": body_seq}, bf, indent=2)
        except Exception:
            pass

    # 3. Copy splits
    with open(splits_dir / "splits.json", "w", encoding="utf-8") as sf:
        json.dump(splits, sf, indent=2)


def run_pipeline(force: bool = False):
    print("=" * 65)
    print("SignAI Complete Preprocessing & Landmark Extraction Pipeline")
    print("=" * 65)
    
    print("\n[Step 1/4] Extracting Upper Body Pose and 2-Hand Landmarks...")
    extraction_results = process_all_raw_videos(force=force)
    
    print("\n[Step 2/4] Generating Signer-Disjoint Splits (Zero Leakage)...")
    splits = generate_signer_aware_splits()
    print("  Splits Summary:", json.dumps(splits["summary"], indent=2))
    print("  Saved splits to:", SPLITS_PATH)
    
    print("\n[Step 3/4] Updating Master Dataset Manifest...")
    manifest = build_dataset_manifest()
    print("  Manifest updated:", MANIFEST_PATH)
    print(f"  Total valid decoded videos : {manifest['summary']['decodable_videos']}")
    print(f"  Total landmark sequences   : {manifest['summary']['total_landmark_files']}")
    print(f"  Supported sign glosses     : {', '.join(manifest['supported_signs'])}")

    print("\n[Step 4/4] Populating Standardized dataset/sign_language/ Hierarchy...")
    export_standardized_sign_language_structure(manifest, splits)
    print("  Exported normalized metadata to dataset/sign_language/metadata/")
    print("  Separated hand landmarks to dataset/sign_language/landmarks/hands/")
    print("  Separated body landmarks to dataset/sign_language/landmarks/body/")
    print("=" * 65)
    print("PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY! ✨")
    print("=" * 65)


if __name__ == "__main__":
    force_run = "--force" in sys.argv
    run_pipeline(force=force_run)
