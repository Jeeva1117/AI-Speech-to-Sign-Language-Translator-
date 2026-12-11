"""
SignAI Multi-Task Dataset Preparation Engine
============================================
Prepares separate, reproducible manifests for distinct sign-language AI tasks:
1. Word-level Sign Recognition (Signer-disjoint splits)
2. Phrase-level Recognition
3. Continuous Sign Language Recognition
4. English-to-Sign Gloss Translation
5. Motion-Sequence Retrieval & Avatar Retargeting

Outputs saved to:
  dataset/sign_language/splits/
"""

import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "dataset" / "sign_language" / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

def build_task_manifests():
    # 1. Word-level recognition splits (loaded from master splits.json)
    with open(ROOT / "dataset" / "splits.json", "r", encoding="utf-8") as f:
        master_splits = json.load(f)

    word_manifest = {
        "task_name": "Word-Level ASL Sign Recognition",
        "modality": "Temporal Kinematics & Landmarks (16-dim normalized vectors)",
        "leakage_prevention": "Strictly signer-disjoint",
        "classes_count": len(set(x["gloss"] for x in master_splits.get("train", []) + master_splits.get("val", []) + master_splits.get("test", []))),
        "train": master_splits.get("train", []),
        "val": master_splits.get("val", []),
        "test": master_splits.get("test", [])
    }
    with open(SPLITS_DIR / "task1_word_recognition_splits.json", "w", encoding="utf-8") as f:
        json.dump(word_manifest, f, indent=2)

    # 2. Phrase-level recognition manifest
    with open(ROOT / "dataset" / "phrases.json", "r", encoding="utf-8") as f:
        phrases_data = json.load(f)

    phrase_samples = []
    for p, anims in phrases_data.items():
        phrase_samples.append({
            "phrase": p,
            "tokens": [a.replace(".glb", "") for a in anims],
            "motion_track_composition": anims
        })

    phrase_manifest = {
        "task_name": "Multi-Word ASL Phrase Recognition & Composition",
        "total_phrases": len(phrase_samples),
        "samples": phrase_samples
    }
    with open(SPLITS_DIR / "task2_phrase_recognition_splits.json", "w", encoding="utf-8") as f:
        json.dump(phrase_manifest, f, indent=2)

    # 3. Continuous Sentence & English-to-Gloss Translation manifests
    with open(ROOT / "data" / "isl_dataset.json", "r", encoding="utf-8") as f:
        isl_pairs = json.load(f)

    # Partition parallel sentence pairs into 80/10/10 splits
    n = len(isl_pairs)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    isl_split = {
        "task_name": "Continuous Sign Language Parallel Translation (ISL / SOV Grammar)",
        "dataset": "ISL-CSL Parallel Corpus",
        "total_pairs": n,
        "train": isl_pairs[:train_end],
        "val": isl_pairs[train_end:val_end],
        "test": isl_pairs[val_end:]
    }
    with open(SPLITS_DIR / "task3_continuous_sentence_splits.json", "w", encoding="utf-8") as f:
        json.dump(isl_split, f, indent=2)

    # 4. Motion-sequence retrieval & retargeting manifest
    with open(ROOT / "dataset" / "manifest.json", "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    retrieval_samples = []
    landmarks_dir = ROOT / "dataset" / "WLASL" / "landmarks"
    for sign in manifest_data.get("supported_signs", []):
        cand = landmarks_dir / f"{sign}.json"
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as sf:
                sdata = json.load(sf)
            retrieval_samples.append({
                "gloss": sign,
                "motion_file": cand.name,
                "total_frames": sdata.get("total_frames", len(sdata.get("frames", []))),
                "duration_ms": sdata.get("duration_ms", 2000),
                "fps": sdata.get("fps", 25.0),
                "rig_compatibility": "Ready Player Me 50-bone Humanoid Rig"
            })

    retrieval_manifest = {
        "task_name": "Kinematics Motion-Sequence Retrieval for 3D Character Animation",
        "total_verified_motion_sequences": len(retrieval_samples),
        "sequences": retrieval_samples
    }
    with open(SPLITS_DIR / "task5_motion_retrieval_manifest.json", "w", encoding="utf-8") as f:
        json.dump(retrieval_manifest, f, indent=2)

    print(f"Task manifests successfully generated in {SPLITS_DIR}:")
    print("  - task1_word_recognition_splits.json")
    print("  - task2_phrase_recognition_splits.json")
    print("  - task3_continuous_sentence_splits.json")
    print("  - task5_motion_retrieval_manifest.json")

if __name__ == "__main__":
    build_task_manifests()
