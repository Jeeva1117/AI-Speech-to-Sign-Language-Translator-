"""
SignAI Dataset Management & Discovery Pipeline
===============================================
Discovers, validates, and catalogs sign language datasets (WLASL, etc.).
Maintains machine-readable manifest (dataset/manifest.json).
Handles verifiable, authorized WLASL video downloads with checksums and decodability validation.
"""

import json
import hashlib
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
WLASL_DIR = DATASET_DIR / "WLASL"
RAW_VIDEOS_DIR = WLASL_DIR / "raw_videos"
LANDMARKS_DIR = WLASL_DIR / "landmarks"
MANIFEST_PATH = DATASET_DIR / "manifest.json"
WLASL_META_PATH = WLASL_DIR / "WLASL_v0.3.json"

RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_sha256(file_path: Path) -> str:
    """Calculate SHA256 checksum of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_video_decodable(video_path: Path) -> Tuple[bool, int, float, int, int]:
    """
    Verify video can be opened and decoded with OpenCV.
    Returns: (is_decodable, frame_count, fps, width, height)
    """
    if not video_path.exists() or video_path.stat().st_size == 0:
        return False, 0, 0.0, 0, 0
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, 0, 0.0, 0, 0
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    
    success, _ = cap.read()
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    
    return success, frame_count, fps, width, height


def load_wlasl_metadata() -> Dict[str, dict]:
    """
    Load WLASL metadata indexed by video_id and gloss.
    Returns: { "by_video_id": {video_id: instance}, "by_gloss": {gloss: [instances]} }
    """
    if not WLASL_META_PATH.exists():
        return {"by_video_id": {}, "by_gloss": {}}
    
    with open(WLASL_META_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    
    by_video_id = {}
    by_gloss = {}
    for entry in raw:
        gloss = entry.get("gloss", "").strip().lower()
        instances = entry.get("instances", [])
        by_gloss[gloss] = instances
        for inst in instances:
            vid = str(inst.get("video_id"))
            inst_copy = dict(inst)
            inst_copy["gloss"] = gloss
            by_video_id[vid] = inst_copy
            
    return {"by_video_id": by_video_id, "by_gloss": by_gloss}


def download_wlasl_sample(gloss: str, instance: dict, timeout: int = 25) -> Optional[Path]:
    """
    Download a single authorized WLASL video sample from direct URL (e.g. aslbrick or direct mp4).
    """
    url = instance.get("url", "")
    video_id = str(instance.get("video_id"))
    
    if not url.lower().endswith(".mp4"):
        return None
    
    target_path = RAW_VIDEOS_DIR / f"{gloss}_{video_id}.mp4"
    if target_path.exists() and target_path.stat().st_size > 5000:
        return target_path
    
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    req = urllib.request.Request(url, headers=headers)
    
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) > 5000:
                temp_path = target_path.with_suffix(".tmp")
                temp_path.write_bytes(data)
                temp_path.replace(target_path)
                return target_path
        except Exception:
            time.sleep(1.0)
            
    return None


def collect_missing_target_signs(target_glosses: List[str]) -> Dict[str, str]:
    """
    Downloads direct MP4 samples from WLASL for requested target glosses if not present.
    """
    meta = load_wlasl_metadata()
    by_gloss = meta["by_gloss"]
    results = {}
    
    for gloss in target_glosses:
        gloss_lower = gloss.lower()
        existing = list(RAW_VIDEOS_DIR.glob(f"{gloss_lower}_*.mp4"))
        if existing and any(v.stat().st_size > 5000 for v in existing):
            results[gloss_lower] = f"Existing: {existing[0].name}"
            continue
            
        instances = by_gloss.get(gloss_lower, [])
        # Prefer direct aslbrick mp4 sources (reliable, open research videos)
        direct_instances = [i for i in instances if i.get("url", "").lower().endswith(".mp4")]
        aslbrick_instances = [i for i in direct_instances if "aslbrick" in i.get("source", "").lower()]
        candidates = aslbrick_instances + [i for i in direct_instances if i not in aslbrick_instances]
        
        downloaded = None
        for inst in candidates:
            downloaded = download_wlasl_sample(gloss_lower, inst)
            if downloaded:
                results[gloss_lower] = f"Downloaded: {downloaded.name}"
                break
                
        if not downloaded:
            results[gloss_lower] = "Missing (no direct mp4 available)"
            
    return results


def build_dataset_manifest() -> dict:
    """
    Scan all raw videos, validate decoding, cross-reference metadata,
    check landmark sequences, and generate dataset/manifest.json.
    """
    meta = load_wlasl_metadata()
    by_vid = meta["by_video_id"]
    
    videos = []
    video_files = sorted(list(RAW_VIDEOS_DIR.glob("*.mp4")))
    gloss_samples: Dict[str, list] = {}
    
    for vf in video_files:
        name_parts = vf.stem.split("_")
        gloss = name_parts[0] if name_parts else vf.stem
        vid = name_parts[1] if len(name_parts) > 1 else ""
        
        meta_inst = by_vid.get(vid, {})
        decodable, frame_cnt, fps, w, h = verify_video_decodable(vf)
        sha = calculate_sha256(vf)
        
        v_info = {
            "file": vf.name,
            "gloss": gloss,
            "video_id": vid,
            "size_bytes": vf.stat().st_size,
            "sha256": sha,
            "decodable": decodable,
            "frame_count": frame_cnt,
            "fps": round(fps, 2),
            "resolution": f"{w}x{h}",
            "signer_id": meta_inst.get("signer_id", "unknown"),
            "split": meta_inst.get("split", "train"),
            "source": meta_inst.get("source", "wlasl"),
            "source_url": meta_inst.get("url", ""),
        }
        videos.append(v_info)
        gloss_samples.setdefault(gloss, []).append(v_info)
    
    # Check landmarks directory
    landmarks = []
    landmark_files = sorted(list(LANDMARKS_DIR.glob("*.json")))
    for lf in landmark_files:
        if lf.name.endswith("_interpolated.json"):
            continue
        try:
            with open(lf, "r", encoding="utf-8") as f:
                ldata = json.load(f)
            
            # Check structure (whether it contains frames with pose and hands)
            is_valid = isinstance(ldata, list) and len(ldata) > 0
            has_hands = any(bool(frame.get("hands")) for frame in ldata) if is_valid else False
            has_pose = any(bool(frame.get("pose")) for frame in ldata) if is_valid else False
            
            name_parts = lf.stem.split("_")
            gloss = name_parts[0]
            vid = name_parts[1] if len(name_parts) > 1 else ""
            
            landmarks.append({
                "file": lf.name,
                "gloss": gloss,
                "video_id": vid,
                "frame_count": len(ldata) if is_valid else 0,
                "has_hands": has_hands,
                "has_pose": has_pose,
                "size_bytes": lf.stat().st_size,
            })
        except Exception as e:
            landmarks.append({
                "file": lf.name,
                "error": str(e),
            })
    
    manifest = {
        "dataset_name": "WLASL (World-Level American Sign Language)",
        "version": "0.3",
        "license": "Computational Use of Data Agreement (C-UDA-1.0)",
        "license_url": "https://github.com/dxli94/WLASL",
        "sign_language": "American Sign Language (ASL)",
        "annotation_format": "Word-level gloss, bounding boxes, signer IDs, video intervals",
        "total_metadata_entries": len(by_vid),
        "total_metadata_glosses": len(meta.get("by_gloss", {})),
        "summary": {
            "total_videos_present": len(videos),
            "decodable_videos": sum(1 for v in videos if v["decodable"]),
            "corrupt_videos": sum(1 for v in videos if not v["decodable"]),
            "unique_glosses_with_video": len(gloss_samples),
            "total_landmark_files": len(landmarks),
            "glosses_with_landmarks": len(set(l["gloss"] for l in landmarks if "gloss" in l)),
        },
        "supported_signs": sorted(list(gloss_samples.keys())),
        "videos": videos,
        "landmarks": landmarks,
        "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        
    return manifest


if __name__ == "__main__":
    print("Collecting essential target signs from WLASL direct sources...")
    targets = ["school", "eat", "drink", "help", "want", "book"]
    dl_res = collect_missing_target_signs(targets)
    for k, v in dl_res.items():
        print(f"  {k:10s}: {v}")
        
    print("\nGenerating dataset manifest...")
    m = build_dataset_manifest()
    print("Manifest created:", MANIFEST_PATH)
    print("Summary:", json.dumps(m["summary"], indent=2))
    print("Supported signs:", m["supported_signs"])
