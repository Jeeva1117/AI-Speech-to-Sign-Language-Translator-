"""
CLI Dataset Discovery & Manifest Generator
Usage:
    python dataset_discovery.py [--download-targets]
"""
import sys
from pathlib import Path

# Add project root and backend to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from backend.services.dataset_manager import (
    collect_missing_target_signs,
    build_dataset_manifest,
    MANIFEST_PATH,
)

def main():
    print("=" * 65)
    print("SignAI WLASL Dataset Discovery & Verification Tool")
    print("=" * 65)
    
    if "--download-targets" in sys.argv:
        print("\nChecking and downloading verified direct WLASL target videos...")
        targets = ["school", "eat", "drink", "help", "want", "book", "computer", "hello", "good", "day"]
        res = collect_missing_target_signs(targets)
        for gloss, status in res.items():
            print(f"  [{gloss.upper():<10s}]: {status}")
            
    print("\nScanning raw videos, decodability, hashes, and landmark sets...")
    manifest = build_dataset_manifest()
    
    summary = manifest.get("summary", {})
    print("\n" + "=" * 65)
    print("DATASET MANIFEST SUMMARY")
    print("=" * 65)
    print(f"  Dataset Name         : {manifest.get('dataset_name')}")
    print(f"  License              : {manifest.get('license')}")
    print(f"  Sign Language        : {manifest.get('sign_language')}")
    print(f"  Total Videos Found   : {summary.get('total_videos_present')}")
    print(f"  Decodable Videos     : {summary.get('decodable_videos')}")
    print(f"  Corrupted Videos     : {summary.get('corrupt_videos')}")
    print(f"  Unique Sign Labels   : {summary.get('unique_glosses_with_video')}")
    print(f"  Supported Signs      : {', '.join(manifest.get('supported_signs', []))}")
    print(f"  Extracted Landmarks  : {summary.get('total_landmark_files')}")
    print(f"  Manifest Path        : {MANIFEST_PATH}")
    print("=" * 65)

if __name__ == "__main__":
    main()
