"""
SignAI Landmark & Motion Quality Audit
======================================
Implements Phase E quality checks:
- Decodability and sequence completeness
- Handedness consistency (left vs right dominance)
- Frame dropout / occlusion rate
- Anatomical joint limit compliance (implausible spikes / inversions)
- Temporal consistency and monotonicity of timestamps
Generates:
  dataset/landmark_quality_report.json
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

# Reconfigure stdout for Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANDMARKS_DIR = PROJECT_ROOT / "dataset" / "WLASL" / "landmarks"
REPORT_PATH = PROJECT_ROOT / "dataset" / "landmark_quality_report.json"


def audit_single_sequence(file_path: Path) -> dict:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return {
            "file": file_path.name,
            "status": "corrupt_json",
            "error": str(e),
            "pass": False
        }

    # Support either top-level list of frames or dict with "frames"
    frames = data if isinstance(data, list) else data.get("frames", [])
    if not frames:
        return {
            "file": file_path.name,
            "status": "empty_sequence",
            "pass": False,
            "frame_count": 0
        }

    total_frames = len(frames)
    left_hand_detections = 0
    right_hand_detections = 0
    pose_detections = 0
    implausible_angles = 0
    timestamps = []

    for i, frame in enumerate(frames):
        ts = frame.get("timestamp_ms", i * 33.33)
        timestamps.append(ts)

        # Hands check: modern schema
        if frame.get("has_left_hand"):
            left_hand_detections += 1
        if frame.get("has_right_hand"):
            right_hand_detections += 1

        # Legacy hands check
        hands = frame.get("hands", [])
        if isinstance(hands, list):
            for h in hands:
                if isinstance(h, dict):
                    label = h.get("label", "").lower()
                    if "left" in label:
                        left_hand_detections += 1
                    elif "right" in label:
                        right_hand_detections += 1
                elif isinstance(h, str):
                    if "left" in h.lower():
                        left_hand_detections += 1
                    elif "right" in h.lower():
                        right_hand_detections += 1

        # Pose check
        if frame.get("has_pose"):
            pose_detections += 1
        else:
            pose = frame.get("pose", {})
            if pose and len(pose) >= 6:
                pose_detections += 1

        # Retargeting & angle plausibility check
        retargeting = frame.get("retargeting", {})
        if retargeting:
            for arm_key in ("left_arm", "right_arm"):
                arm = retargeting.get(arm_key, {})
                for k, v in arm.items():
                    if isinstance(v, (int, float)):
                        if math.isnan(v) or math.isinf(v) or abs(v) > 3.5:
                            implausible_angles += 1

        angles = frame.get("joint_angles", {})
        for k, v in angles.items():
            if isinstance(v, (int, float)):
                if math.isnan(v) or math.isinf(v) or abs(v) > math.pi + 0.1:
                    implausible_angles += 1

    # Check timestamp monotonicity
    is_monotonic = all(x <= y for x, y in zip(timestamps, timestamps[1:]))

    # Handedness determination
    if right_hand_detections > left_hand_detections * 2:
        dominant_hand = "right"
    elif left_hand_detections > right_hand_detections * 2:
        dominant_hand = "left"
    elif left_hand_detections > 0 and right_hand_detections > 0:
        dominant_hand = "two-handed"
    else:
        dominant_hand = "unclear"

    pass_quality = (
        total_frames >= 10 and
        pose_detections >= total_frames * 0.5 and
        implausible_angles == 0 and
        is_monotonic
    )

    return {
        "file": file_path.name,
        "frame_count": total_frames,
        "duration_sec": round((timestamps[-1] - timestamps[0]) / 1000.0, 2) if timestamps else 0.0,
        "pose_detection_rate": round(pose_detections / total_frames, 3),
        "left_hand_rate": round(left_hand_detections / total_frames, 3),
        "right_hand_rate": round(right_hand_detections / total_frames, 3),
        "dominant_hand": dominant_hand,
        "timestamps_monotonic": is_monotonic,
        "implausible_angles_count": implausible_angles,
        "pass": pass_quality
    }


def run_landmark_audit():
    landmark_files = sorted(list(LANDMARKS_DIR.glob("*.json")))
    print(f"Auditing {len(landmark_files)} landmark files in {LANDMARKS_DIR}...")

    results = []
    passed = 0
    failed = 0

    for lf in landmark_files:
        res = audit_single_sequence(lf)
        results.append(res)
        if res.get("pass", False):
            passed += 1
        else:
            failed += 1

    report = {
        "metadata": {
            "total_files_audited": len(landmark_files),
            "passed_quality_checks": passed,
            "flagged_or_low_quality": failed,
            "pass_rate_percent": round((passed / len(landmark_files) * 100), 1) if landmark_files else 0.0
        },
        "details": results
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Audit completed: {REPORT_PATH}")
    print(f"Passed: {passed}/{len(landmark_files)} ({report['metadata']['pass_rate_percent']}%)")
    if failed > 0:
        print(f"Flagged sequences: {[r['file'] for r in results if not r.get('pass')]}")


if __name__ == "__main__":
    run_landmark_audit()
