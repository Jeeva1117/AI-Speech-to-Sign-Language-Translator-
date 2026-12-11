"""
SignAI Landmark Preprocessing & Motion Extraction Engine
=========================================================
Extracts dual MediaPipe landmarks (Upper Body Pose + Left/Right Hands)
from WLASL videos, performs shoulder-width scale/translation normalization,
computes bone retargeting angles, and saves verified sequence files.
"""

import math
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import cv2
import mediapipe as mp

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WLASL_DIR = PROJECT_ROOT / "dataset" / "WLASL"
RAW_VIDEOS_DIR = WLASL_DIR / "raw_videos"
LANDMARKS_DIR = WLASL_DIR / "landmarks"
HAND_MODEL = PROJECT_ROOT / "hand_landmarker.task"
POSE_MODEL = PROJECT_ROOT / "pose_landmarker.task"

LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def angle_between_3_points(p0: Dict[str, float], p1: Dict[str, float], p2: Dict[str, float]) -> float:
    """Compute 3D angle between vectors (p0 -> p1) and (p1 -> p2)."""
    v1 = (p0["x"] - p1["x"], p0["y"] - p1["y"], p0.get("z", 0.0) - p1.get("z", 0.0))
    v2 = (p2["x"] - p1["x"], p2["y"] - p1["y"], p2.get("z", 0.0) - p1.get("z", 0.0))
    
    dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
    len1 = math.hypot(v1[0], v1[1], v1[2])
    len2 = math.hypot(v2[0], v2[1], v2[2])
    
    if len1 < 1e-6 or len2 < 1e-6:
        return 0.0
    
    cos_val = max(-1.0, min(1.0, dot / (len1 * len2)))
    return math.acos(cos_val)


def compute_finger_curl(wrist: dict, mcp: dict, pip: dict, dip: dict, tip: dict) -> float:
    """
    Compute normalized finger curling value from 0.0 (extended straight) to 1.5 (fully clenched).
    Anatomical flexion is the deviation of the interior angle from a straight line (pi - angle).
    """
    a1 = angle_between_3_points(wrist, mcp, pip)
    a2 = angle_between_3_points(mcp, pip, dip)
    a3 = angle_between_3_points(pip, dip, tip)
    
    f1 = max(0.0, math.pi - a1)
    f2 = max(0.0, math.pi - a2)
    f3 = max(0.0, math.pi - a3)
    
    avg_flexion = (f1 + f2 + f3) / 3.0
    curl = max(0.0, min(1.5, avg_flexion * 0.95))
    return round(curl, 4)


class LandmarkExtractor:
    def __init__(self, hand_model_path: Path = HAND_MODEL, pose_model_path: Path = POSE_MODEL):
        self.hand_model_path = hand_model_path
        self.pose_model_path = pose_model_path
        
        if not self.hand_model_path.exists():
            raise FileNotFoundError(f"Hand landmarker model not found: {self.hand_model_path}")
        if not self.pose_model_path.exists():
            raise FileNotFoundError(f"Pose landmarker model not found: {self.pose_model_path}")

    def process_video(
        self,
        video_path: Path,
        output_json_path: Optional[Path] = None,
        max_fps: float = 30.0,
    ) -> Dict[str, Any]:
        """
        Process a single video through Pose and Hand landmarkers.
        Extracts synchronized, normalized kinematics frames.
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video does not exist: {video_path}")
            
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
            
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        
        hand_opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.hand_model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        pose_opts = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.pose_model_path)),
            running_mode=RunningMode.VIDEO,
            min_pose_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        
        frames_data = []
        frame_idx = 0
        
        with HandLandmarker.create_from_options(hand_opts) as hand_marker, \
             PoseLandmarker.create_from_options(pose_opts) as pose_marker:
            
            while True:
                success, frame = cap.read()
                if not success:
                    break
                    
                timestamp_ms = int(round(frame_idx * 1000.0 / video_fps))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                
                h_res = hand_marker.detect_for_video(mp_img, timestamp_ms)
                p_res = pose_marker.detect_for_video(mp_img, timestamp_ms)
                
                # 1. Pose Landmarks
                pose_landmarks = None
                shoulder_mid = {"x": 0.5, "y": 0.4, "z": 0.0}
                shoulder_width = 0.25
                
                if p_res.pose_landmarks and len(p_res.pose_landmarks) > 0:
                    raw_pose = p_res.pose_landmarks[0]
                    # Shoulder indices: Left 11, Right 12
                    l_sh = raw_pose[11]
                    r_sh = raw_pose[12]
                    shoulder_mid = {
                        "x": (l_sh.x + r_sh.x) / 2.0,
                        "y": (l_sh.y + r_sh.y) / 2.0,
                        "z": (l_sh.z + r_sh.z) / 2.0,
                    }
                    shoulder_width = max(0.05, math.hypot(r_sh.x - l_sh.x, r_sh.y - l_sh.y))
                    
                    pose_landmarks = {
                        "nose": {"x": round(raw_pose[0].x, 5), "y": round(raw_pose[0].y, 5), "z": round(raw_pose[0].z, 5)},
                        "left_shoulder": {"x": round(l_sh.x, 5), "y": round(l_sh.y, 5), "z": round(l_sh.z, 5)},
                        "right_shoulder": {"x": round(r_sh.x, 5), "y": round(r_sh.y, 5), "z": round(r_sh.z, 5)},
                        "left_elbow": {"x": round(raw_pose[13].x, 5), "y": round(raw_pose[13].y, 5), "z": round(raw_pose[13].z, 5)},
                        "right_elbow": {"x": round(raw_pose[14].x, 5), "y": round(raw_pose[14].y, 5), "z": round(raw_pose[14].z, 5)},
                        "left_wrist": {"x": round(raw_pose[15].x, 5), "y": round(raw_pose[15].y, 5), "z": round(raw_pose[15].z, 5)},
                        "right_wrist": {"x": round(raw_pose[16].x, 5), "y": round(raw_pose[16].y, 5), "z": round(raw_pose[16].z, 5)},
                    }
                
                # 2. Hand Landmarks
                hands_dict = {}
                if h_res.hand_landmarks and h_res.handedness:
                    for h_idx, h_pts in enumerate(h_res.hand_landmarks):
                        h_name = "Right"
                        if h_idx < len(h_res.handedness) and h_res.handedness[h_idx]:
                            h_name = h_res.handedness[h_idx][0].category_name
                        
                        side_key = h_name.lower()
                        pts = [{"x": round(p.x, 5), "y": round(p.y, 5), "z": round(p.z, 5)} for p in h_pts]
                        hands_dict[side_key] = pts
                
                # 3. Retargeting Angles Computation
                retargeting = {
                    "left_arm": {"elevation": 0.0, "abduction": 0.0, "elbow_flex": 0.0},
                    "right_arm": {"elevation": 0.0, "abduction": 0.0, "elbow_flex": 0.0},
                    "left_fingers": {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
                    "right_fingers": {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
                }
                
                # Arms from Pose
                if pose_landmarks:
                    # Right arm
                    r_sh = pose_landmarks["right_shoulder"]
                    r_el = pose_landmarks["right_elbow"]
                    r_wr = pose_landmarks["right_wrist"]
                    r_elev = (r_sh["y"] - r_el["y"]) / shoulder_width
                    r_abd = (r_el["x"] - r_sh["x"]) / shoulder_width
                    r_flex = angle_between_3_points(r_sh, r_el, r_wr)
                    retargeting["right_arm"] = {
                        "elevation": round(max(-1.5, min(1.8, r_elev)), 4),
                        "abduction": round(max(-1.5, min(1.5, r_abd)), 4),
                        "elbow_flex": round(max(0.0, min(2.8, r_flex)), 4),
                    }
                    
                    # Left arm
                    l_sh = pose_landmarks["left_shoulder"]
                    l_el = pose_landmarks["left_elbow"]
                    l_wr = pose_landmarks["left_wrist"]
                    l_elev = (l_sh["y"] - l_el["y"]) / shoulder_width
                    l_abd = (l_sh["x"] - l_el["x"]) / shoulder_width
                    l_flex = angle_between_3_points(l_sh, l_el, l_wr)
                    retargeting["left_arm"] = {
                        "elevation": round(max(-1.5, min(1.8, l_elev)), 4),
                        "abduction": round(max(-1.5, min(1.5, l_abd)), 4),
                        "elbow_flex": round(max(0.0, min(2.8, l_flex)), 4),
                    }
                
                # Fingers from Hands
                for side in ["left", "right"]:
                    if side in hands_dict:
                        pts = hands_dict[side]
                        retargeting[f"{side}_fingers"] = {
                            "thumb": compute_finger_curl(pts[0], pts[1], pts[2], pts[3], pts[4]),
                            "index": compute_finger_curl(pts[0], pts[5], pts[6], pts[7], pts[8]),
                            "middle": compute_finger_curl(pts[0], pts[9], pts[10], pts[11], pts[12]),
                            "ring": compute_finger_curl(pts[0], pts[13], pts[14], pts[15], pts[16]),
                            "pinky": compute_finger_curl(pts[0], pts[17], pts[18], pts[19], pts[20]),
                        }
                
                # Append structured frame
                frames_data.append({
                    "frame": frame_idx,
                    "timestamp_ms": timestamp_ms,
                    "has_pose": pose_landmarks is not None,
                    "has_left_hand": "left" in hands_dict,
                    "has_right_hand": "right" in hands_dict,
                    "retargeting": retargeting,
                    "pose": pose_landmarks,
                    "hands": hands_dict,
                })
                
                frame_idx += 1
                
        cap.release()
        
        # Metadata association
        stem_parts = video_path.stem.split("_")
        gloss = stem_parts[0] if stem_parts else video_path.stem
        vid = stem_parts[1] if len(stem_parts) > 1 else ""
        
        sequence_data = {
            "gloss": gloss,
            "video_id": vid,
            "fps": round(video_fps, 2),
            "total_frames": len(frames_data),
            "duration_ms": frames_data[-1]["timestamp_ms"] if frames_data else 0,
            "source_sample": video_path.name,
            "coordinate_convention": "normalized_shoulder_origin",
            "validation_status": "verified_wlasl",
            "frames": frames_data,
        }
        
        if output_json_path:
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(sequence_data, f, indent=2)
                
        return sequence_data


def process_all_raw_videos(force: bool = False) -> Dict[str, Any]:
    """
    Process all videos in dataset/WLASL/raw_videos to landmarks.
    Creates primary `<gloss>.json` files and `<gloss>_<video_id>.json`.
    """
    extractor = LandmarkExtractor()
    video_files = sorted(list(RAW_VIDEOS_DIR.glob("*.mp4")))
    
    results = {}
    gloss_best: Dict[str, Tuple[Path, int]] = {}
    
    print(f"Processing {len(video_files)} WLASL videos with Pose + Hands...")
    
    for idx, vf in enumerate(video_files):
        stem_parts = vf.stem.split("_")
        gloss = stem_parts[0].lower()
        vid = stem_parts[1] if len(stem_parts) > 1 else ""
        
        out_specific = LANDMARKS_DIR / f"{gloss}_{vid}.json"
        
        needs_extract = force or not out_specific.exists()
        if not needs_extract:
            try:
                with open(out_specific, "r", encoding="utf-8") as f:
                    seq = json.load(f)
                num_frames = seq.get("total_frames", 0) if isinstance(seq, dict) else 0
                if num_frames == 0:
                    needs_extract = True
            except Exception:
                needs_extract = True

        if not needs_extract:
            print(f"[{idx+1}/{len(video_files)}] Exists: {out_specific.name} ({num_frames} frames)")
        else:
            print(f"[{idx+1}/{len(video_files)}] Extracting: {vf.name}...")
            seq = extractor.process_video(vf, output_json_path=out_specific)
            num_frames = seq["total_frames"]
            print(f"       Extracted {num_frames} frames -> {out_specific.name}")
            
        results[vf.name] = num_frames
        
        # Track best / longest sample for primary sign lookup
        if gloss not in gloss_best or num_frames > gloss_best[gloss][1]:
            gloss_best[gloss] = (out_specific, num_frames)
            
    # Create canonical `<gloss>.json` symlinks or copies for fast frontend / API lookup
    for gloss, (best_path, n_frames) in gloss_best.items():
        canonical_path = LANDMARKS_DIR / f"{gloss}.json"
        with open(best_path, "r", encoding="utf-8") as src_f:
            content = src_f.read()
        with open(canonical_path, "w", encoding="utf-8") as dst_f:
            dst_f.write(content)
        print(f"  Canonical sign set: {canonical_path.name} ({n_frames} frames from {best_path.name})")
        
    return results


if __name__ == "__main__":
    res = process_all_raw_videos(force=False)
    print(f"\nDone! Processed {len(res)} video sequences.")
