import cv2
import json
import mediapipe as mp
from pathlib import Path

VIDEO_PATH = Path("dataset/WLASL/raw_videos/hello_27173.mp4")
OUTPUT_PATH = Path("dataset/WLASL/landmarks/hello_27173.json")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
)

if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

results_data = []
frame_index = 0
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, frame = cap.read()

        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        timestamp_ms = round(frame_index * 1000 / fps)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        hands = []

        for hand_index, hand_landmarks in enumerate(
            result.hand_landmarks
        ):
            points = [
                {
                    "x": round(point.x, 6),
                    "y": round(point.y, 6),
                    "z": round(point.z, 6),
                }
                for point in hand_landmarks
            ]

            handedness = "Unknown"
            if result.handedness and hand_index < len(result.handedness):
                handedness = result.handedness[hand_index][0].category_name

            hands.append({
                "handedness": handedness,
                "landmarks": points,
            })

        results_data.append({
            "frame": frame_index,
            "timestamp_ms": timestamp_ms,
            "hands": hands,
        })

        frame_index += 1

cap.release()

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    json.dump(results_data, file, indent=2)

detected_frames = sum(
    1 for frame in results_data if frame["hands"]
)

print("Video processed successfully!")
print("Total frames:", len(results_data))
print("Frames with detected hands:", detected_frames)
print("Output saved to:", OUTPUT_PATH)
