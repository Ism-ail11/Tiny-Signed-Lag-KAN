"""Optional MediaPipe extraction for a new, isolated sign video."""

from pathlib import Path
import time

import numpy as np

from .geometry import FACE_IDS, MOUTH_IDS, Landmarks, POSE_IDS


def extract_video(path, stride=2, max_side=448, include_pose=True):
    import cv2
    import mediapipe as mp

    if stride < 1 or max_side < 64:
        raise ValueError("Use a positive stride and an image size of at least 64 pixels.")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Unable to decode {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
    started = time.perf_counter()
    left, right, pose, mouth, face, timestamps = [], [], [], [], [], []

    def group(landmarks, count):
        if landmarks is None:
            return np.zeros((count, 3), dtype=np.float32)
        return np.asarray([[p.x, p.y, p.z] for p in landmarks.landmark], dtype=np.float32)

    try:
        with mp.solutions.holistic.Holistic(model_complexity=0, smooth_landmarks=True,
                                            min_detection_confidence=0.45,
                                            min_tracking_confidence=0.45) as tracker:
            frame_index = 0
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                if frame_index % stride == 0:
                    height, width = bgr.shape[:2]
                    ratio = min(max_side / max(height, width), 1.0)
                    if ratio < 1:
                        bgr = cv2.resize(bgr, (round(width * ratio), round(height * ratio)),
                                         interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    result = tracker.process(rgb)
                    left.append(group(result.left_hand_landmarks, 21))
                    right.append(group(result.right_hand_landmarks, 21))
                    if include_pose:
                        pose.append(group(result.pose_landmarks, 33)[list(POSE_IDS)])
                        mesh = group(result.face_landmarks, 468)
                        mouth.append(mesh[list(MOUTH_IDS)])
                        face.append(mesh[list(FACE_IDS)])
                    timestamps.append(frame_index / fps)
                frame_index += 1
    finally:
        capture.release()
    if not timestamps:
        raise ValueError("No video frames were decoded.")
    return Landmarks(
        np.stack(left), np.stack(right), np.stack(pose) if pose else None,
        np.stack(mouth) if mouth else None, np.stack(face) if face else None,
    ), np.asarray(timestamps), time.perf_counter() - started


def load_landmark_npz(path, include_pose=True):
    with np.load(path, allow_pickle=False) as bundle:
        return Landmarks(bundle["left"], bundle["right"],
                         bundle["pose"] if include_pose and "pose" in bundle else None,
                         bundle["mouth"] if include_pose and "mouth" in bundle else None,
                         bundle["face"] if include_pose and "face" in bundle else None)
