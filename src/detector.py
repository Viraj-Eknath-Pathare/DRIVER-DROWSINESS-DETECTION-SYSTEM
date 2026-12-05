"""
Face detection and feature extraction using MediaPipe Tasks (FaceLandmarker).
Automatically downloads the model if it's missing (e.g., on Streamlit Cloud).
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List
from loguru import logger
import urllib.request

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _TASKS_AVAILABLE = True
except Exception as e:
    mp = None
    _TASKS_AVAILABLE = False
    logger.warning(f"MediaPipe Tasks not available: {e}")

_DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

@dataclass
class FaceLandmarks:
    left_eye: List = field(default_factory=list)
    right_eye: List = field(default_factory=list)
    mouth: List = field(default_factory=list)
    head_pose: Dict[str, float] = field(default_factory=dict)
    face_detected: bool = False

class DrowsinessDetector:
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    MOUTH_INDICES = [61, 291, 13, 14]

    def __init__(self, model_path: Optional[str | Path] = None):
        self.available = _TASKS_AVAILABLE
        self.landmarker = None
        self.model_path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH

        if not self.available:
            return

        # Check if model exists, if not, download it
        if not self.model_path.exists():
            logger.info(f"Model not found at {self.model_path}. Downloading...")
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(_MODEL_URL, self.model_path)
                logger.info("Model downloaded successfully.")
            except Exception as e:
                logger.error(f"Failed to download model: {e}")
                self.available = False
                return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            logger.info("DrowsinessDetector initialized (MediaPipe Active)")
        except Exception as e:
            logger.error(f"FaceLandmarker init failed: {e}")
            self.available = False

    def _compute_ear(self, eye_points: List) -> float:
        if len(eye_points) != 6: return 1.0
        v1 = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[5]))
        v2 = np.linalg.norm(np.array(eye_points[2]) - np.array(eye_points[4]))
        h = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[3]))
        return float((v1 + v2) / (2.0 * h)) if h != 0 else 1.0

    def _compute_mar(self, mouth_points: List) -> float:
        if len(mouth_points) != 4: return 0.0
        v = np.linalg.norm(np.array(mouth_points[2]) - np.array(mouth_points[3]))
        h = np.linalg.norm(np.array(mouth_points[0]) - np.array(mouth_points[1]))
        return float(v / h) if h != 0 else 0.0

    def _estimate_head_pose(self, landmarks, image_shape) -> Dict[str, float]:
        h, w = image_shape[:2]
        nose_tip, left_eye, right_eye, chin = landmarks[1], landmarks[33], landmarks[263], landmarks[199]
        nose_x, left_eye_x, right_eye_x = nose_tip.x * w, left_eye.x * w, right_eye.x * w
        nose_y, chin_y = nose_tip.y * h, chin.y * h
        eye_center_x = (left_eye_x + right_eye_x) / 2
        face_width = abs(right_eye_x - left_eye_x) + 1e-6
        yaw = (nose_x - eye_center_x) / face_width
        eye_y = (left_eye.y + right_eye.y) / 2 * h
        face_height = abs(chin_y - eye_y) + 1e-6
        pitch = (nose_y - eye_y) / face_height
        return {"pitch": float(pitch), "yaw": float(yaw), "roll": 0.0}

    def _neutral_detection(self) -> Dict[str, Any]:
        return {"face_detected": False, "ear": 1.0, "mar": 0.0, "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}, "landmarks": None}

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or not self.available:
            return self._neutral_detection()
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect(mp_image)
        except Exception as e:
            logger.warning(f"Detect failed: {e}")
            return self._neutral_detection()

        if not result or not result.face_landmarks:
            return self._neutral_detection()

        try:
            landmarks = result.face_landmarks[0]
            h, w = frame.shape[:2]
            left_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in self.LEFT_EYE_INDICES]
            right_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in self.RIGHT_EYE_INDICES]
            mouth = [(landmarks[i].x * w, landmarks[i].y * h) for i in self.MOUTH_INDICES]
            return {
                "face_detected": True,
                "ear": (self._compute_ear(left_eye) + self._compute_ear(right_eye)) / 2.0,
                "mar": self._compute_mar(mouth),
                "head_pose": self._estimate_head_pose(landmarks, frame.shape),
                "landmarks": landmarks,
            }
        except Exception as e:
            return self._neutral_detection()