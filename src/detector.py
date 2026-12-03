"""
Face detection and feature extraction using MediaPipe Tasks (FaceLandmarker).

Migrated from the deprecated mp.solutions.face_mesh API to the Tasks API,
which is the only supported path on MediaPipe >= 0.10.30 / Python 3.13.

Preserves the detection dict contract:
    {"face_detected", "ear", "mar", "head_pose", "landmarks"}
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List
from loguru import logger

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _TASKS_AVAILABLE = True
    _TASKS_IMPORT_ERROR = None
except Exception as e:  # pragma: no cover
    mp = None
    mp_python = None
    mp_vision = None
    _TASKS_AVAILABLE = False
    _TASKS_IMPORT_ERROR = e
    logger.warning(f"MediaPipe Tasks not available: {e}. Detector will run in fallback mode.")


_DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


@dataclass
class FaceLandmarks:
    """Container for detected face landmarks."""
    left_eye: List = field(default_factory=list)
    right_eye: List = field(default_factory=list)
    mouth: List = field(default_factory=list)
    head_pose: Dict[str, float] = field(default_factory=dict)
    face_detected: bool = False


class DrowsinessDetector:
    """
    Detects facial landmarks and computes drowsiness indicators.

    Uses MediaPipe Tasks FaceLandmarker (478 landmarks).
    If the model or Tasks API is missing, returns neutral detections
    (face_detected=False) instead of raising.
    """

    # Same canonical indices as the legacy FaceMesh — they still apply to Tasks output
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    MOUTH_INDICES = [61, 291, 13, 14]

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.available = _TASKS_AVAILABLE
        self.landmarker = None
        self.model_path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH

        if not self.available:
            logger.info(
                f"DrowsinessDetector running in FALLBACK mode "
                f"(MediaPipe Tasks unavailable: {_TASKS_IMPORT_ERROR})"
            )
            return

        if not self.model_path.exists():
            logger.error(
                f"FaceLandmarker model not found at {self.model_path}. "
                f"Download it with:\n"
                f'  Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/'
                f'face_landmarker/face_landmarker/float16/latest/face_landmarker.task" '
                f'-OutFile "{self.model_path}"'
            )
            self.available = False
            return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            logger.info("DrowsinessDetector initialized (MediaPipe Tasks FaceLandmarker active)")
        except Exception as e:  # pragma: no cover
            logger.error(f"FaceLandmarker init failed: {e}. Falling back to no-op detector.")
            self.available = False
            self.landmarker = None

    # ---------------- Internal math (unchanged) ----------------

    def _compute_ear(self, eye_points: List) -> float:
        if len(eye_points) != 6:
            return 1.0
        v1 = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[5]))
        v2 = np.linalg.norm(np.array(eye_points[2]) - np.array(eye_points[4]))
        h = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[3]))
        if h == 0:
            return 1.0
        return float((v1 + v2) / (2.0 * h))

    def _compute_mar(self, mouth_points: List) -> float:
        if len(mouth_points) != 4:
            return 0.0
        v = np.linalg.norm(np.array(mouth_points[2]) - np.array(mouth_points[3]))
        h = np.linalg.norm(np.array(mouth_points[0]) - np.array(mouth_points[1]))
        if h == 0:
            return 0.0
        return float(v / h)

    def _estimate_head_pose(self, landmarks, image_shape) -> Dict[str, float]:
        h, w = image_shape[:2]
        nose_tip = landmarks[1]
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        chin = landmarks[199]

        nose_x = nose_tip.x * w
        left_eye_x = left_eye.x * w
        right_eye_x = right_eye.x * w
        nose_y = nose_tip.y * h
        chin_y = chin.y * h

        eye_center_x = (left_eye_x + right_eye_x) / 2
        face_width = abs(right_eye_x - left_eye_x) + 1e-6
        yaw = (nose_x - eye_center_x) / face_width

        eye_y = (left_eye.y + right_eye.y) / 2 * h
        face_height = abs(chin_y - eye_y) + 1e-6
        pitch = (nose_y - eye_y) / face_height

        return {"pitch": float(pitch), "yaw": float(yaw), "roll": 0.0}

    # ---------------- Public API ----------------

    def _neutral_detection(self) -> Dict[str, Any]:
        return {
            "face_detected": False,
            "ear": 1.0,
            "mar": 0.0,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
            "landmarks": None,
        }

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Process a single frame. Never raises; returns neutral dict on failure."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._neutral_detection()

        if not self.available or self.landmarker is None:
            return self._neutral_detection()

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect(mp_image)
        except Exception as e:
            logger.warning(f"FaceLandmarker.detect() failed: {e}. Returning neutral detection.")
            return self._neutral_detection()

        if not result or not result.face_landmarks:
            return self._neutral_detection()

        try:
            landmarks = result.face_landmarks[0]  # first face
            h, w = frame.shape[:2]

            left_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in self.LEFT_EYE_INDICES]
            right_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in self.RIGHT_EYE_INDICES]
            mouth = [(landmarks[i].x * w, landmarks[i].y * h) for i in self.MOUTH_INDICES]

            left_ear = self._compute_ear(left_eye)
            right_ear = self._compute_ear(right_eye)

            return {
                "face_detected": True,
                "ear": (left_ear + right_ear) / 2.0,
                "mar": self._compute_mar(mouth),
                "head_pose": self._estimate_head_pose(landmarks, frame.shape),
                "landmarks": landmarks,
            }
        except Exception as e:
            logger.warning(f"Landmark extraction failed: {e}. Returning neutral detection.")
            return self._neutral_detection()

    def close(self):
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None
        logger.info("DrowsinessDetector closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()