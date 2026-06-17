"""MediaPipe Face Landmarker wrapper (Tasks API)."""

from __future__ import annotations

import time

import cv2
import numpy as np
from mediapipe.tasks.python.core import base_options as base_options_lib
from mediapipe.tasks.python.vision import face_landmarker
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_lib

import config
from detector.model_utils import ensure_model


class FaceDetector:
    """Detects facial landmarks using MediaPipe Face Landmarker."""

    def __init__(self) -> None:
        model_path = ensure_model()
        options = face_landmarker.FaceLandmarkerOptions(
            base_options=base_options_lib.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode_lib.VisionTaskRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_face_presence_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = face_landmarker.FaceLandmarker.create_from_options(options)
        self._start_time = time.perf_counter()

    def process(self, frame: np.ndarray) -> np.ndarray | None:
        """Return (N, 2) pixel coordinates or None if no face detected."""
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.perf_counter() - self._start_time) * 1000)
        result = self._landmarker.detect_for_video(mp_img, timestamp_ms)
        if not result.face_landmarks:
            return None

        h, w = frame.shape[:2]
        landmarks = result.face_landmarks[0]
        return np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float32)

    def close(self) -> None:
        self._landmarker.close()
