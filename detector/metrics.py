"""Facial landmark indices and geometric metric calculations."""

from __future__ import annotations

import numpy as np

# Six landmark indices per eye for EAR (MediaPipe Face Mesh)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)

# Mouth landmarks for MAR (Mouth Aspect Ratio / yawning)
MOUTH = (61, 291, 0, 17, 78, 308)


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def aspect_ratio(landmarks: np.ndarray, indices: tuple[int, ...]) -> float:
    """Compute aspect ratio from six facial landmark points.

    Formula: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Used for both Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR).
    """
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in indices)
    vertical = _dist(p2, p6) + _dist(p3, p5)
    horizontal = _dist(p1, p4)
    if horizontal < 1e-6:
        return 0.0
    return vertical / (2.0 * horizontal)


def eye_aspect_ratio(landmarks: np.ndarray) -> float:
    """Average EAR across both eyes."""
    left = aspect_ratio(landmarks, LEFT_EYE)
    right = aspect_ratio(landmarks, RIGHT_EYE)
    return (left + right) / 2.0


def mouth_aspect_ratio(landmarks: np.ndarray) -> float:
    return aspect_ratio(landmarks, MOUTH)
