"""On-screen HUD for the drowsiness detection feed."""

from __future__ import annotations

import cv2
import numpy as np

import config
from detector.drowsiness_engine import DrowsinessLevel, DrowsinessState
from detector.metrics import LEFT_EYE, RIGHT_EYE, MOUTH


def _level_color(level: DrowsinessLevel) -> tuple[int, int, int]:
    if level == DrowsinessLevel.CRITICAL:
        return config.COLOR_DANGER
    if level == DrowsinessLevel.DROWSY:
        return config.COLOR_WARNING
    return config.COLOR_OK


def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray) -> None:
    """Draw eye and mouth contour points."""
    for indices in (LEFT_EYE, RIGHT_EYE, MOUTH):
        pts = landmarks[list(indices)].astype(np.int32)
        for pt in pts:
            cv2.circle(frame, tuple(pt), 2, (0, 255, 255), -1)


def draw_hud(frame: np.ndarray, state: DrowsinessState, fps: float) -> None:
    """Render status panel and border overlay."""
    h, w = frame.shape[:2]
    color = _level_color(state.level)

    # Border flash on drowsiness
    if state.level != DrowsinessLevel.AWAKE:
        thickness = 8 if state.level == DrowsinessLevel.CRITICAL else 4
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, thickness)

    # Semi-transparent status panel
    panel_h = 130
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if not state.face_detected:
        cv2.putText(
            frame,
            "No face detected — position yourself in frame",
            (12, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            config.COLOR_WARNING,
            2,
        )
        return

    status_text = {
        DrowsinessLevel.AWAKE: "Status: AWAKE",
        DrowsinessLevel.DROWSY: "Status: DROWSY — Stay alert!",
        DrowsinessLevel.CRITICAL: "Status: CRITICAL — Wake up!",
    }[state.level]

    cv2.putText(frame, status_text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(
        frame,
        f"EAR: {state.ear:.3f}  |  MAR: {state.mar:.3f}  |  PERCLOS: {state.perclos:.0%}",
        (12, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        config.COLOR_INFO,
        1,
    )
    cv2.putText(
        frame,
        f"Closed frames: {state.consecutive_closed}  |  FPS: {fps:.1f}",
        (12, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        config.COLOR_INFO,
        1,
    )

    flags = []
    if state.eyes_closed:
        flags.append("EYES CLOSED")
    if state.yawning:
        flags.append("YAWNING")
    if flags:
        cv2.putText(
            frame,
            " | ".join(flags),
            (12, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            config.COLOR_WARNING,
            2,
        )

    # Large center warning for critical state
    if state.level == DrowsinessLevel.CRITICAL:
        text = "WAKE UP!"
        scale = 1.8
        thickness = 4
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        tx, ty = (w - tw) // 2, (h + th) // 2
        cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
