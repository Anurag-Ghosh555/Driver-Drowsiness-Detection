"""Driver drowsiness detection — real-time webcam monitor."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

import config
from detector import (
    AlertManager,
    DrowsinessEngine,
    DrowsinessLevel,
    FaceDetector,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)
from ui.hud import draw_hud, draw_landmarks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time driver drowsiness detection")
    parser.add_argument(
        "--camera",
        type=int,
        default=config.CAMERA_INDEX,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=config.FRAME_WIDTH,
        help="Capture frame width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=config.FRAME_HEIGHT,
        help="Capture frame height",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Hide facial landmark dots",
    )
    return parser.parse_args()


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        print(f"Error: Could not open camera {index}. Check that a webcam is connected.")
        sys.exit(1)
    return cap


def main() -> None:
    args = parse_args()
    cap = open_camera(args.camera, args.width, args.height)
    face_detector = FaceDetector()
    engine = DrowsinessEngine()
    alerts = AlertManager()

    print("Driver Drowsiness Detection started.")
    print("Press 'q' to quit, 'r' to reset counters.")

    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: Failed to read frame from camera.")
                break

            # Mirror for natural self-view
            frame = cv2.flip(frame, 1)

            landmarks = face_detector.process(frame)
            if landmarks is not None:
                ear = eye_aspect_ratio(landmarks)
                mar = mouth_aspect_ratio(landmarks)
                state = engine.update(face_detected=True, ear=ear, mar=mar)
                if not args.no_landmarks:
                    draw_landmarks(frame, landmarks)
            else:
                state = engine.update(face_detected=False)

            if state.level in (DrowsinessLevel.DROWSY, DrowsinessLevel.CRITICAL):
                alerts.trigger(state.level)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / (now - prev_time) if now > prev_time else fps
            prev_time = now

            draw_hud(frame, state, fps)
            cv2.imshow("Driver Drowsiness Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                engine.reset()
                print("Counters reset.")

    finally:
        cap.release()
        face_detector.close()
        cv2.destroyAllWindows()
        print("Stopped.")


if __name__ == "__main__":
    main()
