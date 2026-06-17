"""Drowsiness state tracking and severity classification."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import config


class DrowsinessLevel(str, Enum):
    AWAKE = "AWAKE"
    DROWSY = "DROWSY"
    CRITICAL = "CRITICAL"


@dataclass
class DrowsinessState:
    level: DrowsinessLevel
    ear: float
    mar: float
    perclos: float
    consecutive_closed: int
    eyes_closed: bool
    yawning: bool
    face_detected: bool


class DrowsinessEngine:
    """Tracks eye closure history and classifies drowsiness severity."""

    def __init__(self) -> None:
        self._closed_history: deque[bool] = deque(maxlen=config.PERCLOS_WINDOW)
        self._consecutive_closed = 0
        self._yawn_frames = 0

    def update(
        self,
        *,
        face_detected: bool,
        ear: float = 0.0,
        mar: float = 0.0,
    ) -> DrowsinessState:
        if not face_detected:
            self._consecutive_closed = 0
            return DrowsinessState(
                level=DrowsinessLevel.AWAKE,
                ear=ear,
                mar=mar,
                perclos=0.0,
                consecutive_closed=0,
                eyes_closed=False,
                yawning=False,
                face_detected=False,
            )

        eyes_closed = ear < config.EAR_THRESHOLD
        yawning = mar > config.MAR_THRESHOLD

        if eyes_closed:
            self._consecutive_closed += 1
        else:
            self._consecutive_closed = 0

        if yawning:
            self._yawn_frames += 1
        else:
            self._yawn_frames = max(0, self._yawn_frames - 1)

        self._closed_history.append(eyes_closed)
        perclos = (
            sum(self._closed_history) / len(self._closed_history)
            if self._closed_history
            else 0.0
        )

        level = self._classify(self._consecutive_closed, perclos, self._yawn_frames)

        return DrowsinessState(
            level=level,
            ear=ear,
            mar=mar,
            perclos=perclos,
            consecutive_closed=self._consecutive_closed,
            eyes_closed=eyes_closed,
            yawning=yawning,
            face_detected=True,
        )

    @staticmethod
    def _classify(consecutive_closed: int, perclos: float, yawn_frames: int) -> DrowsinessLevel:
        if consecutive_closed >= config.CRITICAL_FRAME_THRESHOLD:
            return DrowsinessLevel.CRITICAL

        if (
            consecutive_closed >= config.DROWSY_FRAME_THRESHOLD
            or perclos >= config.PERCLOS_THRESHOLD
            or yawn_frames >= 15
        ):
            return DrowsinessLevel.DROWSY

        return DrowsinessLevel.AWAKE

    def reset(self) -> None:
        self._closed_history.clear()
        self._consecutive_closed = 0
        self._yawn_frames = 0
