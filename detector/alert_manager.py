"""Audio and visual alert management."""

from __future__ import annotations

import sys
import threading
import time

import config
from detector.drowsiness_engine import DrowsinessLevel


class AlertManager:
    """Plays audio alerts with cooldown to avoid spam."""

    def __init__(self) -> None:
        self._last_alert_time = 0.0
        self._lock = threading.Lock()

    def trigger(self, level: DrowsinessLevel) -> None:
        if level == DrowsinessLevel.AWAKE:
            return

        now = time.monotonic()
        with self._lock:
            if now - self._last_alert_time < config.ALERT_COOLDOWN_SEC:
                return
            self._last_alert_time = now

        threading.Thread(target=self._play, args=(level,), daemon=True).start()

    @staticmethod
    def _play(level: DrowsinessLevel) -> None:
        if sys.platform == "win32":
            import winsound

            if level == DrowsinessLevel.CRITICAL:
                for _ in range(3):
                    winsound.Beep(1200, 300)
                    time.sleep(0.1)
            else:
                winsound.Beep(800, 400)
        else:
            # Fallback: terminal bell
            print("\a", end="", flush=True)
