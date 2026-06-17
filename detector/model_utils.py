"""Download and locate the MediaPipe face landmarker model."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def ensure_model() -> Path:
    """Return path to the landmarker model, downloading it on first use."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading face landmarker model (~3.6 MB) to {MODEL_PATH} ...")

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        if MODEL_PATH.exists():
            MODEL_PATH.unlink(missing_ok=True)
        print(
            "\nFailed to download the model automatically.\n"
            f"Download it manually from:\n  {MODEL_URL}\n"
            f"Save it as:\n  {MODEL_PATH}\n",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    print("Model download complete.")
    return MODEL_PATH
