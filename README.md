# Driver Drowsiness Detection

Real-time driver sleep/drowsiness detection using a webcam, facial landmark analysis, and audio-visual alerts.

## How it works

The system uses **MediaPipe Face Mesh** to track 468 facial landmarks from a live camera feed and computes:

| Metric | Purpose |
|--------|---------|
| **EAR** (Eye Aspect Ratio) | Detects eye closure — drops when eyelids close |
| **MAR** (Mouth Aspect Ratio) | Detects yawning — rises when mouth opens wide |
| **PERCLOS** | Percentage of recent frames with closed eyes (industry-standard drowsiness indicator) |

Drowsiness is classified into three levels:

- **AWAKE** — normal driving state
- **DROWSY** — prolonged eye closure, high PERCLOS, or sustained yawning
- **CRITICAL** — eyes closed for ~1.5+ seconds; triggers urgent alarm

## Requirements

- Python 3.9+
- Webcam
- Windows, macOS, or Linux

## Setup

```bash
cd "Driver Drowsiness detection"
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

On first run, the app automatically downloads the MediaPipe face landmarker model (~3.6 MB) into `models/`. If the download fails, grab it manually from [Google's model bucket](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) and save it as `models/face_landmarker.task`.

## Run

```bash
python main.py
```

### Options

```
--camera 0        Webcam index (default: 0)
--width 640       Frame width
--height 480      Frame height
--no-landmarks    Hide landmark dots on face
```

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Reset drowsiness counters |

## Tuning

Edit `config.py` to adjust sensitivity:

```python
EAR_THRESHOLD = 0.21          # Lower = more sensitive to eye closure
CONSECUTIVE_CLOSED_FRAMES = 20  # Frames before DROWSY alert (~0.7 s)
CRITICAL_FRAME_THRESHOLD = 45   # Frames before CRITICAL alert (~1.5 s)
PERCLOS_THRESHOLD = 0.35        # 35% closed-eye ratio triggers DROWSY
MAR_THRESHOLD = 0.65            # Yawn detection sensitivity
```

## Project structure

```
├── main.py                  Entry point
├── config.py                Thresholds and settings
├── requirements.txt
├── detector/
│   ├── face_detector.py     MediaPipe face mesh wrapper
│   ├── metrics.py           EAR / MAR calculations
│   ├── drowsiness_engine.py State tracking and classification
│   └── alert_manager.py     Audio alerts (Windows beep)
└── ui/
    └── hud.py               On-screen status overlay
```

## Tips for best results

1. Position the camera to clearly capture your face (dashboard mount or laptop webcam).
2. Ensure adequate lighting — low light reduces landmark accuracy.
3. Calibrate `EAR_THRESHOLD` for your face by watching the EAR value while blinking normally.
4. Avoid sunglasses or heavy obstructions over the eyes.

## Limitations

This is a research/demo prototype. It should **not** be relied on as the sole safety mechanism in a vehicle. For production use, consider additional sensors (steering behavior, lane departure, heart rate) and rigorous validation.
