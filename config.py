"""Configuration for the drowsiness detection system."""

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Eye Aspect Ratio (EAR) — below this threshold the eye is considered closed
EAR_THRESHOLD = 0.21

# Mouth Aspect Ratio (MAR) — above this threshold a yawn is detected
MAR_THRESHOLD = 0.65

# Consecutive frames with closed eyes before triggering drowsiness alert
CONSECUTIVE_CLOSED_FRAMES = 20  # ~0.7 s at 30 fps

# PERCLOS-style metric: fraction of recent frames with closed eyes
PERCLOS_WINDOW = 60  # frames (~2 s at 30 fps)
PERCLOS_THRESHOLD = 0.35  # 35 % of recent frames with eyes closed

# Alert cooldown in seconds (avoid spamming alerts)
ALERT_COOLDOWN_SEC = 3.0

# Drowsiness severity levels based on consecutive closed frames
DROWSY_FRAME_THRESHOLD = 20
CRITICAL_FRAME_THRESHOLD = 45  # ~1.5 s at 30 fps

# MediaPipe face mesh detection confidence
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# UI colors (BGR)
COLOR_OK = (0, 200, 0)
COLOR_WARNING = (0, 165, 255)
COLOR_DANGER = (0, 0, 255)
COLOR_INFO = (255, 255, 255)
