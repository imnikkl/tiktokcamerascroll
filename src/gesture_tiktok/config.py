"""Tunable thresholds, cooldowns, and gesture-to-key mapping."""

SWIPE_MIN_DY_NORMALIZED = 0.15
SWIPE_MAX_DURATION_MS = 400
SWIPE_HISTORY_GAP_MS = 500

FIST_HOLD_MS = 800

ACTION_COOLDOWN_MS = 600
LIKE_COOLDOWN_MS = 3000

MIN_GESTURE_CONFIDENCE = 0.6

CAMERA_INDEX = 0
PREVIEW_WINDOW_NAME = "Gesture TikTok"

MODEL_PATH = "models/gesture_recognizer.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)
