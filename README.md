# Gesture TikTok

Control TikTok web with hand gestures via your webcam.

## What it does

| Gesture | TikTok action |
|---|---|
| Swipe up (index finger) | Next video |
| Swipe down (index finger) | Previous video |
| Closed fist (✊) held ~0.8s | Like |
| Open palm (✋) | Play / Pause |
| Victory (✌️) | Mute / Unmute |

## Setup (macOS)

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), a working webcam.

```bash
# 1. Install deps
uv sync --all-extras

# 2. Download the MediaPipe model (~8 MB, one-time)
uv run python scripts/download_model.py
```

### macOS permissions (one-time)

Open **System Settings → Privacy & Security** and grant:
- **Camera** access to your terminal app (Terminal / iTerm / VS Code).
- **Accessibility** access to the same app. Without this, simulated keypresses are silently dropped.

You may need to fully quit and relaunch the terminal after granting permissions.

## Run

```bash
uv run gesture-tiktok
```

A preview window opens. Open `https://www.tiktok.com/foryou` in your browser, click into the page (so key events go there), then perform gestures in front of the camera. Press `q` in the preview window to quit.

## Tests

```bash
uv run pytest
```

Unit tests cover the swipe detector, classifier, and dispatcher. Webcam + MediaPipe + browser integration is verified manually.

## Tuning

All thresholds live in `src/gesture_tiktok/config.py`:
- `SWIPE_MIN_DY_NORMALIZED` — how far the finger must travel (fraction of frame height).
- `SWIPE_MAX_DURATION_MS` — how fast that travel must happen.
- `FIST_HOLD_MS` — how long ✊ must be held to trigger LIKE.
- `ACTION_COOLDOWN_MS` / `LIKE_COOLDOWN_MS` — anti-spam between actions.
- `MIN_GESTURE_CONFIDENCE` — minimum MediaPipe confidence to accept a static gesture.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Actions don't reach TikTok | Click into the browser. Recheck Accessibility permission. |
| `CameraOpenError` at startup | Quit other apps using the camera (Zoom, Photo Booth). Recheck Camera permission. |
| Gesture label stays "(none)" | Improve lighting. Move closer. Show the gesture more clearly. |
| LIKE never fires | Hold ✊ steadier — the timer resets when the gesture flickers. |
| Swipes don't register | Move the index finger faster and farther. |
