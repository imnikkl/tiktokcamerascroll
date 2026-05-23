# Gesture-Controlled TikTok Web Navigation

**Date:** 2026-05-23
**Status:** Design approved, pending implementation plan
**Target platform:** macOS (Darwin), Python 3.11+

## Goal

Control TikTok in a web browser using hand gestures detected from the user's webcam. A live camera preview shows what the system sees so the user can adjust their gestures in real time.

## Scope

In scope (MVP):

- Detect 5 distinct gestures from the webcam in real time
- Map each gesture to a TikTok web keyboard shortcut
- Show a preview window with hand landmarks, recognized gesture name, and cooldown indicator
- Run on macOS with the user's existing browser session at `tiktok.com/foryou`

Explicitly out of scope:

- TikTok mobile app (iOS / Android) — web only
- Browser automation (Playwright / Chrome extension) — `pyautogui` keystrokes only
- Training a custom gesture model — pre-trained MediaPipe model only
- Multi-hand or multi-user — first detected hand wins
- Calibration UI, settings UI, packaging as `.app` — config edited in `config.py`

## Gesture → Action mapping

TikTok web keyboard shortcuts (verified at `tiktok.com/foryou`):

| Gesture | Detection method | Key sent | TikTok action |
|---|---|---|---|
| Swipe up (index finger moves up fast) | Custom motion tracker on landmark 8 over time | `down` arrow | Next video |
| Swipe down (index finger moves down fast) | Same as above, opposite direction | `up` arrow | Previous video |
| Closed fist held 800ms (✊) | MediaPipe `Closed_Fist` + hold timer | `L` | Like |
| Open palm (✋) | MediaPipe `Open_Palm` | `space` | Play / Pause |
| Victory / peace sign (✌️) | MediaPipe `Victory` | `M` | Mute / Unmute |

Rationale for swipe direction inversion: showing the index finger going up in front of the camera should mimic the gesture of pushing content up — the natural metaphor for "next video", which TikTok binds to the down arrow.

## Architecture

### Stack

- **Python 3.11+**
- **mediapipe** — `vision.GestureRecognizer` in `RunningMode.LIVE_STREAM` with the off-the-shelf `gesture_recognizer.task` model
- **opencv-python** — webcam capture + preview window
- **pyautogui** — keystroke simulation to the focused browser
- **numpy** — landmark math
- **uv** (recommended) or `venv` for dependency management
- **pytest** for unit tests

### Component diagram

```
┌──────────────┐   frame    ┌────────────────┐   landmarks+    ┌──────────────────┐
│   Webcam     │──────────▶ │  CameraCapture │──── gesture ───▶│  Classifier       │
│ (cv2.VC 0)   │            │                │     candidate   │  (combines static │
└──────────────┘            └────────────────┘                 │   gesture + swipe)│
                                    │                          └──────────────────┘
                                    │ frame + overlay                   │ Action
                                    ▼                                   ▼
                            ┌────────────────┐               ┌──────────────────┐
                            │  PreviewWindow │               │ ActionDispatcher │
                            │  (cv2.imshow)  │               │  (cooldown +     │
                            └────────────────┘               │   pyautogui)     │
                                                             └──────────────────┘
                                                                      │
                                                                      ▼
                                                              Browser TikTok
                                                              (synthetic keypress)
```

### Repository layout

```
BestScriptEver/
├── pyproject.toml              # uv-managed deps
├── README.md                   # setup, macOS permissions, run instructions
├── scripts/
│   └── download_model.py       # fetches gesture_recognizer.task on first setup
├── models/
│   └── gesture_recognizer.task # gitignored, downloaded
├── src/
│   └── gesture_tiktok/
│       ├── __init__.py
│       ├── main.py             # entry point, orchestrates the main loop
│       ├── capture.py          # CameraCapture wrapper
│       ├── recognizer.py       # MediaPipe LIVE_STREAM wrapper + result queue
│       ├── swipe_detector.py   # temporal logic for swipe ↑/↓
│       ├── classifier.py       # combines recognizer output + swipe + fist-hold
│       ├── dispatcher.py       # cooldown + pyautogui.press
│       ├── preview.py          # OpenCV overlay drawing
│       └── config.py           # thresholds, cooldowns, gesture→key map
└── tests/
    ├── test_swipe_detector.py
    ├── test_dispatcher.py
    └── test_classifier.py
```

### Component responsibilities

| Module | Does | Does NOT |
|---|---|---|
| `capture.py` | Opens webcam, yields `(frame_bgr, timestamp_ms)`. Releases on exit. | Knows about gestures. |
| `recognizer.py` | Wraps `vision.GestureRecognizer` in `LIVE_STREAM` mode. Sends frames via `recognize_async`. Receives results in a callback and puts them in a `queue.Queue(maxsize=2)` with drop-oldest policy. | Interprets results. |
| `swipe_detector.py` | Maintains a short ring buffer of `(t_ms, index_tip_y_normalized)`. Detects swipe when total Δy ≥ threshold and duration ≤ max. Resets on >500ms gap (no hand). | Looks at other landmarks. |
| `classifier.py` | Receives `GestureRecognizerResult` + landmark history. Returns an `Action` enum with priority: `SWIPE_UP` / `SWIPE_DOWN` > `LIKE` (fist held 800ms) > `PLAY_PAUSE` (open palm) > `MUTE` (victory) > `None`. | Sends keys. |
| `dispatcher.py` | Receives an `Action`. Applies global cooldown (600ms) + per-action cooldown (e.g. 3000ms for LIKE). Calls `pyautogui.press(key)`. Catches `FailSafeException`. | Knows about MediaPipe. |
| `preview.py` | Draws landmarks, hand bounding box, current gesture text, cooldown bar. Returns the annotated frame. | Mutates state. |
| `main.py` | The loop: read frame → send to recognizer → poll result → classify → dispatch → render → `cv2.imshow` → `q` to quit. `try/finally` cleanup. | Heavy logic. |
| `config.py` | Constants: thresholds, cooldowns, gesture-to-key map, camera index. | Behavior. |

### Default config values

```python
SWIPE_MIN_DY_NORMALIZED = 0.15   # 15% of frame height
SWIPE_MAX_DURATION_MS   = 400    # fast motion only
FIST_HOLD_MS            = 800    # hold ✊ this long for LIKE
ACTION_COOLDOWN_MS      = 600    # between any two actions
LIKE_COOLDOWN_MS        = 3000   # anti-spam for LIKE
MIN_GESTURE_CONFIDENCE  = 0.6
CAMERA_INDEX            = 0
PREVIEW_WINDOW_NAME     = "Gesture TikTok"
```

## Data flow (one tick)

1. `CameraCapture.read()` returns `(frame_bgr, timestamp_ms)`.
2. Convert BGR → RGB, wrap in `mp.Image(image_format=SRGB, data=frame_rgb)`.
3. `recognizer.recognize_async(mp_image, timestamp_ms)` — non-blocking.
4. Result callback (background thread) puts `GestureRecognizerResult` into `result_queue` (drop-oldest if full).
5. Main loop tries `result_queue.get_nowait()`; on `queue.Empty` it skips classify/dispatch for this tick (the result will arrive in a later tick; that's fine).
6. `classifier.classify(result, history)` — appends `landmark[8].y` to swipe history, returns an `Action` or `None`.
7. `dispatcher.dispatch(action)` — checks cooldowns, fires `pyautogui.press(key)` if allowed.
8. `preview.render(frame, landmarks, current_gesture_label, cooldown_state)` — annotated frame.
9. `cv2.imshow(...)`; `cv2.waitKey(1) == ord('q')` → break.

### Why `LIVE_STREAM` mode instead of `VIDEO`

`VIDEO` mode is synchronous: each `recognize_for_video` call blocks until inference is done (30–50 ms per frame on CPU). `LIVE_STREAM` mode submits frames asynchronously and delivers results via callback, letting the main loop read frames at the camera's native rate while inference runs in the background. A 1–2 frame latency for the gesture label is invisible at 30 fps.

## Error handling

| Failure | Detection point | Handling |
|---|---|---|
| Webcam fails to open | `CameraCapture.__init__` checks `isOpened()` | Print clear message ("Camera busy or permission denied — check System Settings → Privacy & Security → Camera"), exit 1. |
| Model file `gesture_recognizer.task` missing | `recognizer.py` at init | Print exact command: `uv run python scripts/download_model.py`. Exit 1. |
| `pyautogui` `FailSafeException` (mouse hit corner) | `dispatcher.py` `dispatch` | Catch, log warning, continue loop. Do not kill the app. |
| `pyautogui.press` no-op from missing Accessibility permission on macOS | First successful dispatch | Print one-time warning explaining how to grant access (System Settings → Privacy & Security → Accessibility → add Terminal / iTerm / VS Code). Cannot reliably auto-detect; the user's first dispatch will silently fail and the warning helps them diagnose. |
| Empty MediaPipe result (no hand in frame) | `classifier.py` | Treat as `gesture=None`. Reset swipe history after 500ms of no hand. |
| Result queue full | `recognizer.py` callback | `Queue(maxsize=2)`; on `queue.Full`, do one `get_nowait()` (discard oldest) then `put_nowait(new)`. |
| Unhandled exception in main loop | `main.py` | `try/finally` releases camera, destroys OpenCV windows. Exception propagates for visibility in dev. |

**Not caught:** programming errors (`KeyError`, `AttributeError`, etc.) — let them crash so they're visible during development.

## Testing

### Unit tests (pytest, no camera / no MediaPipe needed)

| Test | Asserts |
|---|---|
| `test_swipe_detector_up` | 6 positions, Δy=−0.20 over 200ms → emits `SWIPE_UP`. |
| `test_swipe_detector_down` | Same data, inverted → emits `SWIPE_DOWN`. |
| `test_swipe_detector_too_slow` | Δy=0.20 but over 1500ms → emits nothing. |
| `test_swipe_detector_too_small` | Δy=0.05 over 200ms → emits nothing. |
| `test_swipe_detector_resets_on_gap` | 2 samples, 600ms gap, 2 more → history reset, no swipe. |
| `test_dispatcher_global_cooldown` | Two `LIKE` calls 100ms apart → `pyautogui.press` called once (mocked). |
| `test_dispatcher_per_action_cooldown` | `LIKE` then second `LIKE` 1000ms later → still blocked (LIKE cooldown=3000). |
| `test_dispatcher_different_actions_separate_cooldown` | `LIKE` then `MUTE` 100ms later → both pass once global cooldown elapses. |
| `test_classifier_fist_requires_hold` | `Closed_Fist` for 300ms → no action. Same gesture continuously for 900ms → `LIKE`. |
| `test_classifier_fist_hold_broken` | `Closed_Fist` 500ms, `Open_Palm` 1 frame, `Closed_Fist` 500ms → no LIKE (hold reset). |
| `test_classifier_swipe_beats_static` | Frame with `Closed_Fist` recognized AND swipe-up detected in history → emits `SWIPE_UP`. |
| `test_classifier_low_confidence_ignored` | `Open_Palm` with score 0.4 (below 0.6 threshold) → no action. |

### Manual integration check (in README)

1. `uv sync && uv run python scripts/download_model.py`
2. `uv run python -m gesture_tiktok`
3. Open `tiktok.com/foryou`, focus the browser window.
4. Show ✊ for ~1 second → preview shows "LIKE", TikTok heart fills red.
5. Swipe ↑ with index finger → next video loads.
6. ✋ → video pauses; ✋ again → resumes.
7. ✌️ → mute toggles.
8. Press `q` in the preview window → app exits cleanly.

### Not tested automatically

Webcam + MediaPipe + browser integration. Requires a graphical environment and a real camera; slow and flaky in CI. The components are mockable individually; end-to-end is validated manually by the user.

## Open items for the implementation plan

- Exact model URL pin (currently `storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task` — confirm at implementation time)
- `pyproject.toml` Python version floor and dependency version pins
- Whether to draw landmarks as dots+lines (MediaPipe's `solutions.drawing_utils` style) or simpler dots only

## Deliverables checklist (for the implementation plan to expand)

- [ ] `pyproject.toml` with deps and entry point `gesture-tiktok = "gesture_tiktok.main:main"`
- [ ] `scripts/download_model.py`
- [ ] All modules in `src/gesture_tiktok/` per the layout above
- [ ] All unit tests in `tests/` per the table above, all passing
- [ ] `README.md` with: install, macOS permissions (Camera + Accessibility), run command, manual verification steps, troubleshooting (camera busy, no key events reaching browser)
- [ ] `.gitignore` excluding `models/`, `.venv/`, `__pycache__/`, `.pytest_cache/`
