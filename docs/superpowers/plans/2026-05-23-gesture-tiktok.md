# Gesture-Controlled TikTok Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python app that detects hand gestures from the webcam and sends keyboard shortcuts to a focused browser running TikTok web.

**Architecture:** A single-process Python app. Webcam frames are pushed asynchronously into MediaPipe's `GestureRecognizer` (live-stream mode). Results are drained from a thread-safe queue, combined with a custom swipe detector (temporal motion on the index fingertip), and dispatched as `pyautogui` keystrokes through a cooldown layer. An OpenCV window shows the live preview with landmarks and gesture label.

**Tech Stack:** Python 3.11+, `mediapipe`, `opencv-python`, `pyautogui`, `numpy`, `pytest`, `uv` (package manager).

**Spec:** `docs/superpowers/specs/2026-05-23-gesture-tiktok-design.md`

---

## File Structure

| Path | Purpose |
|---|---|
| `pyproject.toml` | uv project manifest, deps, console entry point |
| `.gitignore` | exclude venv, model cache, pytest cache, etc. |
| `README.md` | install, macOS permissions, run, troubleshoot |
| `scripts/download_model.py` | one-shot download of `gesture_recognizer.task` |
| `src/gesture_tiktok/__init__.py` | package marker |
| `src/gesture_tiktok/config.py` | thresholds, cooldowns, gesture-to-key map |
| `src/gesture_tiktok/actions.py` | `Action` enum (shared by classifier + dispatcher) |
| `src/gesture_tiktok/swipe_detector.py` | `SwipeDetector` — temporal motion on landmark 8 |
| `src/gesture_tiktok/dispatcher.py` | `ActionDispatcher` — cooldown + pyautogui |
| `src/gesture_tiktok/classifier.py` | `Classifier` — combines static gesture + swipe + fist-hold |
| `src/gesture_tiktok/capture.py` | `CameraCapture` — webcam iterator |
| `src/gesture_tiktok/recognizer.py` | `RecognizerStream` — MediaPipe LIVE_STREAM + queue |
| `src/gesture_tiktok/preview.py` | `render_preview` — OpenCV overlay drawing |
| `src/gesture_tiktok/main.py` | entry point: orchestrates the main loop |
| `tests/__init__.py` | test package marker |
| `tests/test_swipe_detector.py` | unit tests for `SwipeDetector` |
| `tests/test_dispatcher.py` | unit tests for `ActionDispatcher` (mocks pyautogui) |
| `tests/test_classifier.py` | unit tests for `Classifier` (mocks MediaPipe results) |

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/gesture_tiktok/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "gesture-tiktok"
version = "0.1.0"
description = "Hand-gesture control for TikTok web via webcam"
requires-python = ">=3.11"
dependencies = [
    "mediapipe>=0.10.14",
    "opencv-python>=4.10.0",
    "pyautogui>=0.9.54",
    "numpy>=1.26.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-mock>=3.12.0",
]

[project.scripts]
gesture-tiktok = "gesture_tiktok.main:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/gesture_tiktok"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 2: Create `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
models/
.DS_Store
*.egg-info/
dist/
build/
```

- [ ] **Step 3: Create empty package markers**

`src/gesture_tiktok/__init__.py`:
```python
```

`tests/__init__.py`:
```python
```

- [ ] **Step 4: Install deps**

Run: `uv sync --all-extras`
Expected: deps installed, `.venv/` created. If `uv` is missing, install with `brew install uv`.

- [ ] **Step 5: Verify pytest runs (no tests yet)**

Run: `uv run pytest`
Expected: exit code 5 ("no tests ran") — that's fine, confirms config works.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore src/gesture_tiktok/__init__.py tests/__init__.py
git commit -m "chore: scaffold uv project with deps and pytest config"
```

---

## Task 2: Config module

**Files:**
- Create: `src/gesture_tiktok/config.py`

- [ ] **Step 1: Create `config.py` with all constants**

```python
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
```

- [ ] **Step 2: Commit**

```bash
git add src/gesture_tiktok/config.py
git commit -m "feat: add config module with thresholds and mapping"
```

---

## Task 3: Actions enum

**Files:**
- Create: `src/gesture_tiktok/actions.py`

- [ ] **Step 1: Create `actions.py`**

```python
"""Action enum + the gesture→key mapping used by the dispatcher."""
from enum import Enum


class Action(Enum):
    SWIPE_UP = "swipe_up"
    SWIPE_DOWN = "swipe_down"
    LIKE = "like"
    PLAY_PAUSE = "play_pause"
    MUTE = "mute"


# TikTok web keyboard shortcuts.
# Swipe-up (finger moves up in front of camera) → "next video" → TikTok binds
# next video to the DOWN arrow, hence the inversion. Same for swipe-down.
ACTION_TO_KEY: dict[Action, str] = {
    Action.SWIPE_UP: "down",
    Action.SWIPE_DOWN: "up",
    Action.LIKE: "l",
    Action.PLAY_PAUSE: "space",
    Action.MUTE: "m",
}
```

- [ ] **Step 2: Commit**

```bash
git add src/gesture_tiktok/actions.py
git commit -m "feat: add Action enum and TikTok web key mapping"
```

---

## Task 4: SwipeDetector — failing tests first

**Files:**
- Create: `tests/test_swipe_detector.py`

- [ ] **Step 1: Write the failing tests**

```python
"""Unit tests for SwipeDetector — temporal motion on the index fingertip."""
import pytest
from gesture_tiktok.swipe_detector import SwipeDetector
from gesture_tiktok.actions import Action


def feed(detector: SwipeDetector, points: list[tuple[int, float]]) -> Action | None:
    """Push samples in order. Returns the first non-None result (the swipe action
    fires mid-sequence and then clears history, so later updates return None)."""
    triggered = None
    for t, y in points:
        result = detector.update(y, t)
        if result is not None and triggered is None:
            triggered = result
    return triggered


def test_swipe_up_emits_action_when_finger_moves_up_fast():
    # Lower y = higher on screen (image coords). Finger moves up = y decreases.
    detector = SwipeDetector()
    points = [(0, 0.80), (50, 0.70), (100, 0.60), (150, 0.50), (200, 0.40)]
    assert feed(detector, points) == Action.SWIPE_UP


def test_swipe_down_emits_action_when_finger_moves_down_fast():
    detector = SwipeDetector()
    points = [(0, 0.20), (50, 0.30), (100, 0.40), (150, 0.50), (200, 0.60)]
    assert feed(detector, points) == Action.SWIPE_DOWN


def test_too_slow_motion_does_not_emit():
    detector = SwipeDetector()
    # Δy = 0.40 but spread over 1500ms → too slow
    points = [(0, 0.80), (500, 0.65), (1000, 0.50), (1500, 0.40)]
    assert feed(detector, points) is None


def test_too_small_motion_does_not_emit():
    detector = SwipeDetector()
    # Fast but Δy = 0.05 (below 0.15 threshold)
    points = [(0, 0.50), (50, 0.49), (100, 0.48), (150, 0.47), (200, 0.45)]
    assert feed(detector, points) is None


def test_history_resets_after_gap():
    detector = SwipeDetector()
    # Two samples, big gap (>500ms), then more samples — history must be cleared
    detector.update(0.80, 0)
    detector.update(0.70, 50)
    result = detector.update(0.60, 700)  # gap of 650ms → reset
    assert result is None


def test_reset_clears_history():
    detector = SwipeDetector()
    detector.update(0.80, 0)
    detector.update(0.70, 50)
    detector.reset()
    # After reset, a single new sample alone cannot trigger a swipe
    assert detector.update(0.40, 100) is None


def test_swipe_only_emits_once_per_motion():
    detector = SwipeDetector()
    points = [(0, 0.80), (50, 0.70), (100, 0.60), (150, 0.50), (200, 0.40)]
    first = feed(detector, points)
    # Next frame with the finger still at 0.40 should NOT re-emit
    second = detector.update(0.40, 250)
    assert first == Action.SWIPE_UP
    assert second is None
```

- [ ] **Step 2: Run tests to verify they all fail with ImportError**

Run: `uv run pytest tests/test_swipe_detector.py -v`
Expected: collection error — `ModuleNotFoundError: No module named 'gesture_tiktok.swipe_detector'`.

---

## Task 5: SwipeDetector — minimal implementation

**Files:**
- Create: `src/gesture_tiktok/swipe_detector.py`

- [ ] **Step 1: Implement `SwipeDetector`**

```python
"""Detect quick vertical motion of a tracked y-coordinate (the index fingertip)."""
from collections import deque
from dataclasses import dataclass

from gesture_tiktok.actions import Action
from gesture_tiktok.config import (
    SWIPE_HISTORY_GAP_MS,
    SWIPE_MAX_DURATION_MS,
    SWIPE_MIN_DY_NORMALIZED,
)


@dataclass(frozen=True)
class _Sample:
    t_ms: int
    y: float  # normalized 0..1 (image coords: 0=top, 1=bottom)


class SwipeDetector:
    """Maintains a short trail of (timestamp, y) samples; emits a swipe action
    when the trail shows fast motion exceeding the configured threshold.

    Emits at most one action per continuous motion: after firing, the trail is
    cleared so the same finger position cannot re-trigger on the next frame.
    """

    def __init__(self) -> None:
        self._samples: deque[_Sample] = deque(maxlen=12)

    def reset(self) -> None:
        self._samples.clear()

    def update(self, y_normalized: float, t_ms: int) -> Action | None:
        # Drop history if there's a long gap (e.g., hand left the frame)
        if self._samples and t_ms - self._samples[-1].t_ms > SWIPE_HISTORY_GAP_MS:
            self._samples.clear()

        self._samples.append(_Sample(t_ms, y_normalized))

        if len(self._samples) < 2:
            return None

        # Look at the most recent window of samples within SWIPE_MAX_DURATION_MS
        cutoff = t_ms - SWIPE_MAX_DURATION_MS
        window = [s for s in self._samples if s.t_ms >= cutoff]
        if len(window) < 2:
            return None

        dy = window[-1].y - window[0].y  # positive = moved down
        if abs(dy) < SWIPE_MIN_DY_NORMALIZED:
            return None

        action = Action.SWIPE_DOWN if dy > 0 else Action.SWIPE_UP
        # Consume — prevent re-fire on the same continuous motion
        self._samples.clear()
        return action
```

- [ ] **Step 2: Run tests to verify they all pass**

Run: `uv run pytest tests/test_swipe_detector.py -v`
Expected: 7 passed.

- [ ] **Step 3: Commit**

```bash
git add src/gesture_tiktok/swipe_detector.py tests/test_swipe_detector.py
git commit -m "feat(swipe): detect fast vertical motion on tracked y-coordinate"
```

---

## Task 6: ActionDispatcher — failing tests first

**Files:**
- Create: `tests/test_dispatcher.py`

- [ ] **Step 1: Write the failing tests**

```python
"""Unit tests for ActionDispatcher — cooldown gating + pyautogui dispatch."""
from unittest.mock import MagicMock

import pytest

from gesture_tiktok.actions import Action
from gesture_tiktok.dispatcher import ActionDispatcher


@pytest.fixture
def fake_press(monkeypatch):
    """Patch pyautogui.press inside the dispatcher module."""
    mock = MagicMock()
    monkeypatch.setattr("gesture_tiktok.dispatcher.pyautogui.press", mock)
    return mock


def test_dispatches_single_action(fake_press):
    d = ActionDispatcher(now_ms=lambda: 0)
    d.dispatch(Action.LIKE)
    fake_press.assert_called_once_with("l")


def test_global_cooldown_blocks_rapid_repeat(fake_press):
    clock = {"t": 0}
    d = ActionDispatcher(now_ms=lambda: clock["t"])
    d.dispatch(Action.PLAY_PAUSE)
    clock["t"] = 100  # 100ms < 600ms global cooldown
    d.dispatch(Action.PLAY_PAUSE)
    assert fake_press.call_count == 1


def test_global_cooldown_releases_after_elapse(fake_press):
    clock = {"t": 0}
    d = ActionDispatcher(now_ms=lambda: clock["t"])
    d.dispatch(Action.PLAY_PAUSE)
    clock["t"] = 700  # past 600ms
    d.dispatch(Action.PLAY_PAUSE)
    assert fake_press.call_count == 2


def test_like_per_action_cooldown_blocks_within_3s(fake_press):
    clock = {"t": 0}
    d = ActionDispatcher(now_ms=lambda: clock["t"])
    d.dispatch(Action.LIKE)
    clock["t"] = 1000  # global cooldown elapsed, but LIKE-specific = 3000ms
    d.dispatch(Action.LIKE)
    assert fake_press.call_count == 1


def test_like_per_action_cooldown_releases_after_3s(fake_press):
    clock = {"t": 0}
    d = ActionDispatcher(now_ms=lambda: clock["t"])
    d.dispatch(Action.LIKE)
    clock["t"] = 3100
    d.dispatch(Action.LIKE)
    assert fake_press.call_count == 2


def test_different_actions_share_only_global_cooldown(fake_press):
    clock = {"t": 0}
    d = ActionDispatcher(now_ms=lambda: clock["t"])
    d.dispatch(Action.LIKE)
    clock["t"] = 700  # past global cooldown
    d.dispatch(Action.MUTE)  # MUTE has no per-action cooldown
    assert fake_press.call_count == 2
    fake_press.assert_any_call("l")
    fake_press.assert_any_call("m")


def test_failsafe_exception_is_swallowed(fake_press):
    import pyautogui
    fake_press.side_effect = pyautogui.FailSafeException("mouse in corner")
    d = ActionDispatcher(now_ms=lambda: 0)
    # Must not raise
    d.dispatch(Action.LIKE)
    fake_press.assert_called_once()


def test_dispatch_none_is_noop(fake_press):
    d = ActionDispatcher(now_ms=lambda: 0)
    d.dispatch(None)
    fake_press.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they all fail**

Run: `uv run pytest tests/test_dispatcher.py -v`
Expected: collection error — `ModuleNotFoundError: No module named 'gesture_tiktok.dispatcher'`.

---

## Task 7: ActionDispatcher — minimal implementation

**Files:**
- Create: `src/gesture_tiktok/dispatcher.py`

- [ ] **Step 1: Implement `ActionDispatcher`**

```python
"""Cooldown-gated keyboard dispatch via pyautogui."""
import time
from collections.abc import Callable

import pyautogui

from gesture_tiktok.actions import ACTION_TO_KEY, Action
from gesture_tiktok.config import ACTION_COOLDOWN_MS, LIKE_COOLDOWN_MS

_PER_ACTION_COOLDOWN_MS: dict[Action, int] = {
    Action.LIKE: LIKE_COOLDOWN_MS,
}


def _wall_clock_ms() -> int:
    return int(time.monotonic() * 1000)


class ActionDispatcher:
    """Fires `pyautogui.press(key)` for an `Action`, subject to a global
    cooldown and an optional per-action cooldown.

    `now_ms` is injectable for tests.
    """

    def __init__(self, now_ms: Callable[[], int] = _wall_clock_ms) -> None:
        self._now_ms = now_ms
        self._last_action_at: int | None = None
        self._last_per_action_at: dict[Action, int] = {}

    def dispatch(self, action: Action | None) -> None:
        if action is None:
            return

        now = self._now_ms()

        if self._last_action_at is not None:
            if now - self._last_action_at < ACTION_COOLDOWN_MS:
                return

        per_action_cd = _PER_ACTION_COOLDOWN_MS.get(action)
        if per_action_cd is not None:
            last = self._last_per_action_at.get(action)
            if last is not None and now - last < per_action_cd:
                return

        key = ACTION_TO_KEY[action]
        try:
            pyautogui.press(key)
        except pyautogui.FailSafeException:
            # Mouse moved to a corner. Don't kill the app.
            return

        self._last_action_at = now
        self._last_per_action_at[action] = now
```

- [ ] **Step 2: Run tests to verify they all pass**

Run: `uv run pytest tests/test_dispatcher.py -v`
Expected: 8 passed.

- [ ] **Step 3: Commit**

```bash
git add src/gesture_tiktok/dispatcher.py tests/test_dispatcher.py
git commit -m "feat(dispatcher): cooldown-gated key dispatch via pyautogui"
```

---

## Task 8: Classifier — failing tests first

**Files:**
- Create: `tests/test_classifier.py`

- [ ] **Step 1: Write the failing tests**

```python
"""Unit tests for Classifier — combines MediaPipe results, fist-hold, swipe."""
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from gesture_tiktok.actions import Action
from gesture_tiktok.classifier import Classifier


@dataclass
class FakeCategory:
    category_name: str
    score: float


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


def make_result(gesture_name: str | None, score: float = 0.9, index_tip_y: float = 0.5):
    """Build a fake mediapipe GestureRecognizerResult with one hand (or none)."""
    result = MagicMock()
    if gesture_name is None:
        result.gestures = []
        result.hand_landmarks = []
        return result
    result.gestures = [[FakeCategory(gesture_name, score)]]
    # MediaPipe gives 21 landmarks per hand; we only care about index 8.
    landmarks = [FakeLandmark(0.5, 0.5) for _ in range(21)]
    landmarks[8] = FakeLandmark(0.5, index_tip_y)
    result.hand_landmarks = [landmarks]
    return result


def test_no_hand_returns_none():
    c = Classifier()
    assert c.classify(make_result(None), t_ms=0) is None


def test_open_palm_returns_play_pause():
    c = Classifier()
    assert c.classify(make_result("Open_Palm"), t_ms=0) == Action.PLAY_PAUSE


def test_victory_returns_mute():
    c = Classifier()
    assert c.classify(make_result("Victory"), t_ms=0) == Action.MUTE


def test_low_confidence_ignored():
    c = Classifier()
    assert c.classify(make_result("Open_Palm", score=0.4), t_ms=0) is None


def test_unmapped_gesture_returns_none():
    c = Classifier()
    # Thumb_Up is recognized by the model but not in our mapping
    assert c.classify(make_result("Thumb_Up"), t_ms=0) is None


def test_fist_requires_hold_time():
    c = Classifier()
    # First sighting at t=0 — should NOT emit LIKE immediately
    assert c.classify(make_result("Closed_Fist"), t_ms=0) is None
    # 300ms later, still fist — still too short
    assert c.classify(make_result("Closed_Fist"), t_ms=300) is None
    # 900ms total — past 800ms threshold → LIKE
    assert c.classify(make_result("Closed_Fist"), t_ms=900) == Action.LIKE


def test_fist_hold_resets_when_gesture_breaks():
    c = Classifier()
    c.classify(make_result("Closed_Fist"), t_ms=0)
    c.classify(make_result("Closed_Fist"), t_ms=500)
    # Open palm in between resets the fist timer
    c.classify(make_result("Open_Palm"), t_ms=600)
    c.classify(make_result("Closed_Fist"), t_ms=700)
    # Only 200ms of new fist — should NOT emit yet
    assert c.classify(make_result("Closed_Fist"), t_ms=900) is None


def test_fist_does_not_re_emit_while_held():
    c = Classifier()
    c.classify(make_result("Closed_Fist"), t_ms=0)
    assert c.classify(make_result("Closed_Fist"), t_ms=900) == Action.LIKE
    # Still holding fist — must not emit LIKE again on every subsequent frame
    assert c.classify(make_result("Closed_Fist"), t_ms=1000) is None
    assert c.classify(make_result("Closed_Fist"), t_ms=1500) is None


def test_swipe_up_beats_static_gesture():
    c = Classifier()
    # Feed a fast upward motion on the index tip while also showing Closed_Fist.
    # The swipe fires mid-sequence (SwipeDetector consumes its history after
    # emitting), so we capture the first non-None result rather than the last.
    triggered = None
    for i, t in enumerate([0, 50, 100, 150, 200]):
        y = 0.80 - i * 0.10  # 0.80 → 0.40 (Δy = -0.40)
        result = make_result("Closed_Fist", index_tip_y=y)
        action = c.classify(result, t_ms=t)
        if action is not None and triggered is None:
            triggered = action
    assert triggered == Action.SWIPE_UP


def test_no_hand_resets_fist_hold():
    c = Classifier()
    c.classify(make_result("Closed_Fist"), t_ms=0)
    c.classify(make_result("Closed_Fist"), t_ms=400)
    c.classify(make_result(None), t_ms=500)  # hand left
    c.classify(make_result("Closed_Fist"), t_ms=600)
    # Only 300ms of new fist — should not emit
    assert c.classify(make_result("Closed_Fist"), t_ms=900) is None
```

- [ ] **Step 2: Run tests to verify they all fail**

Run: `uv run pytest tests/test_classifier.py -v`
Expected: collection error — `ModuleNotFoundError: No module named 'gesture_tiktok.classifier'`.

---

## Task 9: Classifier — minimal implementation

**Files:**
- Create: `src/gesture_tiktok/classifier.py`

- [ ] **Step 1: Implement `Classifier`**

```python
"""Turn a MediaPipe GestureRecognizerResult (plus history) into an Action.

Priority: swipe > LIKE (fist held) > PLAY_PAUSE > MUTE > None.
"""
from typing import Any

from gesture_tiktok.actions import Action
from gesture_tiktok.config import FIST_HOLD_MS, MIN_GESTURE_CONFIDENCE
from gesture_tiktok.swipe_detector import SwipeDetector

INDEX_TIP_LANDMARK = 8

_STATIC_GESTURE_TO_ACTION: dict[str, Action] = {
    "Open_Palm": Action.PLAY_PAUSE,
    "Victory": Action.MUTE,
}


class Classifier:
    """Stateful classifier — owns the swipe detector and the fist-hold timer."""

    def __init__(self) -> None:
        self._swipe = SwipeDetector()
        self._fist_started_at: int | None = None
        self._fist_already_fired: bool = False

    def classify(self, result: Any, t_ms: int) -> Action | None:
        # No hand visible — reset all per-hand state.
        if not result.hand_landmarks:
            self._swipe.reset()
            self._fist_started_at = None
            self._fist_already_fired = False
            return None

        # First hand only.
        landmarks = result.hand_landmarks[0]
        index_tip = landmarks[INDEX_TIP_LANDMARK]
        swipe_action = self._swipe.update(index_tip.y, t_ms)
        if swipe_action is not None:
            # A swipe overrides any static gesture this frame.
            self._fist_started_at = None
            self._fist_already_fired = False
            return swipe_action

        # Determine the top static gesture (if any) with confidence above threshold.
        gesture_name: str | None = None
        if result.gestures and result.gestures[0]:
            top = result.gestures[0][0]
            if top.score >= MIN_GESTURE_CONFIDENCE:
                gesture_name = top.category_name

        # Fist-hold logic for LIKE.
        if gesture_name == "Closed_Fist":
            if self._fist_started_at is None:
                self._fist_started_at = t_ms
                return None
            if not self._fist_already_fired and t_ms - self._fist_started_at >= FIST_HOLD_MS:
                self._fist_already_fired = True
                return Action.LIKE
            return None

        # Any non-fist gesture (or none) breaks the fist hold.
        self._fist_started_at = None
        self._fist_already_fired = False

        if gesture_name in _STATIC_GESTURE_TO_ACTION:
            return _STATIC_GESTURE_TO_ACTION[gesture_name]

        return None
```

- [ ] **Step 2: Run tests to verify they all pass**

Run: `uv run pytest tests/test_classifier.py -v`
Expected: 10 passed.

- [ ] **Step 3: Run the full suite to make sure nothing regressed**

Run: `uv run pytest -v`
Expected: 25 passed (7 swipe + 8 dispatcher + 10 classifier).

- [ ] **Step 4: Commit**

```bash
git add src/gesture_tiktok/classifier.py tests/test_classifier.py
git commit -m "feat(classifier): combine swipe + fist-hold + static gestures"
```

---

## Task 10: Model download script

**Files:**
- Create: `scripts/download_model.py`

- [ ] **Step 1: Create directory and script**

Run: `mkdir -p scripts`

`scripts/download_model.py`:
```python
"""One-shot fetcher for the MediaPipe Gesture Recognizer model.

Run once after `uv sync`:
    uv run python scripts/download_model.py
"""
import sys
import urllib.request
from pathlib import Path

from gesture_tiktok.config import MODEL_PATH, MODEL_URL


def main() -> int:
    dest = Path(MODEL_PATH)
    if dest.exists():
        print(f"Model already present at {dest} ({dest.stat().st_size} bytes).")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_URL}\n  → {dest}")
    urllib.request.urlretrieve(MODEL_URL, dest)
    print(f"Done ({dest.stat().st_size} bytes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run it to fetch the model**

Run: `uv run python scripts/download_model.py`
Expected: prints "Downloading ..." then "Done (~9MB)". `models/gesture_recognizer.task` now exists.

- [ ] **Step 3: Commit (model itself is gitignored)**

```bash
git add scripts/download_model.py
git commit -m "feat: add one-shot model download script"
```

---

## Task 11: CameraCapture

**Files:**
- Create: `src/gesture_tiktok/capture.py`

This is a thin wrapper over `cv2.VideoCapture` — tested by the manual integration run, not by unit tests (mocking OpenCV adds noise without value here).

- [ ] **Step 1: Implement `CameraCapture`**

```python
"""Webcam wrapper — yields (frame_bgr, timestamp_ms) tuples."""
import time
from collections.abc import Iterator

import cv2

from gesture_tiktok.config import CAMERA_INDEX


class CameraOpenError(RuntimeError):
    """Raised when the webcam cannot be opened."""


class CameraCapture:
    """Context manager over cv2.VideoCapture.

    Usage:
        with CameraCapture() as cam:
            for frame, t_ms in cam.frames():
                ...
    """

    def __init__(self, index: int = CAMERA_INDEX) -> None:
        self._index = index
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> "CameraCapture":
        self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            raise CameraOpenError(
                f"Could not open camera index {self._index}. "
                "On macOS, check System Settings → Privacy & Security → Camera "
                "and grant access to your terminal / IDE."
            )
        return self

    def __exit__(self, *exc_info) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def frames(self) -> Iterator[tuple["cv2.Mat", int]]:
        assert self._cap is not None, "Use CameraCapture as a context manager"
        start = time.monotonic()
        while True:
            ok, frame = self._cap.read()
            if not ok:
                continue
            t_ms = int((time.monotonic() - start) * 1000)
            yield frame, t_ms
```

- [ ] **Step 2: Smoke-test the camera opens**

Run: `uv run python -c "from gesture_tiktok.capture import CameraCapture; cap = CameraCapture(); cap.__enter__(); print('OK'); cap.__exit__()"`
Expected: prints `OK`. If it raises `CameraOpenError`, grant Camera permission to your terminal on macOS and retry.

- [ ] **Step 3: Commit**

```bash
git add src/gesture_tiktok/capture.py
git commit -m "feat(capture): cv2.VideoCapture context-manager wrapper"
```

---

## Task 12: RecognizerStream — MediaPipe LIVE_STREAM wrapper

**Files:**
- Create: `src/gesture_tiktok/recognizer.py`

Tested manually in Task 15; mocking MediaPipe's tasks API in unit tests is not worth the brittleness for this thin wrapper.

- [ ] **Step 1: Implement `RecognizerStream`**

```python
"""MediaPipe GestureRecognizer in LIVE_STREAM mode with a result queue.

Frames go in via `send(frame_rgb, t_ms)` (non-blocking). Results arrive on a
background thread and are dropped into a small queue; the main loop pulls
them with `poll()`.
"""
import queue
from pathlib import Path
from typing import Any

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gesture_tiktok.config import MODEL_PATH

_QUEUE_MAXSIZE = 2


class ModelMissingError(RuntimeError):
    """Raised when the MediaPipe model file is not present on disk."""


class RecognizerStream:
    """Context manager that owns a MediaPipe GestureRecognizer."""

    def __init__(self, model_path: str = MODEL_PATH) -> None:
        self._model_path = model_path
        self._results: queue.Queue = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        self._recognizer: vision.GestureRecognizer | None = None

    def __enter__(self) -> "RecognizerStream":
        if not Path(self._model_path).exists():
            raise ModelMissingError(
                f"Model file not found at {self._model_path}. "
                "Run: uv run python scripts/download_model.py"
            )
        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self._model_path),
            running_mode=vision.RunningMode.LIVE_STREAM,
            result_callback=self._on_result,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)
        return self

    def __exit__(self, *exc_info) -> None:
        if self._recognizer is not None:
            self._recognizer.close()
            self._recognizer = None

    def _on_result(self, result: Any, _image: Any, _timestamp_ms: int) -> None:
        try:
            self._results.put_nowait(result)
        except queue.Full:
            # Drop the oldest, keep the newest.
            try:
                self._results.get_nowait()
            except queue.Empty:
                pass
            try:
                self._results.put_nowait(result)
            except queue.Full:
                pass

    def send(self, frame_rgb, t_ms: int) -> None:
        assert self._recognizer is not None, "Use RecognizerStream as a context manager"
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._recognizer.recognize_async(mp_image, t_ms)

    def poll(self):
        """Return the latest result if available, else None."""
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None
```

- [ ] **Step 2: Smoke-test the recognizer can be constructed (requires model file)**

Run: `uv run python -c "from gesture_tiktok.recognizer import RecognizerStream; r = RecognizerStream(); r.__enter__(); print('OK'); r.__exit__()"`
Expected: prints `OK`. If it fails with "model file not found", run Task 10's download script first.

- [ ] **Step 3: Commit**

```bash
git add src/gesture_tiktok/recognizer.py
git commit -m "feat(recognizer): MediaPipe LIVE_STREAM wrapper with result queue"
```

---

## Task 13: Preview rendering

**Files:**
- Create: `src/gesture_tiktok/preview.py`

Pure drawing — visually verified in Task 15. No unit tests.

- [ ] **Step 1: Implement `render_preview`**

```python
"""Draw landmarks, hand box, gesture label, and cooldown indicator on a frame."""
from typing import Any

import cv2

# Minimal hand-skeleton edges (subset of MediaPipe's HAND_CONNECTIONS).
# Each tuple is (start_landmark_idx, end_landmark_idx).
_HAND_EDGES: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (5, 9), (9, 10), (10, 11), (11, 12),    # middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring
    (13, 17), (17, 18), (18, 19), (19, 20), # pinky
    (0, 17),                                # palm base
]


def render_preview(
    frame_bgr,
    landmarks: list[Any] | None,
    current_gesture: str,
    last_action: str | None,
) -> "cv2.Mat":
    """Return an annotated copy of the frame for display."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if landmarks:
        # Draw edges first, then points on top.
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in _HAND_EDGES:
            cv2.line(canvas, points[a], points[b], (0, 255, 0), 2)
        for px, py in points:
            cv2.circle(canvas, (px, py), 4, (0, 200, 255), -1)

    cv2.putText(
        canvas,
        f"Gesture: {current_gesture}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    if last_action:
        cv2.putText(
            canvas,
            f"Last action: {last_action}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 255, 180),
            2,
        )
    cv2.putText(
        canvas,
        "Press 'q' to quit",
        (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
    )
    return canvas
```

- [ ] **Step 2: Commit**

```bash
git add src/gesture_tiktok/preview.py
git commit -m "feat(preview): OpenCV overlay for landmarks and gesture label"
```

---

## Task 14: Main loop

**Files:**
- Create: `src/gesture_tiktok/main.py`

- [ ] **Step 1: Implement `main`**

```python
"""Entry point — orchestrates capture → recognizer → classifier → dispatcher → preview."""
import sys

import cv2

from gesture_tiktok.actions import Action
from gesture_tiktok.capture import CameraCapture, CameraOpenError
from gesture_tiktok.classifier import Classifier
from gesture_tiktok.config import PREVIEW_WINDOW_NAME
from gesture_tiktok.dispatcher import ActionDispatcher
from gesture_tiktok.preview import render_preview
from gesture_tiktok.recognizer import ModelMissingError, RecognizerStream


def _gesture_label(result) -> str:
    if not result or not result.gestures or not result.gestures[0]:
        return "(none)"
    top = result.gestures[0][0]
    return f"{top.category_name} ({top.score:.2f})"


def main() -> int:
    classifier = Classifier()
    dispatcher = ActionDispatcher()
    last_action_label: str | None = None
    last_result = None

    try:
        with CameraCapture() as cam, RecognizerStream() as recognizer:
            for frame_bgr, t_ms in cam.frames():
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                recognizer.send(frame_rgb, t_ms)

                result = recognizer.poll()
                if result is not None:
                    last_result = result
                    action = classifier.classify(result, t_ms)
                    if action is not None:
                        dispatcher.dispatch(action)
                        last_action_label = action.name

                landmarks = (
                    last_result.hand_landmarks[0]
                    if last_result and last_result.hand_landmarks
                    else None
                )
                canvas = render_preview(
                    frame_bgr,
                    landmarks,
                    _gesture_label(last_result),
                    last_action_label,
                )
                cv2.imshow(PREVIEW_WINDOW_NAME, canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except (CameraOpenError, ModelMissingError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Confirm the entry point installs**

Run: `uv sync --all-extras` (re-syncs after script changes)
Run: `uv run gesture-tiktok --help` — this will actually try to start the app (no `--help` flag). Better: just check the script is registered:
Run: `uv run python -c "from gesture_tiktok.main import main; print(main)"`
Expected: prints `<function main at 0x...>`.

- [ ] **Step 3: Run the full test suite one more time**

Run: `uv run pytest -v`
Expected: 25 passed.

- [ ] **Step 4: Commit**

```bash
git add src/gesture_tiktok/main.py
git commit -m "feat(main): wire capture, recognizer, classifier, dispatcher, preview"
```

---

## Task 15: Manual integration verification

This is the moment of truth — no automation possible (real camera + real browser).

- [ ] **Step 1: Grant macOS permissions**

System Settings → Privacy & Security:
- **Camera**: enable for your terminal (Terminal / iTerm / VS Code).
- **Accessibility**: enable for the same app. Required for `pyautogui.press` to actually deliver key events.

If you change permissions, you may need to fully quit and reopen the terminal app.

- [ ] **Step 2: Make sure the model is downloaded**

Run: `ls -la models/gesture_recognizer.task`
Expected: a ~9 MB file. If missing, run `uv run python scripts/download_model.py`.

- [ ] **Step 3: Start the app**

Run: `uv run gesture-tiktok`
Expected: a window titled "Gesture TikTok" appears, showing your webcam feed. If a hand is in view, you'll see green skeleton lines and the gesture label updates.

- [ ] **Step 4: Open TikTok in a browser, focused**

Navigate to `https://www.tiktok.com/foryou`. Click into the page once to make sure key events reach it. Position the preview window so you can see both at once (e.g. side-by-side).

- [ ] **Step 5: Run through each gesture**

For each gesture: perform it, watch the preview label change, then watch TikTok respond.

- **✋ Open palm** → preview shows `Open_Palm (0.9x)`, "Last action: PLAY_PAUSE". TikTok pauses. Show again → resumes.
- **✌️ Victory** → "Last action: MUTE". Volume icon on TikTok toggles.
- **✊ Closed fist (hold ~1s)** → after ~800ms, "Last action: LIKE". The heart on TikTok fills red.
- **Swipe up with index finger (fast)** → "Last action: SWIPE_UP". Next video loads.
- **Swipe down with index finger (fast)** → "Last action: SWIPE_DOWN". Previous video loads.

- [ ] **Step 6: Press `q` in the preview window**

Expected: window closes cleanly, terminal returns to the prompt with exit code 0.

- [ ] **Step 7: Troubleshoot if needed**

| Symptom | Likely cause | Fix |
|---|---|---|
| Window shows feed but actions don't reach TikTok | Browser not focused, or Accessibility permission missing | Click into the browser; recheck macOS permission |
| Gesture label stays "(none)" with a hand visible | Confidence < 0.6 or the gesture isn't one of the 7 supported | Move closer / better lighting / try a clearer pose |
| `CameraOpenError` at startup | Another app holds the camera, or Camera permission missing | Quit Zoom / Photo Booth; recheck permission |
| LIKE never fires even with ✊ held | The fist may be misclassified as `None` between frames, breaking the hold timer | Hold steadier; check preview label says `Closed_Fist` continuously |
| Swipes never fire | Motion too slow, or below 15% of frame height | Move faster and across more of the frame |

---

## Task 16: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write the README**

````markdown
# Gesture TikTok

Control TikTok web with hand gestures via your webcam.

## What it does

| Gesture | TikTok action |
|---|---|
| Swipe up (index finger) | Next video |
| Swipe down (index finger) | Previous video |
| Closed fist (✊) held ~1s | Like |
| Open palm (✋) | Play / Pause |
| Victory (✌️) | Mute / Unmute |

## Setup (macOS)

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), a working webcam.

```bash
# 1. Install deps
uv sync --all-extras

# 2. Download the MediaPipe model (~9 MB, one-time)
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
````

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with setup, run, and troubleshooting"
```

---

## Done criteria

- All 25 unit tests pass (`uv run pytest`).
- `uv run gesture-tiktok` opens the preview window.
- All 5 gestures verified manually against `tiktok.com/foryou` per Task 15.
- README covers install, permissions, run, and the most common failure modes.
