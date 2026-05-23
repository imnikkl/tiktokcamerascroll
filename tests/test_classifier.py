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
