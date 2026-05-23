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
