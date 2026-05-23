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
