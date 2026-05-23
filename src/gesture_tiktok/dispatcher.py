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
