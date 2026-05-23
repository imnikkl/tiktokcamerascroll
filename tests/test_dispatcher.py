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
