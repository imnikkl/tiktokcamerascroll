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
