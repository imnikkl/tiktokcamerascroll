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
