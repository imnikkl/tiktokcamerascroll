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
