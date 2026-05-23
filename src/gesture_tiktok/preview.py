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
