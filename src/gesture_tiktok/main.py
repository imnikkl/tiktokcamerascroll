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
