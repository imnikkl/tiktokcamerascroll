"""One-shot fetcher for the MediaPipe Gesture Recognizer model.

Run once after `uv sync`:
    uv run python scripts/download_model.py
"""
import sys
import urllib.request
from pathlib import Path

from gesture_tiktok.config import MODEL_PATH, MODEL_URL


def main() -> int:
    dest = Path(MODEL_PATH)
    if dest.exists():
        print(f"Model already present at {dest} ({dest.stat().st_size} bytes).")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_URL}\n  → {dest}")
    urllib.request.urlretrieve(MODEL_URL, dest)
    print(f"Done ({dest.stat().st_size} bytes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
