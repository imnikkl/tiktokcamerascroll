"""One-shot fetcher for the MediaPipe Gesture Recognizer model.

Run once after `uv sync`:
    uv run python scripts/download_model.py
"""
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi

from gesture_tiktok.config import MODEL_PATH, MODEL_URL


def main() -> int:
    dest = Path(MODEL_PATH)
    if dest.exists():
        print(f"Model already present at {dest} ({dest.stat().st_size} bytes).")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_URL}\n  → {dest}")
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=ssl_ctx) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)
    print(f"Done ({dest.stat().st_size} bytes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
