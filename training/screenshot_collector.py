"""Screenshot collector — utility for building a YOLOv8 training dataset.

Run this while playing manually:  press a hotkey to save the current game
frame to a numbered PNG file.  After collecting 200-500 screenshots, annotate
them in CVAT / LabelImg and train with ``train_yolo.py``.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from loguru import logger


def collect_screenshots(
    output_dir: str = "training/dataset/images",
    hotkey: str = "F9",
    window_title: str = "Lineage 2",
) -> None:
    """Interactive screenshot collector.

    Press *hotkey* to save the current game frame.
    Press ``Esc`` to stop.
    """
    import keyboard  # type: ignore[import-untyped]

    from capture.screen_capture import ScreenCapture
    from capture.window_manager import WindowManager

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    wm = WindowManager(window_title)
    if not wm.find():
        logger.error("Game window not found")
        return

    cap = ScreenCapture(wm)
    counter = _next_counter(out)

    logger.info("Screenshot collector ready.  Press {} to save, Esc to quit.", hotkey)
    logger.info("Saving to: {}", out.resolve())

    while True:
        if keyboard.is_pressed("esc"):
            logger.info("Stopped by user.")
            break

        if keyboard.is_pressed(hotkey):
            frame = cap.grab()
            fname = out / f"screenshot_{counter:05d}.png"
            import cv2

            cv2.imwrite(str(fname), frame)
            logger.info("Saved {}", fname.name)
            counter += 1
            time.sleep(0.3)  # debounce

        time.sleep(0.05)

    cap.release()


def _next_counter(directory: Path) -> int:
    """Find the next available counter number."""
    existing = sorted(directory.glob("screenshot_*.png"))
    if not existing:
        return 1
    last_name = existing[-1].stem  # e.g. "screenshot_00042"
    try:
        return int(last_name.split("_")[1]) + 1
    except (IndexError, ValueError):
        return len(existing) + 1


if __name__ == "__main__":
    collect_screenshots()
