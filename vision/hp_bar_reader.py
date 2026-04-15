"""HP / MP / CP bar reader using OpenCV HSV colour filtering.

The bars are located at fixed UI positions (configured in ``settings.yaml``).
A 1-pixel-high strip is sampled and the percentage of coloured pixels gives
the current fill level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from config.config_loader import Config


@dataclass
class BarReading:
    """Result of reading a single bar."""

    percent: float  # 0.0 – 100.0
    raw_pixels: int  # number of coloured pixels
    total_pixels: int  # total width

    @property
    def is_empty(self) -> bool:
        return self.percent < 1.0

    @property
    def is_full(self) -> bool:
        return self.percent > 98.0


# HSV colour ranges for bar types
_HP_RED_LOWER = np.array([0, 100, 100], dtype=np.uint8)
_HP_RED_UPPER = np.array([10, 255, 255], dtype=np.uint8)
_HP_RED_LOWER2 = np.array([160, 100, 100], dtype=np.uint8)
_HP_RED_UPPER2 = np.array([180, 255, 255], dtype=np.uint8)

_MP_BLUE_LOWER = np.array([100, 80, 80], dtype=np.uint8)
_MP_BLUE_UPPER = np.array([130, 255, 255], dtype=np.uint8)

_CP_YELLOW_LOWER = np.array([15, 80, 80], dtype=np.uint8)
_CP_YELLOW_UPPER = np.array([35, 255, 255], dtype=np.uint8)


def _read_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    lower1: np.ndarray,
    upper1: np.ndarray,
    lower2: Optional[np.ndarray] = None,
    upper2: Optional[np.ndarray] = None,
) -> BarReading:
    """Extract a bar region and measure its fill percentage."""
    # Clamp to frame boundaries
    fh, fw = frame.shape[:2]
    x = max(0, x)
    y = max(0, y)
    x2 = min(fw, x + width)
    y2 = min(fh, y + height)
    if x2 <= x or y2 <= y:
        return BarReading(percent=0.0, raw_pixels=0, total_pixels=max(1, width))

    # Sample a horizontal strip from the middle of the bar
    mid_y = (y + y2) // 2
    strip = frame[mid_y : mid_y + 1, x:x2]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, lower1, upper1)
    if lower2 is not None and upper2 is not None:
        mask |= cv2.inRange(hsv, lower2, upper2)

    coloured = int(cv2.countNonZero(mask))
    total = x2 - x
    pct = (coloured / total * 100.0) if total > 0 else 0.0
    return BarReading(percent=pct, raw_pixels=coloured, total_pixels=total)


class HPBarReader:
    """Reads player and target HP / MP / CP bars from a game screenshot.

    Usage::

        reader = HPBarReader(config)
        player_hp = reader.read_player_hp(frame)
        target_hp = reader.read_target_hp(frame)
        print(f"Player HP: {player_hp.percent:.1f}%")
    """

    def __init__(self, config: Config) -> None:
        self._cfg = config
        # Player bars
        self._player_hp = self._bar_coords("ui.player_hp_bar")
        self._player_mp = self._bar_coords("ui.player_mp_bar")
        # Target bar
        self._target_hp = self._bar_coords("ui.target_hp_bar")
        logger.debug("HPBarReader initialised")

    def _bar_coords(self, key: str) -> dict[str, int]:
        """Read bar coordinates from config, with safe defaults."""
        return {
            "x": self._cfg.get(f"{key}.x", 0),
            "y": self._cfg.get(f"{key}.y", 0),
            "width": self._cfg.get(f"{key}.width", 200),
            "height": self._cfg.get(f"{key}.height", 16),
        }

    # ------------------------------------------------------------------
    # Player bars
    # ------------------------------------------------------------------

    def read_player_hp(self, frame: np.ndarray) -> BarReading:
        """Read the player's HP bar."""
        b = self._player_hp
        return _read_bar(
            frame, b["x"], b["y"], b["width"], b["height"],
            _HP_RED_LOWER, _HP_RED_UPPER,
            _HP_RED_LOWER2, _HP_RED_UPPER2,
        )

    def read_player_mp(self, frame: np.ndarray) -> BarReading:
        """Read the player's MP bar."""
        b = self._player_mp
        return _read_bar(
            frame, b["x"], b["y"], b["width"], b["height"],
            _MP_BLUE_LOWER, _MP_BLUE_UPPER,
        )

    # ------------------------------------------------------------------
    # Target bar
    # ------------------------------------------------------------------

    def read_target_hp(self, frame: np.ndarray) -> BarReading:
        """Read the selected target's HP bar."""
        b = self._target_hp
        return _read_bar(
            frame, b["x"], b["y"], b["width"], b["height"],
            _HP_RED_LOWER, _HP_RED_UPPER,
            _HP_RED_LOWER2, _HP_RED_UPPER2,
        )

    def has_target(self, frame: np.ndarray) -> bool:
        """Heuristic: a target is selected if there's *any* colour in the
        target HP bar region."""
        reading = self.read_target_hp(frame)
        return reading.raw_pixels > 3  # a few pixels threshold

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def read_all(self, frame: np.ndarray) -> dict[str, BarReading]:
        """Read all bars at once."""
        return {
            "player_hp": self.read_player_hp(frame),
            "player_mp": self.read_player_mp(frame),
            "target_hp": self.read_target_hp(frame),
        }
