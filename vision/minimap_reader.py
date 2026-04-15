"""Minimap reader — extracts character position from the in-game minimap.

Uses a combination of:
- Position dot detection (the player marker is usually a bright arrow/dot)
- Template matching for known landmarks (optional)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from config.config_loader import Config


@dataclass
class MinimapPosition:
    """Estimated position on the minimap (in pixel coordinates relative
    to the minimap crop)."""

    x: int
    y: int
    confidence: float = 1.0

    def distance_to(self, other: MinimapPosition) -> float:
        return float(np.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2))


class MinimapReader:
    """Reads the player's position from the minimap region.

    Usage::

        reader = MinimapReader(config)
        pos = reader.read_position(frame)
        if pos:
            print(f"Player at minimap ({pos.x}, {pos.y})")
    """

    def __init__(self, config: Config) -> None:
        self._cfg = config
        self._region = {
            "x": config.get("ui.minimap.x", 1720),
            "y": config.get("ui.minimap.y", 0),
            "w": config.get("ui.minimap.width", 200),
            "h": config.get("ui.minimap.height", 200),
        }
        self._last_position: Optional[MinimapPosition] = None
        logger.debug("MinimapReader region: {}", self._region)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def read_position(self, frame: np.ndarray) -> Optional[MinimapPosition]:
        """Detect the player marker on the minimap and return its position."""
        crop = self._crop_minimap(frame)
        if crop is None:
            return self._last_position

        pos = self._find_player_marker(crop)
        if pos is not None:
            self._last_position = pos
        return pos

    def has_moved(self, frame: np.ndarray, threshold: float = 3.0) -> bool:
        """Return *True* if the player has moved compared to the last reading."""
        prev = self._last_position
        current = self.read_position(frame)
        if prev is None or current is None:
            return False
        return prev.distance_to(current) > threshold

    def get_direction_to(
        self, target_x: int, target_y: int, frame: np.ndarray
    ) -> Optional[tuple[float, float]]:
        """Return a normalised (dx, dy) vector from current position to
        *target* on the minimap.  Returns *None* if position is unknown."""
        pos = self.read_position(frame)
        if pos is None:
            return None
        dx = target_x - pos.x
        dy = target_y - pos.y
        dist = max(1.0, float(np.sqrt(dx * dx + dy * dy)))
        return (dx / dist, dy / dist)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _crop_minimap(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Extract the minimap region from the full frame."""
        r = self._region
        fh, fw = frame.shape[:2]
        x2 = min(fw, r["x"] + r["w"])
        y2 = min(fh, r["y"] + r["h"])
        if r["x"] >= fw or r["y"] >= fh:
            return None
        return frame[r["y"] : y2, r["x"] : x2]

    def _find_player_marker(self, minimap: np.ndarray) -> Optional[MinimapPosition]:
        """Find the bright player arrow/dot on the minimap.

        The player marker in L2 is typically a white or bright-yellow
        arrow in the centre-ish area of the minimap.
        """
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)

        # Very bright, low-saturation pixels (white marker)
        mask_white = cv2.inRange(
            hsv,
            np.array([0, 0, 230], dtype=np.uint8),
            np.array([180, 40, 255], dtype=np.uint8),
        )
        # Bright yellow/green arrow variant
        mask_yellow = cv2.inRange(
            hsv,
            np.array([20, 100, 200], dtype=np.uint8),
            np.array([40, 255, 255], dtype=np.uint8),
        )
        mask = mask_white | mask_yellow

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # Pick the contour closest to the centre of the minimap
        mh, mw = minimap.shape[:2]
        cx, cy = mw // 2, mh // 2
        best = None
        best_dist = float("inf")
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 5 or area > 500:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            px = int(M["m10"] / M["m00"])
            py = int(M["m01"] / M["m00"])
            dist = (px - cx) ** 2 + (py - cy) ** 2
            if dist < best_dist:
                best_dist = dist
                best = MinimapPosition(x=px, y=py)

        return best
