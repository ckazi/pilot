"""Loot detector — finds dropped items on the ground.

Uses OpenCV template matching or colour-based heuristics to find loot icons
on the game screen after a mob is killed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from config.config_loader import Config


@dataclass
class LootItem:
    """A single detected loot drop on screen."""

    x: int
    y: int
    width: int
    height: int
    confidence: float = 1.0

    @property
    def click_point(self) -> tuple[int, int]:
        return (self.x, self.y)


class LootDetector:
    """Detects dropped items on the ground.

    Usage::

        detector = LootDetector(config)
        items = detector.detect(frame)
        for item in items:
            print(f"Loot at ({item.x}, {item.y})")
    """

    def __init__(self, config: Config) -> None:
        self._cfg = config
        self._templates: list[np.ndarray] = []
        self._load_templates()
        logger.debug("LootDetector initialised ({} templates)", len(self._templates))

    # ------------------------------------------------------------------
    # Template management
    # ------------------------------------------------------------------

    def _load_templates(self) -> None:
        """Load loot icon templates from disk (if available)."""
        template_dir = Path(__file__).parent.parent / "assets" / "loot_templates"
        if not template_dir.exists():
            logger.debug("No loot template directory at {}", template_dir)
            return
        for img_path in sorted(template_dir.glob("*.png")):
            tpl = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if tpl is not None:
                self._templates.append(tpl)
                logger.debug("Loaded loot template: {}", img_path.name)

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[LootItem]:
        """Find loot items on screen.

        If templates are available, use template matching.
        Otherwise fall back to a colour/brightness heuristic that looks for
        small bright objects near the lower portion of the screen.
        """
        if self._templates:
            return self._detect_template(frame)
        return self._detect_heuristic(frame)

    def _detect_template(self, frame: np.ndarray) -> list[LootItem]:
        """Match loaded templates against the frame."""
        items: list[LootItem] = []
        for tpl in self._templates:
            th, tw = tpl.shape[:2]
            result = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
            threshold = 0.75
            locations = np.where(result >= threshold)
            for pt in zip(*locations[::-1]):
                items.append(
                    LootItem(
                        x=int(pt[0]) + tw // 2,
                        y=int(pt[1]) + th // 2,
                        width=tw,
                        height=th,
                        confidence=float(result[pt[1], pt[0]]),
                    )
                )
        # Deduplicate close detections
        items = self._nms(items, distance=30)
        logger.debug("Template detector found {} items", len(items))
        return items

    def _detect_heuristic(self, frame: np.ndarray) -> list[LootItem]:
        """Heuristic: look for small bright blobs in the ground area.

        This is very rough and works best with the ``pickup`` hotkey
        approach rather than clicking individual items.
        """
        h, w = frame.shape[:2]
        # Scan the lower 40% of the screen (ground area)
        ground = frame[int(h * 0.6) :, :]
        y_offset = int(h * 0.6)

        hsv = cv2.cvtColor(ground, cv2.COLOR_BGR2HSV)
        # Look for bright, saturated pixels (item glow)
        mask = cv2.inRange(
            hsv,
            np.array([0, 0, 200], dtype=np.uint8),
            np.array([180, 60, 255], dtype=np.uint8),
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        items: list[LootItem] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 50 or area > 5000:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            items.append(
                LootItem(
                    x=x + bw // 2,
                    y=y + bh // 2 + y_offset,
                    width=bw,
                    height=bh,
                )
            )

        logger.debug("Heuristic loot detector found {} blobs", len(items))
        return items

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _nms(items: list[LootItem], distance: int = 30) -> list[LootItem]:
        """Simple distance-based non-maximum suppression."""
        if not items:
            return items
        items.sort(key=lambda i: -i.confidence)
        keep: list[LootItem] = []
        for item in items:
            if all(
                abs(item.x - k.x) > distance or abs(item.y - k.y) > distance
                for k in keep
            ):
                keep.append(item)
        return keep
