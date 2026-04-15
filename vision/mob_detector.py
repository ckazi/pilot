"""Mob detector — finds targetable mobs on screen.

Two detection backends:

1. **OpenCV** (default): finds white mob name-text via thresholding +
   morphology + contour analysis.
2. **YOLOv8** (optional): runs a custom-trained YOLO model for object
   detection.

The public API is the same regardless of backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np
from loguru import logger

from config.config_loader import Config


@dataclass
class Detection:
    """A single detected object on screen."""

    x: int  # centre x
    y: int  # centre y
    width: int
    height: int
    confidence: float = 1.0
    label: str = "mob"

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """(x1, y1, x2, y2) bounding box."""
        return (
            self.x - self.width // 2,
            self.y - self.height // 2,
            self.x + self.width // 2,
            self.y + self.height // 2,
        )

    @property
    def click_point(self) -> tuple[int, int]:
        """Where to click to target this mob (slightly below name text)."""
        return (self.x, self.y + self.height // 2 + 20)


class MobDetector:
    """Detects mobs visible on the game screen.

    Usage::

        detector = MobDetector(config)
        detections = detector.detect(frame)
        for d in detections:
            print(f"Mob at ({d.x}, {d.y})  conf={d.confidence:.2f}")
    """

    def __init__(self, config: Config) -> None:
        self._cfg = config
        self._mode: str = config.get("detection.mode", "opencv")
        self._confidence_threshold: float = config.get("detection.confidence", 0.65)

        # Zone to mask out the player's own name so we don't target ourselves
        self._own_name_zone = (
            config.get("ui.character_name_zone.x", 900),
            config.get("ui.character_name_zone.y", 450),
            config.get("ui.character_name_zone.width", 120),
            config.get("ui.character_name_zone.height", 30),
        )

        # YOLOv8 model (loaded lazily)
        self._yolo_model: object | None = None

        if self._mode == "yolov8":
            self._load_yolo()

        logger.info("MobDetector mode={}", self._mode)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect mobs in *frame* and return a list of detections."""
        if self._mode == "opencv":
            return self._detect_opencv(frame)
        elif self._mode == "yolov8":
            return self._detect_yolo(frame)
        else:
            logger.error("Unknown detection mode: {}", self._mode)
            return []

    # ------------------------------------------------------------------
    # OpenCV backend
    # ------------------------------------------------------------------

    def _detect_opencv(self, frame: np.ndarray) -> list[Detection]:
        """Find mobs by locating white name-text above their heads.

        Pipeline:
        1. Convert to grayscale
        2. Mask out own character name zone
        3. Threshold to isolate near-white pixels (brightness > 250)
        4. Morphological close → erode → dilate to merge letters
        5. Find contours — each is a candidate mob name
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Mask own name
        nx, ny, nw, nh = self._own_name_zone
        gray[ny : ny + nh, nx : nx + nw] = 0

        # Threshold: keep only very bright (white) pixels
        _, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY)

        # Morphology: close small gaps between letters, then clean
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 5))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

        kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        eroded = cv2.erode(closed, kernel_erode, iterations=1)

        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        dilated = cv2.dilate(eroded, kernel_dilate, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[Detection] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Filter: mob names are typically 40–250 px wide, 8–25 px tall
            if w < 30 or w > 300 or h < 5 or h > 40:
                continue
            # Filter: ignore detections near screen edges (UI bars)
            fh, fw = frame.shape[:2]
            if y < 30 or y > fh - 30:
                continue
            cx = x + w // 2
            cy = y + h // 2
            detections.append(Detection(x=cx, y=cy, width=w, height=h))

        # Sort by distance to screen centre (prefer closer mobs)
        fh, fw = frame.shape[:2]
        screen_cx, screen_cy = fw // 2, fh // 2
        detections.sort(key=lambda d: (d.x - screen_cx) ** 2 + (d.y - screen_cy) ** 2)

        logger.debug("OpenCV detector found {} candidates", len(detections))
        return detections

    # ------------------------------------------------------------------
    # YOLOv8 backend
    # ------------------------------------------------------------------

    def _load_yolo(self) -> None:
        """Lazily load the YOLOv8 model."""
        model_path = self._cfg.get("detection.yolo_model", "training/best.pt")
        try:
            from ultralytics import YOLO  # type: ignore[import-untyped]

            self._yolo_model = YOLO(model_path)
            logger.info("YOLOv8 model loaded from {}", model_path)
        except ImportError:
            logger.error("ultralytics is not installed — cannot use YOLOv8 mode")
            self._mode = "opencv"
        except Exception as exc:
            logger.error("Failed to load YOLO model: {}", exc)
            self._mode = "opencv"

    def _detect_yolo(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLOv8 inference on *frame*."""
        if self._yolo_model is None:
            return self._detect_opencv(frame)

        results = self._yolo_model.predict(  # type: ignore[union-attr]
            source=frame,
            conf=self._confidence_threshold,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = result.names.get(cls_id, "unknown")
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                detections.append(
                    Detection(
                        x=cx, y=cy,
                        width=x2 - x1, height=y2 - y1,
                        confidence=conf, label=label,
                    )
                )

        # Only keep mob-like classes
        mob_labels = {"mob", "monster", "enemy"}
        detections = [d for d in detections if d.label in mob_labels]
        detections.sort(key=lambda d: -d.confidence)
        logger.debug("YOLO detector found {} mobs", len(detections))
        return detections
