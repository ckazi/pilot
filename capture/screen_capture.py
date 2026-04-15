"""Fast screen capture using ``mss`` (with optional ``dxcam`` backend).

The module provides a unified ``ScreenCapture`` class that grabs frames from
a specified screen region and returns them as NumPy arrays (BGR, ready for
OpenCV).
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import mss
import numpy as np
from loguru import logger

from capture.window_manager import WindowManager, WindowRect


class ScreenCapture:
    """High-performance screen grabber.

    Parameters
    ----------
    window_manager:
        A :class:`WindowManager` instance so we know *where* to capture.
    method:
        ``"mss"`` (default) or ``"dxcam"`` (Windows-only, GPU-accelerated).
    target_fps:
        Desired capture rate.  The capture loop will sleep to stay close to
        this value when used in streaming mode.

    Usage::

        wm = WindowManager("Lineage 2")
        wm.find()
        cap = ScreenCapture(wm)
        frame = cap.grab()
        cv2.imshow("Frame", frame)
    """

    def __init__(
        self,
        window_manager: WindowManager,
        method: str = "mss",
        target_fps: int = 20,
    ) -> None:
        self._wm = window_manager
        self._method = method
        self._target_fps = target_fps
        self._frame_interval = 1.0 / target_fps
        self._last_grab_time: float = 0.0
        self._sct: Optional[mss.mss] = None
        self._dxcam_camera: object | None = None

        self._init_backend()

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------

    def _init_backend(self) -> None:
        if self._method == "mss":
            self._sct = mss.mss()
            logger.info("Screen capture backend: mss")
        elif self._method == "dxcam":
            try:
                import dxcam  # type: ignore[import-untyped]

                self._dxcam_camera = dxcam.create()
                logger.info("Screen capture backend: dxcam")
            except ImportError:
                logger.warning("dxcam not installed, falling back to mss")
                self._method = "mss"
                self._sct = mss.mss()
        else:
            raise ValueError(f"Unknown capture method: {self._method!r}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def grab(self, region: Optional[WindowRect] = None) -> np.ndarray:
        """Capture a single frame and return it as a BGR NumPy array.

        Parameters
        ----------
        region:
            Explicit region to capture.  If *None*, the game window region
            from the :class:`WindowManager` is used.
        """
        if region is None:
            if self._wm.rect is None:
                raise RuntimeError("Game window not found — call WindowManager.find() first")
            region = self._wm.rect

        if self._method == "mss":
            return self._grab_mss(region)
        else:
            return self._grab_dxcam(region)

    def grab_throttled(self, region: Optional[WindowRect] = None) -> Optional[np.ndarray]:
        """Like :meth:`grab` but respects ``target_fps`` — returns *None* if
        called faster than the desired interval.
        """
        now = time.monotonic()
        if now - self._last_grab_time < self._frame_interval:
            return None
        self._last_grab_time = now
        return self.grab(region)

    def grab_region(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        """Capture an arbitrary rectangle (absolute screen coordinates)."""
        return self.grab(WindowRect(left, top, width, height))

    def release(self) -> None:
        """Free backend resources."""
        if self._sct is not None:
            self._sct.close()
            self._sct = None
        self._dxcam_camera = None
        logger.debug("ScreenCapture resources released")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _grab_mss(self, region: WindowRect) -> np.ndarray:
        assert self._sct is not None
        monitor = region.as_mss_monitor()
        raw = self._sct.grab(monitor)
        # mss returns BGRA; drop alpha channel -> BGR for OpenCV
        frame = np.array(raw, dtype=np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def _grab_dxcam(self, region: WindowRect) -> np.ndarray:
        cam = self._dxcam_camera
        assert cam is not None
        frame = cam.grab(region=(region.left, region.top, region.right, region.bottom))  # type: ignore[union-attr]
        if frame is None:
            raise RuntimeError("dxcam returned None — is the monitor active?")
        # dxcam returns RGB
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def __del__(self) -> None:
        self.release()
