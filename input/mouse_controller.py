"""Mouse controller with Bezier-curve movement and human-like jitter.

Instead of teleporting the mouse cursor, we interpolate along a cubic Bezier
curve with randomised control points and add small jitter at each step.
"""

from __future__ import annotations

import random
import time
from typing import Optional

import numpy as np
from loguru import logger

from input.input_backend import InputBackend


def _bezier_point(t: float, p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Evaluate a cubic Bezier curve at parameter *t* ∈ [0, 1]."""
    u = 1.0 - t
    return u ** 3 * p0 + 3 * u ** 2 * t * p1 + 3 * u * t ** 2 * p2 + t ** 3 * p3


def _generate_bezier_path(
    start: tuple[int, int],
    end: tuple[int, int],
    steps: int = 25,
    jitter: float = 3.0,
) -> list[tuple[int, int]]:
    """Generate a list of (x, y) points along a cubic Bezier curve.

    Two random control points add curvature so the movement doesn't look
    perfectly linear.
    """
    p0 = np.array(start, dtype=float)
    p3 = np.array(end, dtype=float)

    # Control points: offset from the straight line by a random amount
    dx = p3[0] - p0[0]
    dy = p3[1] - p0[1]
    dist = max(1.0, float(np.sqrt(dx * dx + dy * dy)))

    spread = dist * 0.3  # how far control points deviate
    p1 = p0 + np.array([dx * 0.3 + random.uniform(-spread, spread),
                         dy * 0.3 + random.uniform(-spread, spread)])
    p2 = p0 + np.array([dx * 0.7 + random.uniform(-spread, spread),
                         dy * 0.7 + random.uniform(-spread, spread)])

    path: list[tuple[int, int]] = []
    for i in range(steps + 1):
        t = i / steps
        pt = _bezier_point(t, p0, p1, p2, p3)
        # Add small per-step jitter
        jx = random.gauss(0, jitter)
        jy = random.gauss(0, jitter)
        path.append((int(pt[0] + jx), int(pt[1] + jy)))

    # Make sure the last point is *exactly* the target
    path[-1] = end
    return path


class MouseController:
    """Human-like mouse movement and clicking.

    Usage::

        mouse = MouseController(backend, speed=0.3)
        mouse.move_to(500, 400)
        mouse.click(500, 400)
    """

    def __init__(
        self,
        backend: InputBackend,
        speed: float = 0.3,
        jitter: float = 3.0,
    ) -> None:
        """
        Parameters
        ----------
        backend:
            The :class:`InputBackend` implementation to use.
        speed:
            Total movement time in seconds.
        jitter:
            Standard deviation of per-step noise (pixels).
        """
        self._backend = backend
        self._speed = speed
        self._jitter = jitter
        self._current_x: int = 0
        self._current_y: int = 0

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def move_to(self, x: int, y: int) -> None:
        """Move the mouse to (x, y) along a Bezier curve."""
        start = (self._current_x, self._current_y)
        end = (x, y)
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dist = max(1.0, float(np.sqrt(dx * dx + dy * dy)))

        # Scale steps with distance
        steps = max(10, int(dist / 10))
        path = _generate_bezier_path(start, end, steps=steps, jitter=self._jitter)

        step_delay = self._speed / len(path)
        for px, py in path:
            self._backend.move_mouse(px, py)
            time.sleep(step_delay)

        self._current_x = x
        self._current_y = y

    def click(self, x: int, y: int, button: str = "left") -> None:
        """Move to (x, y) and click."""
        self.move_to(x, y)
        time.sleep(random.uniform(0.02, 0.08))
        self._backend.mouse_down(button)
        time.sleep(random.uniform(0.03, 0.10))
        self._backend.mouse_up(button)
        logger.debug("Mouse click at ({}, {}) button={}", x, y, button)

    def right_click(self, x: int, y: int) -> None:
        """Move to (x, y) and right-click."""
        self.click(x, y, button="right")

    def double_click(self, x: int, y: int) -> None:
        """Move to (x, y) and double-click."""
        self.move_to(x, y)
        for _ in range(2):
            time.sleep(random.uniform(0.02, 0.06))
            self._backend.mouse_down("left")
            time.sleep(random.uniform(0.03, 0.08))
            self._backend.mouse_up("left")
            time.sleep(random.uniform(0.05, 0.12))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def position(self) -> tuple[int, int]:
        return (self._current_x, self._current_y)
