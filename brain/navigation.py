"""Navigation — movement along waypoints with stuck detection.

Reads the minimap to determine position, clicks in the direction of the
next waypoint, and detects when the character is stuck.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from brain.state_machine import BotState
from capture.screen_capture import ScreenCapture
from config.config_loader import Config
from input.mouse_controller import MouseController
from vision.minimap_reader import MinimapReader


@dataclass
class Waypoint:
    """A single navigation waypoint."""

    id: int
    x: int
    y: int
    action: str = "search"  # search | wait | skip
    description: str = ""


class Navigation:
    """Waypoint-based navigation through catacombs.

    Usage::

        nav = Navigation(config, capture, minimap, mouse)
        nav.load_route()
        next_state = nav.move_to_next()
    """

    def __init__(
        self,
        config: Config,
        capture: ScreenCapture,
        minimap: MinimapReader,
        mouse: MouseController,
    ) -> None:
        self._cfg = config
        self._capture = capture
        self._minimap = minimap
        self._mouse = mouse

        self._waypoints: list[Waypoint] = []
        self._current_wp_index: int = 0
        self._loop: bool = True

        self._stuck_timeout: float = config.get("navigation.stuck_timeout", 5.0)
        self._last_move_time: float = time.monotonic()
        self._last_position: Optional[tuple[int, int]] = None

        self._load_route()

    # ------------------------------------------------------------------
    # Route loading
    # ------------------------------------------------------------------

    def _load_route(self) -> None:
        """Load waypoints from the configured route file."""
        route_data = self._cfg.load_route()
        self._loop = route_data.get("loop", True)
        for wp_data in route_data.get("waypoints", []):
            self._waypoints.append(
                Waypoint(
                    id=wp_data.get("id", 0),
                    x=wp_data.get("x", 0),
                    y=wp_data.get("y", 0),
                    action=wp_data.get("action", "search"),
                    description=wp_data.get("description", ""),
                )
            )
        logger.info("Loaded {} waypoints (loop={})", len(self._waypoints), self._loop)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def move_to_next(self) -> Optional[BotState]:
        """Move towards the next waypoint.

        Returns ``BotState.SEARCHING`` when we arrive at the waypoint,
        or *None* if still moving.
        """
        if not self._waypoints:
            logger.warning("No waypoints loaded — staying in SEARCHING")
            return BotState.SEARCHING

        target = self._waypoints[self._current_wp_index]
        frame = self._capture.grab()

        # Read current position from minimap
        pos = self._minimap.read_position(frame)

        # Check for stuck
        if self._is_stuck(pos):
            logger.warning("Stuck detected — random movement")
            self._unstick()
            return None

        # Check if we arrived
        if pos is not None and self._is_near(pos.x, pos.y, target.x, target.y, threshold=8):
            logger.info("Arrived at waypoint {} ({})", target.id, target.description)
            self._advance_waypoint()
            return BotState.SEARCHING

        # Click towards waypoint
        self._click_towards(target.x, target.y, frame)
        time.sleep(random.uniform(0.5, 1.0))
        return None

    def reset(self) -> None:
        """Reset to the first waypoint."""
        self._current_wp_index = 0

    @property
    def current_waypoint(self) -> Optional[Waypoint]:
        if not self._waypoints:
            return None
        return self._waypoints[self._current_wp_index]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _advance_waypoint(self) -> None:
        self._current_wp_index += 1
        if self._current_wp_index >= len(self._waypoints):
            if self._loop:
                self._current_wp_index = 0
                logger.info("Route loop — back to waypoint 0")
            else:
                self._current_wp_index = len(self._waypoints) - 1
                logger.info("Route ended — staying at last waypoint")

    def _is_near(self, x1: int, y1: int, x2: int, y2: int, threshold: int = 8) -> bool:
        return abs(x1 - x2) < threshold and abs(y1 - y2) < threshold

    def _is_stuck(self, pos: object) -> bool:
        """Determine if the character hasn't moved for too long."""
        if pos is None:
            return False
        current = (pos.x, pos.y)  # type: ignore[attr-defined]
        now = time.monotonic()

        if self._last_position is not None:
            if self._is_near(current[0], current[1], self._last_position[0], self._last_position[1], threshold=3):
                if now - self._last_move_time > self._stuck_timeout:
                    return True
            else:
                self._last_move_time = now

        self._last_position = current
        return False

    def _unstick(self) -> None:
        """Random movement to try to break free from obstacles."""
        frame = self._capture.grab()
        h, w = frame.shape[:2]
        rand_x = w // 2 + random.randint(-300, 300)
        rand_y = h // 2 + random.randint(-200, 200)
        self._mouse.click(rand_x, rand_y)
        time.sleep(random.uniform(1.0, 2.0))
        self._last_move_time = time.monotonic()

    def _click_towards(self, target_x: int, target_y: int, frame: np.ndarray) -> None:
        """Click on the game screen in the direction of a minimap target.

        We translate the minimap-space direction vector into a screen-space
        click offset from the character (screen centre).
        """
        direction = self._minimap.get_direction_to(target_x, target_y, frame)
        if direction is None:
            # Fallback: click forward
            h, w = frame.shape[:2]
            self._mouse.click(w // 2 + random.randint(-50, 50), h // 2 - 100)
            return

        dx, dy = direction
        h, w = frame.shape[:2]
        # Scale direction to a screen click (200-400 px from centre)
        scale = random.randint(200, 400)
        click_x = int(w // 2 + dx * scale)
        click_y = int(h // 2 + dy * scale)

        # Clamp to screen
        click_x = max(50, min(w - 50, click_x))
        click_y = max(50, min(h - 50, click_y))

        self._mouse.click(click_x, click_y)


# ------------------------------------------------------------------
# Route recorder utility
# ------------------------------------------------------------------


class RouteRecorder:
    """Records waypoints from the minimap while the player walks manually.

    Usage::

        rec = RouteRecorder(capture, minimap, interval=2.0)
        rec.start()       # records in background
        # ... player walks ...
        rec.stop()
        rec.save("config/my_route.json")
    """

    def __init__(
        self,
        capture: ScreenCapture,
        minimap: MinimapReader,
        interval: float = 2.0,
    ) -> None:
        self._capture = capture
        self._minimap = minimap
        self._interval = interval
        self._points: list[dict[str, int | str]] = []
        self._running = False

    def record_once(self) -> bool:
        """Record a single waypoint. Returns True if recorded."""
        frame = self._capture.grab()
        pos = self._minimap.read_position(frame)
        if pos is None:
            return False
        wp = {
            "id": len(self._points) + 1,
            "x": pos.x,
            "y": pos.y,
            "action": "search",
            "description": f"Point {len(self._points) + 1}",
        }
        # Skip duplicates
        if self._points:
            last = self._points[-1]
            if abs(last["x"] - pos.x) < 3 and abs(last["y"] - pos.y) < 3:  # type: ignore[operator]
                return False
        self._points.append(wp)
        logger.info("Recorded waypoint {} at ({}, {})", wp["id"], pos.x, pos.y)
        return True

    def save(self, path: str | Path) -> None:
        """Save recorded waypoints to a JSON file."""
        data = {
            "name": "Recorded Route",
            "description": "Route recorded by RouteRecorder",
            "loop": True,
            "waypoints": self._points,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        logger.info("Route saved to {} ({} waypoints)", path, len(self._points))

    @property
    def waypoints(self) -> list[dict[str, int | str]]:
        return list(self._points)

    def clear(self) -> None:
        self._points.clear()
