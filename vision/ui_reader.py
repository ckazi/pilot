"""UI state reader — determines high-level game state from the screen.

Detects:
- Whether a target is currently selected
- Whether the character is dead
- Whether a system/dialog window is open
- Chat message scanning (optional)
"""

from __future__ import annotations

import cv2
import numpy as np
from loguru import logger

from config.config_loader import Config
from vision.hp_bar_reader import HPBarReader


class UIReader:
    """Reads game UI state from a screenshot.

    Usage::

        reader = UIReader(config)
        state = reader.read(frame)
        if state.is_dead:
            print("Character died!")
    """

    def __init__(self, config: Config) -> None:
        self._cfg = config
        self._hp_reader = HPBarReader(config)

        # Target window region — if the area around the target bar has
        # specific UI elements, their presence indicates a target is selected.
        self._target_region = {
            "x": config.get("ui.target_window.x", 0),
            "y": config.get("ui.target_window.y", 0),
            "w": config.get("ui.target_window.width", 250),
            "h": config.get("ui.target_window.height", 80),
        }
        logger.debug("UIReader initialised")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def has_target(self, frame: np.ndarray) -> bool:
        """Return *True* if a mob/NPC/player is targeted."""
        return self._hp_reader.has_target(frame)

    def is_dead(self, frame: np.ndarray) -> bool:
        """Return *True* if the player character appears dead.

        Heuristic: HP bar is empty AND a large dark overlay (death screen)
        covers a significant portion of the centre.
        """
        hp = self._hp_reader.read_player_hp(frame)
        if not hp.is_empty:
            return False

        # Check for death-screen overlay: the centre of the screen should
        # become significantly darker than usual.
        h, w = frame.shape[:2]
        centre = frame[h // 3 : 2 * h // 3, w // 4 : 3 * w // 4]
        mean_brightness = float(np.mean(cv2.cvtColor(centre, cv2.COLOR_BGR2GRAY)))
        return mean_brightness < 40  # very dark → likely death screen

    def is_target_dead(self, frame: np.ndarray) -> bool:
        """Return *True* if the target's HP bar is empty (mob dead)."""
        hp = self._hp_reader.read_target_hp(frame)
        return hp.is_empty

    def target_hp_percent(self, frame: np.ndarray) -> float:
        """Shortcut for the target's HP percentage (0-100)."""
        return self._hp_reader.read_target_hp(frame).percent

    def player_hp_percent(self, frame: np.ndarray) -> float:
        """Shortcut for the player's HP percentage (0-100)."""
        return self._hp_reader.read_player_hp(frame).percent

    def player_mp_percent(self, frame: np.ndarray) -> float:
        """Shortcut for the player's MP percentage (0-100)."""
        return self._hp_reader.read_player_mp(frame).percent

    def detect_dialog(self, frame: np.ndarray) -> bool:
        """Rough heuristic: check for a large bright rectangular UI dialog
        in the centre of the screen (e.g., NPC dialog, system message).

        Works by looking for a high-contrast rectangular contour.
        """
        h, w = frame.shape[:2]
        centre = frame[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        gray = cv2.cvtColor(centre, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > (h * w * 0.05):  # > 5% of centre region
                return True
        return False

    def detect_other_player(self, frame: np.ndarray) -> bool:
        """Heuristic: look for coloured player names (typically non-white
        text above characters).

        Players can have purple, red, or blue names depending on PK/clan
        status.  We look for coloured text-like shapes in the upper-middle
        portion of the screen.
        """
        h, w = frame.shape[:2]
        scan_zone = frame[h // 4 : h // 2, w // 4 : 3 * w // 4]
        hsv = cv2.cvtColor(scan_zone, cv2.COLOR_BGR2HSV)

        # Purple names (PK)
        mask_purple = cv2.inRange(
            hsv,
            np.array([120, 60, 100], dtype=np.uint8),
            np.array([160, 255, 255], dtype=np.uint8),
        )
        # Light-blue clan names
        mask_blue = cv2.inRange(
            hsv,
            np.array([90, 60, 150], dtype=np.uint8),
            np.array([110, 255, 255], dtype=np.uint8),
        )

        combined = mask_purple | mask_blue
        coloured_pixels = int(cv2.countNonZero(combined))
        # Small cluster ≥ 50 px is enough to be suspicious
        return coloured_pixels >= 50
