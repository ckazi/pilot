"""Combat logic — drives the Spoil → Attack → Sweep cycle.

This module is the *brain* of the bot: it reads game state via vision
modules and issues commands via input controllers.
"""

from __future__ import annotations

import random
import time
from typing import Optional

import numpy as np
from loguru import logger

from brain.state_machine import BotState, StateMachine
from capture.screen_capture import ScreenCapture
from config.config_loader import Config
from input.keyboard_controller import KeyboardController
from input.mouse_controller import MouseController
from vision.hp_bar_reader import HPBarReader
from vision.loot_detector import LootDetector
from vision.mob_detector import Detection, MobDetector
from vision.ui_reader import UIReader


class CombatLogic:
    """Coordinates targeting, spoiling, attacking, sweeping, and looting.

    Each public method is designed to be called from a :class:`StateMachine`
    handler and returns the next :class:`BotState` (or *None* to stay in
    the current state).

    Usage::

        combat = CombatLogic(config, capture, mob_det, loot_det,
                             hp_reader, ui_reader, mouse, keyboard)

        # Inside the FSM handler for SEARCHING:
        next_state = combat.search_for_mob()
    """

    def __init__(
        self,
        config: Config,
        capture: ScreenCapture,
        mob_detector: MobDetector,
        loot_detector: LootDetector,
        hp_reader: HPBarReader,
        ui_reader: UIReader,
        mouse: MouseController,
        keyboard: KeyboardController,
    ) -> None:
        self._cfg = config
        self._capture = capture
        self._mob_detector = mob_detector
        self._loot_detector = loot_detector
        self._hp_reader = hp_reader
        self._ui_reader = ui_reader
        self._mouse = mouse
        self._kb = keyboard

        # Tuning
        self._spoil_first: bool = config.get("combat.spoil_first", True)
        self._hp_pot_thresh: float = config.get("combat.hp_potion_threshold", 70)
        self._mp_pot_thresh: float = config.get("combat.mp_potion_threshold", 30)

        # Tracking
        self._target_attempts: int = 0
        self._search_rotations: int = 0
        self._last_detection: Optional[Detection] = None
        self._combat_start: float = 0.0

        logger.info("CombatLogic initialised (spoil_first={})", self._spoil_first)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _grab(self) -> np.ndarray:
        """Capture a frame."""
        return self._capture.grab()

    def _check_self_heal(self, frame: np.ndarray) -> None:
        """Use healing potion / skill if HP or MP is low."""
        hp = self._hp_reader.read_player_hp(frame).percent
        mp = self._hp_reader.read_player_mp(frame).percent

        if hp < self._hp_pot_thresh:
            logger.info("HP low ({:.0f}%) — using self heal", hp)
            self._kb.press_skill("self_heal")
            time.sleep(random.uniform(0.3, 0.6))

    # ------------------------------------------------------------------
    # SEARCHING
    # ------------------------------------------------------------------

    def search_for_mob(self) -> Optional[BotState]:
        """Look for mobs on the current screen.

        Returns TARGETING if a mob is found, MOVING if too many rotations
        have passed without finding anything, or None to stay in SEARCHING.
        """
        frame = self._grab()

        # Safety checks
        if self._ui_reader.is_dead(frame):
            return BotState.DEAD
        if self._ui_reader.detect_other_player(frame):
            return BotState.SAFETY

        detections = self._mob_detector.detect(frame)
        if detections:
            self._last_detection = detections[0]
            self._target_attempts = 0
            logger.info("Mob found at ({}, {})", detections[0].x, detections[0].y)
            return BotState.TARGETING

        # No mob visible — rotate camera
        self._search_rotations += 1
        max_rotations = self._cfg.get("navigation.search_rotations", 5)
        if self._search_rotations >= max_rotations:
            self._search_rotations = 0
            return BotState.MOVING

        # Rotate camera (hold right-click and drag)
        self._rotate_camera()
        return None

    def _rotate_camera(self) -> None:
        """Rotate the camera by dragging with right mouse button."""
        frame = self._grab()
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2

        start_x = cx + random.randint(-50, 50)
        end_x = start_x + random.randint(200, 400) * random.choice([-1, 1])

        self._mouse.move_to(start_x, cy)
        time.sleep(0.05)
        self._mouse._backend.mouse_down("right")
        time.sleep(0.05)
        self._mouse.move_to(end_x, cy)
        time.sleep(0.05)
        self._mouse._backend.mouse_up("right")
        time.sleep(random.uniform(0.2, 0.5))

    # ------------------------------------------------------------------
    # TARGETING
    # ------------------------------------------------------------------

    def target_mob(self) -> Optional[BotState]:
        """Click on the detected mob to select it.

        Returns SPOILING if target acquired, SEARCHING if we gave up.
        """
        if self._last_detection is None:
            return BotState.SEARCHING

        det = self._last_detection
        click_x, click_y = det.click_point
        self._mouse.click(click_x, click_y)
        time.sleep(random.uniform(0.3, 0.6))

        frame = self._grab()
        if self._ui_reader.has_target(frame):
            logger.info("Target acquired")
            self._target_attempts = 0
            self._combat_start = time.monotonic()
            if self._spoil_first:
                return BotState.SPOILING
            return BotState.ATTACKING

        self._target_attempts += 1
        if self._target_attempts >= 3:
            logger.warning("Failed to target mob after 3 attempts")
            self._target_attempts = 0
            return BotState.SEARCHING

        return None  # retry

    # ------------------------------------------------------------------
    # SPOILING
    # ------------------------------------------------------------------

    def cast_spoil(self) -> Optional[BotState]:
        """Cast the Spoil skill on the selected target.

        Returns ATTACKING after the skill fires.
        """
        frame = self._grab()
        if self._ui_reader.is_dead(frame):
            return BotState.DEAD
        if not self._ui_reader.has_target(frame):
            return BotState.SEARCHING

        self._kb.press_skill_and_wait("spoil")
        logger.info("Spoil cast")
        return BotState.ATTACKING

    # ------------------------------------------------------------------
    # ATTACKING
    # ------------------------------------------------------------------

    def attack(self) -> Optional[BotState]:
        """Auto-attack the target.  Checks for target death each tick.

        Returns SWEEPING when target HP reaches 0.
        """
        frame = self._grab()

        if self._ui_reader.is_dead(frame):
            return BotState.DEAD

        # Check self-heal
        self._check_self_heal(frame)

        if not self._ui_reader.has_target(frame):
            # Target disappeared (ran away or deselected)
            return BotState.SEARCHING

        if self._ui_reader.is_target_dead(frame):
            logger.info("Target dead — switching to sweep")
            return BotState.SWEEPING

        # Keep attacking
        self._kb.press_skill("attack")
        time.sleep(random.uniform(0.8, 1.5))
        return None

    # ------------------------------------------------------------------
    # SWEEPING
    # ------------------------------------------------------------------

    def sweep(self) -> Optional[BotState]:
        """Cast Sweeper on the dead mob, then move to looting.

        Returns LOOTING after the sweep.
        """
        self._kb.press_skill_and_wait("sweep")
        logger.info("Sweep cast")
        return BotState.LOOTING

    # ------------------------------------------------------------------
    # LOOTING
    # ------------------------------------------------------------------

    def loot(self) -> Optional[BotState]:
        """Pick up loot from the ground.

        Uses the pickup hotkey repeatedly, then checks for remaining items.
        Returns SEARCHING when done.
        """
        # Press pickup key a few times
        for _ in range(random.randint(2, 4)):
            self._kb.press_skill("pickup")
            time.sleep(random.uniform(0.3, 0.6))

        # Optional: check for visible loot via detector
        frame = self._grab()
        items = self._loot_detector.detect(frame)
        if items:
            for item in items[:3]:  # pick up to 3 visible items
                self._mouse.click(item.x, item.y)
                time.sleep(random.uniform(0.3, 0.5))

        combat_duration = time.monotonic() - self._combat_start
        logger.info("Combat cycle done in {:.1f}s", combat_duration)
        return BotState.SEARCHING
