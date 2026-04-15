"""Safety module — anti-detection features and emergency handling.

Provides:
- Randomised AFK pauses
- Player detection → automatic pause
- Death detection → stop and alert
- Timing randomisation helpers
"""

from __future__ import annotations

import random
import time
from typing import Optional

import numpy as np
from loguru import logger

from brain.state_machine import BotState, StateMachine
from config.config_loader import Config
from vision.ui_reader import UIReader


class SafetyManager:
    """Manages anti-detection measures and emergency responses.

    Usage::

        safety = SafetyManager(config, ui_reader)
        # Call each tick:
        override = safety.check(frame, state_machine)
        if override is not None:
            state_machine.force_state(override)
    """

    def __init__(self, config: Config, ui_reader: UIReader) -> None:
        self._cfg = config
        self._ui = ui_reader

        # AFK pause settings
        self._afk_interval: float = config.get("safety.afk_pause_interval", 900)
        afk_dur = config.get("safety.afk_pause_duration", [5, 15])
        self._afk_duration_range: tuple[float, float] = (
            float(afk_dur[0]),
            float(afk_dur[1]),
        )
        self._last_afk_pause: float = time.monotonic()

        # Player detection
        self._pause_on_player: bool = config.get("safety.pause_on_player", True)
        self._pause_duration: float = config.get("safety.pause_duration", 30)
        self._safety_pause_start: Optional[float] = None

        # Stats
        self._afk_pauses_taken: int = 0
        self._player_pauses_taken: int = 0

        logger.info(
            "SafetyManager: afk_interval={}s, pause_on_player={}",
            self._afk_interval,
            self._pause_on_player,
        )

    # ------------------------------------------------------------------
    # Main check (call every tick)
    # ------------------------------------------------------------------

    def check(self, frame: np.ndarray, sm: StateMachine) -> Optional[BotState]:
        """Run all safety checks.  Returns a state override or *None*."""
        # 1. Death check (highest priority)
        if self._ui.is_dead(frame):
            logger.error("CHARACTER DIED!")
            return BotState.DEAD

        # 2. Player detection
        if self._pause_on_player and sm.state != BotState.SAFETY:
            if self._ui.detect_other_player(frame):
                logger.warning("Other player detected — entering SAFETY pause")
                self._safety_pause_start = time.monotonic()
                self._player_pauses_taken += 1
                return BotState.SAFETY

        # 3. AFK pause
        if self._should_afk_pause() and sm.state not in (BotState.DEAD, BotState.SAFETY, BotState.IDLE):
            self._do_afk_pause()

        return None

    # ------------------------------------------------------------------
    # SAFETY state handler
    # ------------------------------------------------------------------

    def handle_safety(self, sm: StateMachine, frame: np.ndarray) -> Optional[BotState]:
        """Called while in SAFETY state.  Returns SEARCHING when the coast
        is clear, or *None* to stay paused."""
        if self._safety_pause_start is None:
            self._safety_pause_start = time.monotonic()

        elapsed = time.monotonic() - self._safety_pause_start
        if elapsed >= self._pause_duration:
            # Re-check for players
            if not self._ui.detect_other_player(frame):
                logger.info("Safety pause ended — resuming")
                self._safety_pause_start = None
                return BotState.SEARCHING
            else:
                # Reset timer if player still around
                logger.debug("Player still nearby — extending pause")
                self._safety_pause_start = time.monotonic()

        return None

    # ------------------------------------------------------------------
    # AFK pause
    # ------------------------------------------------------------------

    def _should_afk_pause(self) -> bool:
        elapsed = time.monotonic() - self._last_afk_pause
        return elapsed >= self._afk_interval

    def _do_afk_pause(self) -> None:
        duration = random.uniform(*self._afk_duration_range)
        logger.info("AFK pause for {:.1f}s", duration)
        time.sleep(duration)
        self._last_afk_pause = time.monotonic()
        self._afk_pauses_taken += 1

    # ------------------------------------------------------------------
    # Timing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def random_delay(base: float, variance: float = 0.3) -> float:
        """Return *base* ± *variance* (clamped to ≥ 0.01)."""
        offset = base * random.uniform(-variance, variance)
        return max(0.01, base + offset)

    @staticmethod
    def sleep_random(base: float, variance: float = 0.3) -> None:
        """Sleep for a randomised duration."""
        time.sleep(SafetyManager.random_delay(base, variance))

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def stats(self) -> dict[str, int]:
        return {
            "afk_pauses": self._afk_pauses_taken,
            "player_pauses": self._player_pauses_taken,
        }
