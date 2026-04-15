"""Keyboard controller — wraps the input backend with human-like delays.

Adds randomised timings around key presses to avoid perfectly uniform
patterns.
"""

from __future__ import annotations

import random
import time

from loguru import logger

from config.config_loader import Config
from input.input_backend import InputBackend


class KeyboardController:
    """Sends key presses with randomised human-like timing.

    Usage::

        kb = KeyboardController(backend, config)
        kb.press_skill("spoil")   # looks up hotkey in config
        kb.press_key("F1")        # raw key press
    """

    def __init__(
        self,
        backend: InputBackend,
        config: Config,
        delay_base: float = 0.1,
        delay_variance: float = 0.3,
    ) -> None:
        self._backend = backend
        self._cfg = config
        self._delay_base = delay_base
        self._delay_variance = delay_variance

    # ------------------------------------------------------------------
    # Delays
    # ------------------------------------------------------------------

    def _random_delay(self, base: float | None = None) -> float:
        """Return a randomised delay around *base*."""
        b = base if base is not None else self._delay_base
        variance = b * self._delay_variance
        return max(0.01, b + random.uniform(-variance, variance))

    def _sleep(self, base: float | None = None) -> None:
        time.sleep(self._random_delay(base))

    # ------------------------------------------------------------------
    # Key presses
    # ------------------------------------------------------------------

    def press_key(self, key: str) -> None:
        """Press and release *key* with randomised hold time."""
        self._backend.key_down(key)
        time.sleep(random.uniform(0.03, 0.10))
        self._backend.key_up(key)
        self._sleep()
        logger.debug("Key pressed: {}", key)

    def press_skill(self, skill_name: str) -> None:
        """Look up *skill_name* in config and press its hotkey."""
        key = self._cfg.get_skill_key(skill_name)
        if key is None:
            logger.warning("No hotkey configured for skill '{}'", skill_name)
            return
        self.press_key(key)
        logger.info("Skill '{}' → key {}", skill_name, key)

    def press_skill_and_wait(self, skill_name: str) -> None:
        """Press the skill hotkey and wait for its cast time."""
        skill_data = self._cfg.get_skill(skill_name)
        key = skill_data.get("key") or self._cfg.get(f"skills.{skill_name}")
        if key is None:
            logger.warning("No hotkey for skill '{}'", skill_name)
            return
        cast_time = skill_data.get("cast_time", 0.5)

        self.press_key(key)
        wait = cast_time + random.uniform(0.05, 0.2)
        logger.info("Skill '{}' cast — waiting {:.2f}s", skill_name, wait)
        time.sleep(wait)

    def hold_key(self, key: str, duration: float) -> None:
        """Hold *key* for approximately *duration* seconds."""
        actual = duration + random.uniform(-0.05, 0.1)
        self._backend.key_down(key)
        time.sleep(max(0.05, actual))
        self._backend.key_up(key)
        logger.debug("Key held: {} for {:.2f}s", key, actual)

    def type_text(self, text: str) -> None:
        """Type a string character by character (for chat commands)."""
        for ch in text:
            self._backend.press_key(ch)
            time.sleep(random.uniform(0.03, 0.10))
        logger.debug("Typed: {}", text[:20])
