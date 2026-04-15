"""Finite State Machine (FSM) for the Spoiler bot.

States
------
IDLE        – waiting for start
SEARCHING   – rotating camera, looking for mobs
TARGETING   – clicking on a detected mob to select it
SPOILING    – casting Spoil on the selected target
ATTACKING   – auto-attacking / using damage skills
SWEEPING    – casting Sweeper on the dead mob
LOOTING     – picking up loot from the ground
MOVING      – walking to the next waypoint
DEAD        – character died — stop and alert
SAFETY      – another player detected — pause

The FSM is the central orchestrator; actual *actions* are delegated to
:class:`CombatLogic`, :class:`Navigation`, etc.
"""

from __future__ import annotations

import time
from enum import Enum, auto
from typing import Callable, Optional

from loguru import logger


class BotState(Enum):
    """All possible bot states."""

    IDLE = auto()
    SEARCHING = auto()
    TARGETING = auto()
    SPOILING = auto()
    ATTACKING = auto()
    SWEEPING = auto()
    LOOTING = auto()
    MOVING = auto()
    DEAD = auto()
    SAFETY = auto()


# Type alias for a state handler: receives the machine, returns the next state
StateHandler = Callable[["StateMachine"], Optional[BotState]]


class StateMachine:
    """Event-driven FSM that drives the bot loop.

    Usage::

        sm = StateMachine()
        sm.register(BotState.SEARCHING, my_search_handler)
        sm.start()
        while sm.running:
            sm.tick()
    """

    def __init__(self) -> None:
        self._state: BotState = BotState.IDLE
        self._prev_state: BotState = BotState.IDLE
        self._handlers: dict[BotState, StateHandler] = {}
        self._running: bool = False
        self._state_enter_time: float = 0.0
        self._state_change_count: int = 0

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, state: BotState, handler: StateHandler) -> None:
        """Register a handler function for *state*."""
        self._handlers[state] = handler

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the FSM (transitions from IDLE → SEARCHING)."""
        self._running = True
        self._transition(BotState.SEARCHING)
        logger.info("FSM started")

    def stop(self) -> None:
        """Stop the FSM."""
        self._running = False
        self._transition(BotState.IDLE)
        logger.info("FSM stopped")

    def tick(self) -> None:
        """Execute one FSM cycle — call the current state's handler and
        transition if it returns a new state.
        """
        if not self._running:
            return

        handler = self._handlers.get(self._state)
        if handler is None:
            logger.warning("No handler registered for state {}", self._state.name)
            return

        next_state = handler(self)
        if next_state is not None and next_state != self._state:
            self._transition(next_state)

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------

    def _transition(self, new_state: BotState) -> None:
        old = self._state
        self._prev_state = old
        self._state = new_state
        self._state_enter_time = time.monotonic()
        self._state_change_count += 1
        logger.info("FSM: {} → {}", old.name, new_state.name)

    def force_state(self, new_state: BotState) -> None:
        """Force a state change (e.g., for safety overrides)."""
        self._transition(new_state)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> BotState:
        return self._state

    @property
    def prev_state(self) -> BotState:
        return self._prev_state

    @property
    def running(self) -> bool:
        return self._running

    @property
    def time_in_state(self) -> float:
        """Seconds elapsed since the current state was entered."""
        return time.monotonic() - self._state_enter_time

    @property
    def state_change_count(self) -> int:
        return self._state_change_count
