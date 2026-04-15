"""L2 Spoiler Autopilot — main entry point.

Starts the bot, wires up all components, and runs the FSM loop.

Usage::

    python main.py                    # start with default config
    python main.py --config my.yaml   # custom config file
    python main.py --record-route     # route recording mode

Hotkeys:
    F12  — start / stop the bot
    F11  — toggle debug overlay
    Esc  — quit immediately
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from typing import Optional

from loguru import logger

from brain.combat_logic import CombatLogic
from brain.navigation import Navigation, RouteRecorder
from brain.safety import SafetyManager
from brain.state_machine import BotState, StateMachine
from capture.screen_capture import ScreenCapture
from capture.window_manager import WindowManager
from config.config_loader import Config
from input.input_backend import create_backend
from input.keyboard_controller import KeyboardController
from input.mouse_controller import MouseController
from overlay.debug_overlay import DebugOverlay, OverlayData
from vision.hp_bar_reader import HPBarReader
from vision.loot_detector import LootDetector
from vision.minimap_reader import MinimapReader
from vision.mob_detector import MobDetector
from vision.ui_reader import UIReader


def _setup_logging(level: str = "INFO") -> None:
    """Configure loguru: console + rotating file."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan> — {message}",
    )
    logger.add(
        "logs/bot_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
    )


class Bot:
    """Top-level bot object that owns and coordinates all subsystems."""

    def __init__(self, config_path: str = "config/settings.yaml") -> None:
        self._cfg = Config(config_path)
        _setup_logging(self._cfg.get("debug.log_level", "INFO"))

        logger.info("=== L2 Spoiler Autopilot ===")

        # -- Capture --
        self._wm = WindowManager(self._cfg.get("window.title", "Lineage 2"))
        self._capture: Optional[ScreenCapture] = None

        # -- Vision --
        self._hp_reader = HPBarReader(self._cfg)
        self._ui_reader = UIReader(self._cfg)
        self._mob_detector = MobDetector(self._cfg)
        self._loot_detector = LootDetector(self._cfg)
        self._minimap = MinimapReader(self._cfg)

        # -- Input --
        backend_name = self._cfg.get("input.backend", "pydirectinput")
        self._backend = create_backend(backend_name)
        self._mouse = MouseController(
            self._backend,
            speed=self._cfg.get("input.mouse_speed", 0.3),
        )
        self._keyboard = KeyboardController(
            self._backend,
            self._cfg,
            delay_base=self._cfg.get("input.delay_base", 0.1),
            delay_variance=self._cfg.get("input.delay_variance", 0.3),
        )

        # -- Brain --
        self._combat = CombatLogic(
            self._cfg, self._capture_lazy, self._mob_detector,
            self._loot_detector, self._hp_reader, self._ui_reader,
            self._mouse, self._keyboard,
        )
        self._safety = SafetyManager(self._cfg, self._ui_reader)
        self._sm = StateMachine()

        # -- Overlay --
        self._overlay: Optional[DebugOverlay] = None
        self._overlay_enabled = self._cfg.get("debug.overlay", True)

        # -- State --
        self._running = False
        self._kills = 0
        self._tick_count = 0
        self._last_fps_time = time.monotonic()
        self._fps = 0.0

    # ------------------------------------------------------------------
    # Lazy capture (needs the window to be found first)
    # ------------------------------------------------------------------

    @property
    def _capture_lazy(self) -> ScreenCapture:
        if self._capture is None:
            self._capture = ScreenCapture(
                self._wm,
                method=self._cfg.get("capture.method", "mss"),
                target_fps=self._cfg.get("capture.fps", 20),
            )
        return self._capture

    # ------------------------------------------------------------------
    # FSM wiring
    # ------------------------------------------------------------------

    def _wire_fsm(self) -> None:
        """Register state handlers on the FSM."""
        self._navigation = Navigation(
            self._cfg, self._capture_lazy, self._minimap, self._mouse
        )
        # Re-create combat with the real capture
        self._combat = CombatLogic(
            self._cfg, self._capture_lazy, self._mob_detector,
            self._loot_detector, self._hp_reader, self._ui_reader,
            self._mouse, self._keyboard,
        )

        self._sm.register(BotState.SEARCHING, lambda sm: self._on_searching(sm))
        self._sm.register(BotState.TARGETING, lambda sm: self._on_targeting(sm))
        self._sm.register(BotState.SPOILING, lambda sm: self._on_spoiling(sm))
        self._sm.register(BotState.ATTACKING, lambda sm: self._on_attacking(sm))
        self._sm.register(BotState.SWEEPING, lambda sm: self._on_sweeping(sm))
        self._sm.register(BotState.LOOTING, lambda sm: self._on_looting(sm))
        self._sm.register(BotState.MOVING, lambda sm: self._on_moving(sm))
        self._sm.register(BotState.DEAD, lambda sm: self._on_dead(sm))
        self._sm.register(BotState.SAFETY, lambda sm: self._on_safety(sm))

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _safety_check(self) -> Optional[BotState]:
        """Run safety checks — returns override state or None."""
        frame = self._capture_lazy.grab()
        return self._safety.check(frame, self._sm)

    def _on_searching(self, sm: StateMachine) -> Optional[BotState]:
        override = self._safety_check()
        if override:
            return override
        return self._combat.search_for_mob()

    def _on_targeting(self, sm: StateMachine) -> Optional[BotState]:
        return self._combat.target_mob()

    def _on_spoiling(self, sm: StateMachine) -> Optional[BotState]:
        return self._combat.cast_spoil()

    def _on_attacking(self, sm: StateMachine) -> Optional[BotState]:
        override = self._safety_check()
        if override:
            return override
        return self._combat.attack()

    def _on_sweeping(self, sm: StateMachine) -> Optional[BotState]:
        result = self._combat.sweep()
        if result == BotState.LOOTING:
            self._kills += 1
        return result

    def _on_looting(self, sm: StateMachine) -> Optional[BotState]:
        return self._combat.loot()

    def _on_moving(self, sm: StateMachine) -> Optional[BotState]:
        override = self._safety_check()
        if override:
            return override
        return self._navigation.move_to_next()

    def _on_dead(self, sm: StateMachine) -> Optional[BotState]:
        logger.error("Character is dead — bot paused. Waiting for resurrection...")
        # Check periodically if we're alive again
        frame = self._capture_lazy.grab()
        if not self._ui_reader.is_dead(frame):
            logger.info("Alive again — resuming")
            return BotState.SEARCHING
        time.sleep(2.0)
        return None

    def _on_safety(self, sm: StateMachine) -> Optional[BotState]:
        frame = self._capture_lazy.grab()
        return self._safety.handle_safety(sm, frame)

    # ------------------------------------------------------------------
    # Overlay update
    # ------------------------------------------------------------------

    def _update_overlay(self) -> None:
        if self._overlay is None:
            return
        frame = self._capture_lazy.grab()
        detections = self._mob_detector.detect(frame)
        loot = self._loot_detector.detect(frame)

        data = OverlayData(
            state_name=self._sm.state.name,
            player_hp=self._hp_reader.read_player_hp(frame).percent,
            player_mp=self._hp_reader.read_player_mp(frame).percent,
            target_hp=self._hp_reader.read_target_hp(frame).percent,
            has_target=self._ui_reader.has_target(frame),
            mob_boxes=[d.bbox for d in detections],
            loot_positions=[(l.x, l.y) for l in loot],
            fps=self._fps,
            kills=self._kills,
        )
        self._overlay.update(data)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Main bot loop."""
        # Find the game window
        if not self._wm.find():
            logger.error("Cannot find the game window. Is Lineage 2 running?")
            return

        logger.info("Game window found: {}", self._wm.rect)
        self._wm.focus()

        # Wire up FSM
        self._wire_fsm()

        # Start overlay
        if self._overlay_enabled and self._wm.rect:
            r = self._wm.rect
            self._overlay = DebugOverlay(r.left, r.top, r.width, r.height)
            self._overlay.start()

        # Graceful shutdown
        self._running = True
        signal.signal(signal.SIGINT, lambda *_: self._shutdown())

        logger.info("Bot ready. Starting FSM loop...")
        self._sm.start()

        try:
            while self._running and self._sm.running:
                self._sm.tick()
                self._tick_count += 1

                # FPS counter
                now = time.monotonic()
                dt = now - self._last_fps_time
                if dt >= 1.0:
                    self._fps = self._tick_count / dt
                    self._tick_count = 0
                    self._last_fps_time = now

                # Update overlay every few ticks
                if self._tick_count % 5 == 0:
                    self._update_overlay()

                # Small sleep to prevent CPU spin
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        """Clean up and exit."""
        logger.info("Shutting down...")
        self._running = False
        self._sm.stop()
        if self._overlay:
            self._overlay.stop()
        if self._capture:
            self._capture.release()
        logger.info("Bot stopped.  Kills: {}", self._kills)


def run_route_recorder(config_path: str, output: str) -> None:
    """Route recording mode — walk manually, bot records waypoints."""
    cfg = Config(config_path)
    _setup_logging(cfg.get("debug.log_level", "INFO"))

    wm = WindowManager(cfg.get("window.title", "Lineage 2"))
    if not wm.find():
        logger.error("Game window not found")
        return

    cap = ScreenCapture(wm)
    minimap = MinimapReader(cfg)
    recorder = RouteRecorder(cap, minimap, interval=2.0)

    logger.info("Route recorder started.  Walk your route manually.")
    logger.info("Press Ctrl+C to stop and save.")

    try:
        while True:
            recorder.record_once()
            time.sleep(2.0)
    except KeyboardInterrupt:
        pass

    recorder.save(output)
    cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="L2 Spoiler Autopilot — computer vision bot for Lineage 2",
    )
    parser.add_argument(
        "--config", default="config/settings.yaml",
        help="Path to settings YAML file",
    )
    parser.add_argument(
        "--record-route", action="store_true",
        help="Route recording mode (walk manually, bot saves waypoints)",
    )
    parser.add_argument(
        "--route-output", default="config/route_recorded.json",
        help="Output path for recorded route",
    )
    args = parser.parse_args()

    if args.record_route:
        run_route_recorder(args.config, args.route_output)
    else:
        bot = Bot(args.config)
        bot.run()


if __name__ == "__main__":
    main()
