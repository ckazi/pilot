"""Debug overlay — transparent window drawn on top of the game.

Shows what the bot "sees": bounding boxes around detected mobs, the current
FSM state, HP bar readings, waypoint direction, etc.

Uses ``tkinter`` for a lightweight transparent overlay.  On Windows, the
overlay window is set to always-on-top, click-through, and transparent.
"""

from __future__ import annotations

import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger


@dataclass
class OverlayData:
    """Snapshot of data to render on the overlay (set from the bot loop)."""

    state_name: str = "IDLE"
    player_hp: float = 100.0
    player_mp: float = 100.0
    target_hp: float = 0.0
    has_target: bool = False
    mob_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    loot_positions: list[tuple[int, int]] = field(default_factory=list)
    waypoint_direction: Optional[tuple[int, int]] = None
    fps: float = 0.0
    kills: int = 0


class DebugOverlay:
    """Transparent debug overlay rendered with tkinter.

    Usage::

        overlay = DebugOverlay(x=0, y=0, width=1920, height=1080)
        overlay.start()
        overlay.update(OverlayData(state_name="SEARCHING", ...))
        # ...
        overlay.stop()
    """

    def __init__(
        self,
        x: int = 0,
        y: int = 0,
        width: int = 1920,
        height: int = 1080,
    ) -> None:
        self._x = x
        self._y = y
        self._width = width
        self._height = height
        self._data = OverlayData()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._root: Optional[tk.Tk] = None
        self._canvas: Optional[tk.Canvas] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the overlay in a background thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="overlay")
        self._thread.start()
        logger.info("Debug overlay started")

    def stop(self) -> None:
        """Stop and close the overlay."""
        self._running = False
        if self._root is not None:
            try:
                self._root.quit()
            except Exception:
                pass
        logger.info("Debug overlay stopped")

    def update(self, data: OverlayData) -> None:
        """Update the data snapshot (thread-safe — just replaces a reference)."""
        self._data = data

    # ------------------------------------------------------------------
    # Internal tkinter loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """tkinter main loop (runs in its own thread)."""
        self._root = tk.Tk()
        self._root.title("L2 Bot Overlay")
        self._root.geometry(f"{self._width}x{self._height}+{self._x}+{self._y}")
        self._root.attributes("-topmost", True)
        self._root.overrideredirect(True)

        # Platform-specific transparency
        if sys.platform == "win32":
            self._root.attributes("-transparentcolor", "black")
            # Make click-through
            try:
                import ctypes

                GWL_EXSTYLE = -20
                WS_EX_LAYERED = 0x00080000
                WS_EX_TRANSPARENT = 0x00000020
                hwnd = int(self._root.frame(), 16)
                style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
                ctypes.windll.user32.SetWindowLongW(
                    hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT
                )
            except Exception:
                pass
        else:
            # Linux/macOS: just set a dark background, won't be truly transparent
            self._root.attributes("-alpha", 0.6)

        self._canvas = tk.Canvas(
            self._root,
            width=self._width,
            height=self._height,
            bg="black",
            highlightthickness=0,
        )
        self._canvas.pack()

        self._draw_loop()
        self._root.mainloop()

    def _draw_loop(self) -> None:
        """Periodic redraw (called via tkinter's after())."""
        if not self._running or self._canvas is None:
            return

        self._canvas.delete("all")
        data = self._data

        # -- FSM state --
        self._canvas.create_text(
            10, 10,
            text=f"State: {data.state_name}",
            fill="lime", font=("Consolas", 14, "bold"), anchor="nw",
        )

        # -- Player HP / MP --
        self._canvas.create_text(
            10, 35,
            text=f"HP: {data.player_hp:.0f}%  MP: {data.player_mp:.0f}%",
            fill="white", font=("Consolas", 12), anchor="nw",
        )

        # -- Target HP --
        if data.has_target:
            self._canvas.create_text(
                10, 55,
                text=f"Target HP: {data.target_hp:.0f}%",
                fill="red", font=("Consolas", 12), anchor="nw",
            )

        # -- Mob bounding boxes --
        for x1, y1, x2, y2 in data.mob_boxes:
            self._canvas.create_rectangle(x1, y1, x2, y2, outline="lime", width=2)

        # -- Loot markers --
        for lx, ly in data.loot_positions:
            self._canvas.create_oval(
                lx - 8, ly - 8, lx + 8, ly + 8,
                outline="yellow", width=2,
            )

        # -- Stats --
        self._canvas.create_text(
            10, self._height - 30,
            text=f"FPS: {data.fps:.1f}  Kills: {data.kills}",
            fill="gray", font=("Consolas", 10), anchor="nw",
        )

        # Schedule next redraw (~15 FPS)
        if self._running and self._root is not None:
            self._root.after(66, self._draw_loop)
