"""Window manager — locates the Lineage 2 window and provides its geometry.

On Windows this uses ``win32gui``.  On Linux / macOS a stub is provided so the
rest of the codebase can be developed and tested cross-platform (the actual bot
is Windows-only because L2 runs on Windows).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

from loguru import logger

# ------------------------------------------------------------------
# Region dataclass
# ------------------------------------------------------------------


@dataclass(frozen=True)
class WindowRect:
    """Axis-aligned bounding box of a window in screen coordinates."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    def as_mss_monitor(self) -> dict[str, int]:
        """Return a dict compatible with ``mss.mss().grab()``."""
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


# ------------------------------------------------------------------
# Platform-specific implementation
# ------------------------------------------------------------------

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes

    import win32gui  # type: ignore[import-untyped]

    def _find_window_by_title(title_substring: str) -> Optional[int]:
        """Return the HWND of the first top-level window whose title
        contains *title_substring* (case-insensitive).
        """
        result: Optional[int] = None

        def _enum_cb(hwnd: int, _: None) -> bool:
            nonlocal result
            if win32gui.IsWindowVisible(hwnd):
                text = win32gui.GetWindowText(hwnd)
                if title_substring.lower() in text.lower():
                    result = hwnd
                    return False  # stop enumeration
            return True

        win32gui.EnumWindows(_enum_cb, None)
        return result

    def _get_window_rect(hwnd: int) -> WindowRect:
        rect = win32gui.GetWindowRect(hwnd)
        return WindowRect(
            left=rect[0],
            top=rect[1],
            width=rect[2] - rect[0],
            height=rect[3] - rect[1],
        )

    def _bring_to_front(hwnd: int) -> None:
        win32gui.SetForegroundWindow(hwnd)

else:
    # Stub for non-Windows platforms (development/testing)
    def _find_window_by_title(title_substring: str) -> Optional[int]:
        logger.warning("Window search is only supported on Windows (searched for '{}')", title_substring)
        return None

    def _get_window_rect(hwnd: int) -> WindowRect:
        return WindowRect(left=0, top=0, width=1920, height=1080)

    def _bring_to_front(hwnd: int) -> None:
        logger.warning("bring_to_front is only supported on Windows")


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


class WindowManager:
    """Finds and tracks the Lineage 2 game window.

    Usage::

        wm = WindowManager("Lineage 2")
        if wm.find():
            rect = wm.rect        # WindowRect
            wm.focus()            # bring window to foreground
    """

    def __init__(self, title: str = "Lineage 2") -> None:
        self._title = title
        self._hwnd: Optional[int] = None
        self._rect: Optional[WindowRect] = None

    # ------------------------------------------------------------------

    def find(self) -> bool:
        """Search for the game window.  Returns *True* if found."""
        hwnd = _find_window_by_title(self._title)
        if hwnd is None:
            logger.error("Window '{}' not found", self._title)
            self._hwnd = None
            self._rect = None
            return False
        self._hwnd = hwnd
        self._rect = _get_window_rect(hwnd)
        logger.info("Found window '{}': {}", self._title, self._rect)
        return True

    def refresh(self) -> bool:
        """Re-read the window rect (in case it was moved/resized)."""
        if self._hwnd is None:
            return self.find()
        self._rect = _get_window_rect(self._hwnd)
        return True

    def focus(self) -> None:
        """Bring the game window to the foreground."""
        if self._hwnd is not None:
            _bring_to_front(self._hwnd)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def hwnd(self) -> Optional[int]:
        return self._hwnd

    @property
    def rect(self) -> Optional[WindowRect]:
        return self._rect

    @property
    def found(self) -> bool:
        return self._hwnd is not None

    def __repr__(self) -> str:
        return f"WindowManager(title={self._title!r}, hwnd={self._hwnd}, rect={self._rect})"
