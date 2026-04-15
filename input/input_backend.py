"""Input backend abstraction — wraps different low-level input methods.

Supported backends:

1. **pydirectinput** — DirectInput-compatible, works with most games.
2. **sendinput** — Uses ``ctypes`` + ``SendInput`` (Windows API).
3. **interception** — Driver-level input (requires Interception driver).

All backends expose the same interface so the rest of the bot is agnostic.
"""

from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from typing import Optional

from loguru import logger


class InputBackend(ABC):
    """Abstract base for input backends."""

    @abstractmethod
    def press_key(self, key: str) -> None:
        """Press and release a single key."""

    @abstractmethod
    def key_down(self, key: str) -> None:
        """Hold a key down."""

    @abstractmethod
    def key_up(self, key: str) -> None:
        """Release a key."""

    @abstractmethod
    def click(self, x: int, y: int, button: str = "left") -> None:
        """Move mouse to (x, y) and click."""

    @abstractmethod
    def move_mouse(self, x: int, y: int) -> None:
        """Move mouse to screen coordinates (x, y)."""

    @abstractmethod
    def mouse_down(self, button: str = "left") -> None:
        """Press mouse button."""

    @abstractmethod
    def mouse_up(self, button: str = "left") -> None:
        """Release mouse button."""


# ------------------------------------------------------------------
# pydirectinput backend
# ------------------------------------------------------------------


class PyDirectInputBackend(InputBackend):
    """Backend using ``pydirectinput`` library."""

    def __init__(self) -> None:
        try:
            import pydirectinput  # type: ignore[import-untyped]

            self._pdi = pydirectinput
            self._pdi.PAUSE = 0.02
            logger.info("InputBackend: pydirectinput")
        except ImportError as exc:
            raise ImportError("pydirectinput is required on Windows") from exc

    def press_key(self, key: str) -> None:
        self._pdi.press(key.lower())

    def key_down(self, key: str) -> None:
        self._pdi.keyDown(key.lower())

    def key_up(self, key: str) -> None:
        self._pdi.keyUp(key.lower())

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._pdi.click(x=x, y=y, button=button)

    def move_mouse(self, x: int, y: int) -> None:
        self._pdi.moveTo(x, y)

    def mouse_down(self, button: str = "left") -> None:
        self._pdi.mouseDown(button=button)

    def mouse_up(self, button: str = "left") -> None:
        self._pdi.mouseUp(button=button)


# ------------------------------------------------------------------
# SendInput (ctypes) backend
# ------------------------------------------------------------------


class SendInputBackend(InputBackend):
    """Backend using ``ctypes.windll.user32.SendInput`` (Windows only)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("SendInputBackend is Windows-only")

        import ctypes
        import ctypes.wintypes

        self._user32 = ctypes.windll.user32
        self._ctypes = ctypes

        # Key-name → scan-code / virtual-key mapping
        self._VK_MAP: dict[str, int] = {
            "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
            "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
            "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
            "esc": 0x1B, "tab": 0x09, "enter": 0x0D, "space": 0x20,
            "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
            "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34,
            "5": 0x35, "6": 0x36, "7": 0x37, "8": 0x38,
            "9": 0x39, "0": 0x30,
            "a": 0x41, "b": 0x42, "c": 0x43, "d": 0x44,
            "e": 0x45, "f": 0x46, "g": 0x47, "h": 0x48,
            "w": 0x57, "s": 0x53,
        }
        logger.info("InputBackend: SendInput (ctypes)")

    def _vk(self, key: str) -> int:
        return self._VK_MAP.get(key.lower(), 0)

    def press_key(self, key: str) -> None:
        self.key_down(key)
        time.sleep(0.03)
        self.key_up(key)

    def key_down(self, key: str) -> None:
        vk = self._vk(key)
        scan = self._user32.MapVirtualKeyW(vk, 0)
        self._send_key_event(scan, vk, down=True)

    def key_up(self, key: str) -> None:
        vk = self._vk(key)
        scan = self._user32.MapVirtualKeyW(vk, 0)
        self._send_key_event(scan, vk, down=False)

    def _send_key_event(self, scan: int, vk: int, down: bool) -> None:
        import ctypes

        KEYEVENTF_SCANCODE = 0x0008
        KEYEVENTF_KEYUP = 0x0002

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
            ]

        class INPUT(ctypes.Structure):
            class _INPUT_UNION(ctypes.Union):
                _fields_ = [("ki", KEYBDINPUT)]

            _anonymous_ = ("_union",)
            _fields_ = [("type", ctypes.c_ulong), ("_union", _INPUT_UNION)]

        flags = KEYEVENTF_SCANCODE
        if not down:
            flags |= KEYEVENTF_KEYUP

        inp = INPUT(
            type=1,
            ki=KEYBDINPUT(
                wVk=0,
                wScan=scan,
                dwFlags=flags,
                time=0,
                dwExtraInfo=ctypes.pointer(ctypes.c_ulong(0)),
            ),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def click(self, x: int, y: int, button: str = "left") -> None:
        self.move_mouse(x, y)
        time.sleep(0.02)
        self.mouse_down(button)
        time.sleep(0.02)
        self.mouse_up(button)

    def move_mouse(self, x: int, y: int) -> None:
        self._user32.SetCursorPos(x, y)

    def mouse_down(self, button: str = "left") -> None:
        if button == "left":
            self._user32.mouse_event(0x0002, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTDOWN
        else:
            self._user32.mouse_event(0x0008, 0, 0, 0, 0)  # MOUSEEVENTF_RIGHTDOWN

    def mouse_up(self, button: str = "left") -> None:
        if button == "left":
            self._user32.mouse_event(0x0004, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTUP
        else:
            self._user32.mouse_event(0x0010, 0, 0, 0, 0)  # MOUSEEVENTF_RIGHTUP


# ------------------------------------------------------------------
# Stub backend (for non-Windows / testing)
# ------------------------------------------------------------------


class StubBackend(InputBackend):
    """Stub that logs actions but sends nothing — for testing on Linux/macOS."""

    def __init__(self) -> None:
        logger.warning("Using STUB input backend — no real input will be sent")

    def press_key(self, key: str) -> None:
        logger.debug("[STUB] press_key({})", key)

    def key_down(self, key: str) -> None:
        logger.debug("[STUB] key_down({})", key)

    def key_up(self, key: str) -> None:
        logger.debug("[STUB] key_up({})", key)

    def click(self, x: int, y: int, button: str = "left") -> None:
        logger.debug("[STUB] click({}, {}, {})", x, y, button)

    def move_mouse(self, x: int, y: int) -> None:
        logger.debug("[STUB] move_mouse({}, {})", x, y)

    def mouse_down(self, button: str = "left") -> None:
        logger.debug("[STUB] mouse_down({})", button)

    def mouse_up(self, button: str = "left") -> None:
        logger.debug("[STUB] mouse_up({})", button)


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------


def create_backend(name: str = "pydirectinput") -> InputBackend:
    """Create an input backend by name.

    Falls back to :class:`StubBackend` on non-Windows platforms.
    """
    if sys.platform != "win32":
        logger.info("Non-Windows platform — using StubBackend")
        return StubBackend()

    backends = {
        "pydirectinput": PyDirectInputBackend,
        "sendinput": SendInputBackend,
    }
    cls = backends.get(name.lower())
    if cls is None:
        logger.warning("Unknown backend '{}', falling back to pydirectinput", name)
        cls = PyDirectInputBackend

    try:
        return cls()
    except Exception as exc:
        logger.error("Failed to create backend '{}': {} — falling back to StubBackend", name, exc)
        return StubBackend()
