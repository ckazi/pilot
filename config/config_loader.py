"""Configuration loader — reads YAML settings and provides typed access."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

_DEFAULT_CONFIG_PATH = Path(__file__).parent / "settings.yaml"
_DEFAULT_SKILLS_PATH = Path(__file__).parent / "skills.yaml"


class Config:
    """Central configuration object built from YAML files.

    Usage::

        cfg = Config()              # loads default settings.yaml
        cfg = Config("my.yaml")     # loads custom file

        fps = cfg.get("capture.fps", 20)
        spoil_key = cfg.get("skills.spoil", "F1")
    """

    def __init__(
        self,
        settings_path: str | Path = _DEFAULT_CONFIG_PATH,
        skills_path: str | Path = _DEFAULT_SKILLS_PATH,
    ) -> None:
        self._settings_path = Path(settings_path)
        self._skills_path = Path(skills_path)
        self._data: dict[str, Any] = {}
        self._skills: dict[str, Any] = {}
        self._load()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Read and merge YAML files."""
        if self._settings_path.exists():
            with open(self._settings_path, "r", encoding="utf-8") as fh:
                self._data = yaml.safe_load(fh) or {}
            logger.info("Loaded settings from {}", self._settings_path)
        else:
            logger.warning("Settings file not found: {}", self._settings_path)

        if self._skills_path.exists():
            with open(self._skills_path, "r", encoding="utf-8") as fh:
                self._skills = yaml.safe_load(fh) or {}
            logger.info("Loaded skills from {}", self._skills_path)

    # ------------------------------------------------------------------
    # Access helpers
    # ------------------------------------------------------------------

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Retrieve a value using dot-separated path.

        Example::

            cfg.get("capture.fps")          -> 20
            cfg.get("combat.spoil_first")   -> True
        """
        keys = dotted_key.split(".")
        node: Any = self._data
        for key in keys:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                return default
        return node

    def get_skill(self, skill_name: str) -> dict[str, Any]:
        """Return the skill config dict for *skill_name*.

        Returns ``{"key": ..., "cast_time": ..., ...}`` or empty dict.
        """
        skills_section = self._skills.get("skills", {})
        return skills_section.get(skill_name, {})

    def get_skill_key(self, skill_name: str) -> str | None:
        """Shortcut: return the hotkey bound to *skill_name*."""
        # First try the detailed skills.yaml
        skill = self.get_skill(skill_name)
        if skill:
            return skill.get("key")
        # Fallback to settings.yaml skills section
        return self.get(f"skills.{skill_name}")

    @property
    def data(self) -> dict[str, Any]:
        """Raw settings dict (read-only access)."""
        return self._data

    # ------------------------------------------------------------------
    # Route helpers
    # ------------------------------------------------------------------

    def load_route(self, path: str | Path | None = None) -> dict[str, Any]:
        """Load a route JSON file and return its contents."""
        if path is None:
            path = self.get("navigation.route_file", "config/route_catacombs.json")
        route_path = Path(path)
        if not route_path.is_absolute():
            route_path = Path(__file__).parent.parent / route_path
        if not route_path.exists():
            logger.error("Route file not found: {}", route_path)
            return {"waypoints": []}
        with open(route_path, "r", encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
        logger.info("Loaded route '{}' with {} waypoints", data.get("name", "?"), len(data.get("waypoints", [])))
        return data

    def __repr__(self) -> str:
        return f"Config(settings={self._settings_path}, skills={self._skills_path})"
