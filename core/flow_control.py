#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from project_paths import CONFIG_DIR, RUNTIME_DIR
from project_paths import TEMPLATES_DIR
from project_paths import PROJECT_ROOT
from pathlib import Path


BASE_DIR = PROJECT_ROOT


FLOW_NAMES = (
    "treasure",
    "hq",
    "heal",
    "donation",
    "xmas",
    "troops",
    "ministry",
    "forziere",
    "generic",
    "research",
    "rally",
    "hero",
    "tank",
    "bounty",
    "workers",
    "truck",
    "kill_zombie",
    "vault",
    "destroyer",
)


FLOW_ENABLED_PATHS = {
    flow_name: RUNTIME_DIR / f"{flow_name}_enabled.txt"
    for flow_name in FLOW_NAMES
}


def get_flow_enabled_path(flow_name: str) -> Path:
    if flow_name not in FLOW_ENABLED_PATHS:
        raise ValueError(f"workflow non valido: {flow_name}")

    return FLOW_ENABLED_PATHS[flow_name]


def is_flow_enabled(flow_name: str) -> bool:
    path = get_flow_enabled_path(flow_name)

    try:
        value = path.read_text(encoding="utf-8").strip()
        return value != "0"

    except FileNotFoundError:
        return True

    except Exception as exc:
        print(
            f"[FLOW ENABLE] errore lettura {path}: {exc}",
            flush=True,
        )
        return True


def set_flow_enabled(flow_name: str, enabled: bool) -> bool:
    path = get_flow_enabled_path(flow_name)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "1\n" if enabled else "0\n",
        encoding="utf-8",
    )

    return enabled


def get_all_flow_states() -> dict:
    return {
        flow_name: is_flow_enabled(flow_name)
        for flow_name in FLOW_NAMES
    }


# ------------------------------------------------------------
# Ministry sub-options
# ------------------------------------------------------------


# ------------------------------------------------------------
# Treasure workflow mode
# ------------------------------------------------------------


# ------------------------------------------------------------
# Research workflow mode
# ------------------------------------------------------------

RESEARCH_FLOW_MODE_PATH = RUNTIME_DIR / "research_flow_mode.txt"
RESEARCH_FLOW_MODES = ("recommended", "image_scan")


def get_research_flow_mode() -> str:
    try:
        mode = RESEARCH_FLOW_MODE_PATH.read_text(
            encoding="utf-8"
        ).strip().lower()
    except FileNotFoundError:
        return "recommended"

    if mode not in RESEARCH_FLOW_MODES:
        return "recommended"

    return mode


def set_research_flow_mode(mode: str) -> str:
    mode = str(mode).strip().lower()

    if mode not in RESEARCH_FLOW_MODES:
        raise ValueError(f"Invalid research flow mode: {mode}")

    RESEARCH_FLOW_MODE_PATH.write_text(
        mode + "\n",
        encoding="utf-8",
    )
    return mode


TREASURE_FLOW_MODE_PATH = RUNTIME_DIR / "treasure_flow_mode.txt"
TREASURE_FLOW_MODES = ("simplified", "original")


def get_treasure_flow_mode() -> str:
    try:
        mode = TREASURE_FLOW_MODE_PATH.read_text(
            encoding="utf-8"
        ).strip().lower()
    except FileNotFoundError:
        return "simplified"

    if mode not in TREASURE_FLOW_MODES:
        return "simplified"

    return mode


def set_treasure_flow_mode(mode: str) -> str:
    mode = str(mode).strip().lower()

    if mode not in TREASURE_FLOW_MODES:
        raise ValueError(f"Invalid treasure flow mode: {mode}")

    TREASURE_FLOW_MODE_PATH.write_text(
        mode + "\n",
        encoding="utf-8",
    )

    return mode


MINISTRY_NAMES = (
    "construction",
    "science",
    "agriculture",
)


MINISTRY_ENABLED_PATHS = {
    ministry_name: RUNTIME_DIR / f"ministry_{ministry_name}_enabled.txt"
    for ministry_name in MINISTRY_NAMES
}


def get_ministry_enabled_path(ministry_name: str) -> Path:
    if ministry_name not in MINISTRY_ENABLED_PATHS:
        raise ValueError(f"ministero non valido: {ministry_name}")

    return MINISTRY_ENABLED_PATHS[ministry_name]


def is_ministry_enabled(ministry_name: str) -> bool:
    path = get_ministry_enabled_path(ministry_name)

    try:
        value = path.read_text(encoding="utf-8").strip()
        return value != "0"

    except FileNotFoundError:
        return True

    except Exception as exc:
        print(
            f"[MINISTRY ENABLE] errore lettura {path}: {exc}",
            flush=True,
        )
        return True


def set_ministry_enabled(ministry_name: str, enabled: bool) -> bool:
    path = get_ministry_enabled_path(ministry_name)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "1\n" if enabled else "0\n",
        encoding="utf-8",
    )

    return enabled


def get_all_ministry_states() -> dict:
    return {
        ministry_name: is_ministry_enabled(ministry_name)
        for ministry_name in MINISTRY_NAMES
    }


# ============================================================
# RALLY MONSTER SELECTION
# ============================================================

import json
import threading

RALLY_MONSTERS_DIR = TEMPLATES_DIR / "rally" / "monsters"
RALLY_MONSTERS_CONFIG = CONFIG_DIR / "rally_monsters_enabled.json"
_RALLY_MONSTERS_LOCK = threading.RLock()


def list_rally_monsters():
    """Discover monster templates dynamically."""
    if not RALLY_MONSTERS_DIR.is_dir():
        return []

    return sorted(
        p.name for p in RALLY_MONSTERS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".png"
    )


def _read_rally_monster_config():
    try:
        data = json.loads(
            RALLY_MONSTERS_CONFIG.read_text(encoding="utf-8")
        )
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}


def get_all_rally_monster_states():
    """Unknown monsters default to enabled."""
    with _RALLY_MONSTERS_LOCK:
        saved = _read_rally_monster_config()
        return {
            name: saved.get(name, True) is True
            for name in list_rally_monsters()
        }


def set_rally_monster_enabled(name, enabled):
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be boolean")

    if name not in list_rally_monsters():
        raise ValueError("Unknown monster")

    with _RALLY_MONSTERS_LOCK:
        saved = _read_rally_monster_config()
        saved[name] = enabled

        temporary = RALLY_MONSTERS_CONFIG.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(saved, indent=2, sort_keys=True) + "\n",
            encoding="utf-8"
        )
        temporary.replace(RALLY_MONSTERS_CONFIG)

    return enabled


# ============================================================
# TREASURE VIDEO RECORDING
# ============================================================

TREASURE_RECORD_PATH = RUNTIME_DIR / "treasure_record_enabled.txt"


def is_treasure_record_enabled():
    try:
        return TREASURE_RECORD_PATH.read_text().strip() == "1"
    except OSError:
        return False


def set_treasure_record_enabled(enabled):
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be boolean")

    temporary = TREASURE_RECORD_PATH.with_suffix(".tmp")
    temporary.write_text("1\n" if enabled else "0\n")
    temporary.replace(TREASURE_RECORD_PATH)
    return enabled


# ============================================================
# RESEARCH IMAGE SCAN PRIORITY
# ============================================================

RESEARCH_PRIORITY_PATH = CONFIG_DIR / "research_priority_settings.json"
RESEARCH_PRIORITY_NAMES = ("field", "army building")
_RESEARCH_PRIORITY_LOCK = threading.RLock()


def get_research_priority():
    try:
        data = json.loads(
            RESEARCH_PRIORITY_PATH.read_text(encoding="utf-8")
        )
        priority = data.get("first", "field")

        if priority in RESEARCH_PRIORITY_NAMES:
            return priority

    except (OSError, ValueError, AttributeError):
        pass

    return "field"


def set_research_priority(priority):
    if priority not in RESEARCH_PRIORITY_NAMES:
        raise ValueError("Invalid research priority")

    with _RESEARCH_PRIORITY_LOCK:
        temporary = RESEARCH_PRIORITY_PATH.with_suffix(".tmp")

        temporary.write_text(
            json.dumps({"first": priority}, indent=2) + "\n",
            encoding="utf-8"
        )

        temporary.replace(RESEARCH_PRIORITY_PATH)

    return priority
