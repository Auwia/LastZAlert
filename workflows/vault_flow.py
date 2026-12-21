#!/usr/bin/env python3

from project_paths import RUNTIME_DIR
from project_paths import TEMPLATES_DIR
from project_paths import PROJECT_ROOT
import time
import re
import cv2
import pytesseract

from pathlib import Path
from enum import Enum, auto

from core.bot_utils import (
    adb_tap,
    adb_keyevent,
    crop_roi,
    load_templates,
    match_any,
)

from core.game_calendar import game_day_key
from core.workflow_manager import Workflow, WORKFLOW_MANAGER


BASE_DIR = PROJECT_ROOT
TEMPL_DIR = TEMPLATES_DIR / "vault"
PROGRESS_FILE = RUNTIME_DIR / "vault_progress.txt"

THR = 0.90
DAILY_LIMIT = 2
ACTION_DELAY = 1.5
STATE_TIMEOUT = 25
RETRY_SECONDS = 60

ROIS = {
    "vault_trigger": (0.55, 0.82, 0.80, 0.94),
    "vault_chat": (0.15, 1.00, 0.19, 0.90),
    "vault_map": (0.20, 0.80, 0.30, 0.75),
    "vault_attack": (0.30, 0.70, 0.45, 0.75),
    "vault_march": (0.10, 0.85, 0.43, 0.85),
    "headquarters": (0.70, 1.00, 0.89, 1.00),
}

ROI_PLUNDERS = (0.28, 0.74, 0.375, 0.408)


class VaultState(Enum):
    IDLE = auto()
    TAP_CHAT = auto()
    TAP_VAULT = auto()
    READ_PLUNDERS = auto()
    TAP_MARCH = auto()
    VERIFY_MARCH = auto()
    BACK_TO_HQ = auto()


class VaultFlow:

    def __init__(self, log_fn=print, hq_visible=None):

        self.log = log_fn
        self.hq_visible = hq_visible

        self.state = VaultState.IDLE
        self.next_allowed = 0
        self.ready_at = 0
        self.state_since = 0

        self.templates = {
            name: load_templates(
                str(TEMPL_DIR / f"{name}.png")
            )
            for name in ROIS
            if name != "headquarters"
        }

        self.templates["headquarters"] = []

        for path in TEMPL_DIR.glob("headquarters*.png"):

            self.templates["headquarters"].extend(
                load_templates(str(path))
            )

        self.enabled = all(self.templates.values())

        self.log(
            f"[VAULT] initialized templates_ok={self.enabled}"
        )

    def _read_progress(self):

        if not PROGRESS_FILE.exists():
            return 0

        day, count = PROGRESS_FILE.read_text().strip().split()

        if day != game_day_key():
            return 0

        return int(count)

    def _save_progress(self, count):

        tmp = PROGRESS_FILE.with_suffix(".tmp")

        tmp.write_text(
            f"{game_day_key()} {count}\n"
        )

        tmp.replace(PROGRESS_FILE)

        self.log(
            f"[VAULT] daily progress={count}/{DAILY_LIMIT}"
        )

    def _set_state(self, state, delay=ACTION_DELAY):

        self.state = state
        self.state_since = time.monotonic()
        self.ready_at = self.state_since + delay

        self.log(f"[VAULT] state={state.name}")

    def _match(self, img, name):

        cropped, offset = crop_roi(
            img, ROIS[name]
        )

        match, score, loc, hw = match_any(
            cropped, self.templates[name]
        )

        if not match or score < THR:
            return None, score

        return (
            offset[0] + loc[0] + hw[1] // 2,
            offset[1] + loc[1] + hw[0] // 2
        ), score

    def _tap(self, img, name):

        pos, score = self._match(img, name)

        if pos is None:
            return False

        adb_tap(*pos)

        self.log(
            f"[VAULT] tap {name} score={score:.3f} @{pos}"
        )

        return True

    def _read_plunders(self, img):

        cropped, _ = crop_roi(img, ROI_PLUNDERS)

        gray = cv2.cvtColor(
            cropped, cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray, None, fx=3, fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        try:

            raw = pytesseract.image_to_string(
                gray,
                config="--psm 7",
                timeout=3
            ).strip()

        except RuntimeError:
            return None

        self.log(f"[VAULT] plunders OCR={raw!r}")

        if "plunder" not in raw.lower():
            return None

        match = re.search(r"([0-2])\s*/\s*2", raw)

        if match is None:
            return None

        return int(match.group(1))

    def _exit(self, reason):

        self.log(f"[VAULT] exit: {reason}")

        self.exit_actions = 0

        self._set_state(VaultState.BACK_TO_HQ, 0)

    def _finish(self):

        self.next_allowed = (
            time.monotonic() + RETRY_SECONDS
        )

        self.state = VaultState.IDLE

        WORKFLOW_MANAGER.release(Workflow.VAULT)

        self.log("[VAULT] completed -> IDLE")

    def trigger(self, img):

        if not self.enabled:
            return False

        if self.state != VaultState.IDLE:
            return False

        if time.monotonic() < self.next_allowed:
            return False

        try:

            self.used = self._read_progress()

        except Exception as exc:

            self.log(f"[VAULT] progress read error: {exc}")

            self.next_allowed = (
                time.monotonic() + RETRY_SECONDS
            )

            return False

        if self.used >= DAILY_LIMIT:
            return False

        pos, score = self._match(img, "vault_trigger")

        if pos is None:
            return False

        if self.hq_visible is None or not self.hq_visible(img):
            return False

        if not WORKFLOW_MANAGER.acquire(Workflow.VAULT):
            return False

        self.run_day = game_day_key()
        self.count_candidate = None

        self.log(
            f"[VAULT] trigger score={score:.3f} "
            f"day={self.run_day}"
        )

        adb_tap(*pos)

        self._set_state(VaultState.TAP_CHAT)

        return True

    def step(self, img):

        if self.state == VaultState.IDLE:
            return

        if not WORKFLOW_MANAGER.is_active(Workflow.VAULT):
            self.state = VaultState.IDLE
            return

        try:

            self._step(img)

        except Exception as exc:

            self.log(f"[VAULT] error: {exc}")

            if self.state == VaultState.BACK_TO_HQ:
                self._finish()
            else:
                self._exit("unexpected error")

    def _step(self, img):

        now = time.monotonic()

        if now < self.ready_at:
            return

        if now - self.state_since > STATE_TIMEOUT:

            self.log(
                f"[VAULT][TIMEOUT] state={self.state.name}"
            )

            if self.state == VaultState.BACK_TO_HQ:
                self._finish()
            else:
                self._exit("state timeout")

            return

        if self.state != VaultState.BACK_TO_HQ:

            if game_day_key() != self.run_day:

                self._exit("game day changed")
                return

        # 1. Click the shared vault in Alliance Chat.

        if self.state == VaultState.TAP_CHAT:

            if self._tap(img, "vault_chat"):

                self._set_state(
                    VaultState.TAP_VAULT, 2.0
                )

            return

        # 2. Click vault on map.

        if self.state == VaultState.TAP_VAULT:

            if self._tap(img, "vault_map"):

                self.count_candidate = None

                self._set_state(VaultState.READ_PLUNDERS)

            return

        # 3. Read actual daily limit before Attack.

        if self.state == VaultState.READ_PLUNDERS:

            count = self._read_plunders(img)

            if count is None:

                self.ready_at = now + 0.8
                return

            if self.count_candidate != count:

                self.count_candidate = count
                self.ready_at = now + 0.6
                return

            self.used = max(self.used, count)

            self._save_progress(self.used)

            if self.used >= DAILY_LIMIT:

                self._exit("daily limit reached")
                return

            if self._tap(img, "vault_attack"):

                self._set_state(VaultState.TAP_MARCH)

            return

        # 4. March.

        if self.state == VaultState.TAP_MARCH:

            march, score = self._match(
                img, "vault_march"
            )

            if march is None:
                return

            if self.used >= DAILY_LIMIT:

                self._exit("daily limit reached")
                return

            # Reserve the attempt before tapping March.
            self.used += 1
            self._save_progress(self.used)

            adb_tap(*march)

            self.log(
                f"[VAULT] MARCH tapped score={score:.3f}"
            )

            self._set_state(
                VaultState.VERIFY_MARCH, 2.0
            )

            return

        # 5. Verify that the March dialog closes.

        if self.state == VaultState.VERIFY_MARCH:

            march, _ = self._match(
                img, "vault_march"
            )

            headquarters, _ = self._match(
                img, "headquarters"
            )

            if march is None and headquarters is not None:

                self._exit("march dispatched")

            return

        # 6. Return HQ and release scheduler.

        if self.state == VaultState.BACK_TO_HQ:

            if self.hq_visible(img):

                self._finish()
                return

            if self.exit_actions >= 3:
                return

            if not self._tap(img, "headquarters"):

                adb_keyevent(4)

            self.exit_actions += 1
            self.ready_at = now + ACTION_DELAY
