#!/usr/bin/env python3
from project_paths import TEMPLATES_DIR
from core.game_calendar import game_weekday

import time
import re
import cv2
import pytesseract
import numpy as np

from datetime import datetime
from enum import Enum, auto

from core.bot_utils import (
    adb_tap,
    adb_keyevent,
    crop_roi,
    load_templates,
    match_any,
)

from core.workflow_manager import Workflow, WORKFLOW_MANAGER


ACTION_DELAY = 1.8
STATE_TIMEOUT = 30
ERROR_COOLDOWN = 600
SUCCESS_COOLDOWN = 30

TRUCK_TRIGGER_ROI = (0.00, 0.23, 0.10, 0.90)

THRESHOLDS = {
    "truck_available": 0.98,
    "my_truck": 0.80,
    "truck_add": 0.90,
    "truck_chest": 0.90,
    "truck_congratulations": 0.90,
    "truck_back_arrow": 0.90,
    "truck_refresh": 0.90,
    "truck_confirm": 0.90,
    "truck_go": 0.90,
    "truck_deploy_escort": 0.90,
    "truck_select_all": 0.90,
    "truck_save": 0.90,
    "truck_gold": 0.90,
    "universal_fragment": 0.90,
}

ROIS = {
    "truck_available": TRUCK_TRIGGER_ROI,
    "my_truck": (0.55, 1.00, 0.91, 1.00),
    "truck_chest": (0.10, 0.90, 0.10, 0.55),
    "truck_congratulations": (0.10, 0.90, 0.20, 0.35),
    "truck_back_arrow": (0.00, 0.20, 0.90, 1.00),
    "truck_refresh": (0.78, 1.00, 0.45, 0.58),
    "truck_confirm": (0.04, 0.50, 0.51, 0.62),
    "truck_go": (0.20, 0.80, 0.78, 0.89),
    "truck_deploy_escort": (0.20, 0.80, 0.78, 0.89),
    "truck_select_all": (0.12, 0.57, 0.91, 1.00),
    "truck_save": (0.55, 1.00, 0.91, 1.00),
    "truck_gold": (0.65, 0.98, 0.16, 0.40),
    "universal_fragment": (0.10, 0.87, 0.52, 0.66),
}

SLOT_ROIS = (
    (0.15, 0.85, 0.18, 0.30),
    (0.15, 0.85, 0.30, 0.41),
    (0.15, 0.85, 0.41, 0.53),
)

COUNT_ROI = (0.08, 0.64, 0.022, 0.065)


class TruckState(Enum):
    IDLE = auto()
    MY_TRUCK = auto()
    CHECK_LIST = auto()
    CLAIM_CHEST = auto()
    CHEST_BACK = auto()
    CHECK_REWARDS = auto()
    ESCORT_SELECT_ALL = auto()
    ESCORT_SAVE = auto()
    ESCORT_VERIFY = auto()
    WAIT_REFRESH = auto()
    WAIT_REFRESH_CONFIRMED = auto()
    VERIFY_GO = auto()
    BACK_TO_HQ = auto()


class TruckFlow:

    def __init__(self, log_fn=print, hq_visible=None):
        self.log = log_fn
        self.hq_visible = hq_visible
        self.state = TruckState.IDLE
        self.next_allowed = 0
        self.ready_at = 0
        self.state_since = 0

        self.templates = {
            name: load_templates(str(TEMPLATES_DIR / f"truck/{name}.png"))
            for name in THRESHOLDS
        }

        self.template_cache = {}
        self.enabled = all(self.templates.values())

        self.log(
            f"[TRUCK] initialized templates_ok={self.enabled}"
        )

    def _set_state(self, state, delay=ACTION_DELAY):
        self.state = state
        self.state_since = time.monotonic()
        self.ready_at = self.state_since + delay

        self.log(f"[TRUCK] state={state.name}")

    def _match(self, img, name, roi=None):
        roi = roi or ROIS[name]
        cropped, offset = crop_roi(img, roi)

        width = img.shape[1]
        key = (name, width)

        if key not in self.template_cache:

            base_scale = width / 1080.0

            extra_scales = {
                "universal_fragment": (1.0,),
                "truck_confirm": (0.80, 0.82, 0.85),
            }.get(name, (1.0,))

            resized = []

            for filename, template in self.templates[name]:
                for extra in extra_scales:

                    scale = base_scale * extra

                    tw = max(1, round(template.shape[1] * scale))
                    th = max(1, round(template.shape[0] * scale))

                    variant = cv2.resize(template, (tw, th))

                    resized.append((filename, variant))

            self.template_cache[key] = resized

        match, score, loc, hw = match_any(
            cropped,
            self.template_cache[key]
        )

        if not match or score < THRESHOLDS[name]:
            return None, score

        x = offset[0] + loc[0] + hw[1] // 2
        y = offset[1] + loc[1] + hw[0] // 2

        return (x, y), score

    def _tap(self, img, name, roi=None):
        pos, score = self._match(img, name, roi)

        if pos is None:
            return False

        adb_tap(*pos)

        self.log(
            f"[TRUCK] tap {name} score={score:.3f} @{pos}"
        )

        return True

    def _ocr(self, img, roi, psm=7):
        cropped, _ = crop_roi(img, roi)
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

        gray = cv2.resize(
            gray, None, fx=2, fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        return pytesseract.image_to_string(
            gray,
            config=f"--psm {psm}",
            timeout=3
        ).strip()

    def _read_count(self, img):

        # Do not confuse Others' Trucks with My Truck.
        try:
            raw = self._ocr(img, COUNT_ROI)
        except Exception as exc:
            self.log(f"[TRUCK] OCR error: {exc}")
            return None

        normalized = re.sub(r"\s+", "", raw.lower())

        if "tradecount" not in normalized:
            return None

        match = re.search(r"([0-4])/4", normalized)

        if not match:
            self.log(f"[TRUCK] count OCR unclear: {raw!r}")
            return None

        return int(match.group(1))

    def _stable_count(self, img):
        count = self._read_count(img)

        if count is None:
            self.count_candidate = None
            return None

        if self.count_candidate != count:
            self.count_candidate = count
            self.ready_at = time.monotonic() + 0.6
            return None

        return count

    def _available_slots(self, img):
        slots = []

        for index, roi in enumerate(SLOT_ROIS, start=1):
            pos, score = self._match(img, "truck_add", roi)

            if pos is not None:
                slots.append((index, pos))

        return slots

    def _reward_signature(self, img):
        # Includes cargo grade, rewards and refresh-ticket area.
        cropped, _ = crop_roi(
            img, (0.08, 0.97, 0.20, 0.67)
        )

        return cv2.resize(cropped, (180, 220))

    def _refresh_changed(self, img):
        current = self._reward_signature(img)

        difference = np.mean(
            cv2.absdiff(current, self.previous_rewards)
        )

        return difference > 0.8

    def _exit(self, reason, cooldown):
        self.log(f"[TRUCK] exit: {reason}")
        self.exit_cooldown = cooldown
        self.exit_actions = 0
        self._set_state(TruckState.BACK_TO_HQ, 0)

    def _finish(self):
        self.next_allowed = (
            time.monotonic() + self.exit_cooldown
        )

        self.state = TruckState.IDLE

        WORKFLOW_MANAGER.release(Workflow.TRUCK)

        self.log("[TRUCK] completed -> IDLE")

    def trigger(self, img):
        if not self.enabled:
            return False

        if self.state != TruckState.IDLE:
            return False

        if time.monotonic() < self.next_allowed:
            return False

        pos, score = self._match(img, "truck_available")

        if pos is None:
            return False

        if self.hq_visible is None or not self.hq_visible(img):
            return False

        if not WORKFLOW_MANAGER.acquire(Workflow.TRUCK):
            return False

        self.wednesday = game_weekday() == 2
        self.skipped_slots = set()
        self.count_candidate = None
        self.current_slot = None
        self.initial_count = None
        self.refresh_count = 0
        self.go_tapped = False

        self.log(
            f"[TRUCK] trigger score={score:.3f} "
            f"wednesday={self.wednesday}"
        )

        adb_tap(*pos)

        self._set_state(TruckState.MY_TRUCK)

        return True

    def step(self, img):

        if self.state == TruckState.IDLE:
            return

        if not WORKFLOW_MANAGER.is_active(Workflow.TRUCK):
            self.state = TruckState.IDLE
            return

        now = time.monotonic()

        if now < self.ready_at:
            return

        if now - self.state_since > STATE_TIMEOUT:

            self.log(
                f"[TRUCK][TIMEOUT] state={self.state.name}"
            )

            if self.state == TruckState.BACK_TO_HQ:
                self._finish()
            else:
                self._exit("state timeout", ERROR_COOLDOWN)

            return

        if self.state == TruckState.MY_TRUCK:

            if self._tap(img, "my_truck"):
                self.count_candidate = None
                self._set_state(TruckState.CHECK_LIST)

            return

        if self.state == TruckState.CHECK_LIST:

            count = self._stable_count(img)

            if count is None:
                self.ready_at = max(
                    self.ready_at,
                    now + 0.6
                )
                return

            chest, score = self._match(img, "truck_chest")

            if chest is not None:
                adb_tap(*chest)
                self.log(
                    f"[TRUCK] collecting chest score={score:.3f}"
                )
                self._set_state(TruckState.CLAIM_CHEST)
                return

            self.log(f"[TRUCK] today's trade count={count}/4")

            if count >= 4:
                self._exit("daily limit reached", ERROR_COOLDOWN)
                return

            slots = self._available_slots(img)

            remaining = [
                (index, pos)
                for index, pos in slots
                if index not in self.skipped_slots
            ]

            if not remaining:
                self._exit("no available slot", ERROR_COOLDOWN)
                return

            self.current_slot, pos = remaining[0]
            self.last_slot = len(remaining) == 1
            self.initial_count = count

            self.log(
                f"[TRUCK] opening slot={self.current_slot} "
                f"last_available={self.last_slot}"
            )

            adb_tap(*pos)

            self._set_state(TruckState.CHECK_REWARDS)
            return

        if self.state == TruckState.CLAIM_CHEST:

            popup, score = self._match(
                img, "truck_congratulations"
            )

            if popup is not None:
                h, w = img.shape[:2]
                adb_tap(w // 2, int(h * 0.77))

                self.log(
                    f"[TRUCK] congratulations closed "
                    f"score={score:.3f}"
                )

                self._set_state(TruckState.CHEST_BACK)
                return

            return

        if self.state == TruckState.CHEST_BACK:

            if self._tap(img, "truck_back_arrow"):
                self.count_candidate = None
                self._set_state(TruckState.CHECK_LIST)

            return

        if self.state == TruckState.CHECK_REWARDS:

            refresh, refresh_score = self._match(
                img, "truck_refresh"
            )

            if refresh is None:
                return

            fragment, fragment_score = self._match(
                img, "universal_fragment"
            )

            gold, gold_score = self._match(
                img, "truck_gold"
            )

            has_fragment = fragment is not None
            has_gold = gold is not None

            self.log(
                f"[TRUCK] slot={self.current_slot} "
                f"fragment={has_fragment} "
                f"score={fragment_score:.3f} "
                f"gold={has_gold} score={gold_score:.3f}"
            )

            if has_fragment:

                if not self.wednesday or has_gold:

                    if not self.go_tapped:

                        go, go_score = self._match(
                            img, "truck_go"
                        )

                        if go is not None:
                            self.go_tapped = True
                            adb_tap(*go)

                            self.log(
                                f"[TRUCK] GO tapped "
                                f"score={go_score:.3f}"
                            )

                            self.count_candidate = None
                            self._set_state(TruckState.VERIFY_GO)

                        elif self._tap(img, "truck_deploy_escort"):

                            self._set_state(
                                TruckState.ESCORT_SELECT_ALL
                            )

                        else:

                            self.ready_at = now + 1.0

                    return

                if not self.last_slot:
                    if self._tap(img, "truck_back_arrow"):

                        self.skipped_slots.add(self.current_slot)

                        self.log(
                            f"[TRUCK] Wednesday: preserving "
                            f"fragment in slot {self.current_slot}"
                        )

                        self.count_candidate = None
                        self._set_state(TruckState.CHECK_LIST)

                    return

            self.previous_rewards = self._reward_signature(img)

            adb_tap(*refresh)

            self.refresh_count += 1

            self.log(
                f"[TRUCK] refresh #{self.refresh_count} "
                f"score={refresh_score:.3f}"
            )

            self._set_state(TruckState.WAIT_REFRESH)

            return

        if self.state == TruckState.ESCORT_SELECT_ALL:

            if self._tap(img, "truck_select_all"):

                self._set_state(TruckState.ESCORT_SAVE)

            return

        if self.state == TruckState.ESCORT_SAVE:

            if self._tap(img, "truck_save"):

                self._set_state(TruckState.ESCORT_VERIFY)

            return

        if self.state == TruckState.ESCORT_VERIFY:

            go, go_score = self._match(img, "truck_go")
            refresh, _ = self._match(img, "truck_refresh")

            if go is not None and refresh is not None:

                self.log(
                    f"[TRUCK] escorts deployed successfully "
                    f"go_score={go_score:.3f}"
                )

                self._set_state(
                    TruckState.CHECK_REWARDS, 0.5
                )

            return

        if self.state == TruckState.WAIT_REFRESH:

            confirm, score = self._match(
                img, "truck_confirm"
            )

            if confirm is not None:

                try:
                    message = self._ocr(
                        img,
                        (0.06, 0.94, 0.39, 0.46),
                        psm=6
                    ).lower()
                except Exception:
                    return

                if "refresh" in message and "fragment" in message:

                    adb_tap(*confirm)

                    self.log(
                        f"[TRUCK] refresh confirmed "
                        f"score={score:.3f}"
                    )

                    self._set_state(
                        TruckState.WAIT_REFRESH_CONFIRMED
                    )

                return

        if self.state in (
            TruckState.WAIT_REFRESH,
            TruckState.WAIT_REFRESH_CONFIRMED,
        ):

            refresh, _ = self._match(img, "truck_refresh")
            confirm, _ = self._match(img, "truck_confirm")

            if (
                refresh is not None
                and confirm is None
                and self._refresh_changed(img)
            ):
                self._set_state(
                    TruckState.CHECK_REWARDS, 0.5
                )

            return

        if self.state == TruckState.VERIFY_GO:

            refresh, _ = self._match(img, "truck_refresh")

            if refresh is not None:
                return

            count = self._stable_count(img)

            if count is None:
                return

            if count == self.initial_count + 1:

                self.log(
                    f"[TRUCK] dispatched successfully "
                    f"{self.initial_count}/4 -> {count}/4 "
                    f"refreshes={self.refresh_count}"
                )

                self._exit(
                    "truck dispatched",
                    SUCCESS_COOLDOWN
                )

            return

        if self.state == TruckState.BACK_TO_HQ:

            if self.hq_visible(img):
                self._finish()
                return

            if self.exit_actions >= 3:
                return

            if not self._tap(img, "truck_back_arrow"):
                adb_keyevent(4)

            self.exit_actions += 1
            self.ready_at = time.monotonic() + ACTION_DELAY
