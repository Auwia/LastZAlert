
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import cv2
from enum import Enum, auto

from project_paths import TEMPLATES_DIR, PROJECT_ROOT
from core.bot_utils import adb_tap, load_templates, match_any, crop_roi
from core.workflow_manager import Workflow, WORKFLOW_MANAGER
from core.flow_control import is_flow_enabled
from config.troops_schedule import troops_schedule_active

THR = 0.85
THR_RESOURCE = 0.75
ACTION_WAIT = 2.0
POPUP_WAIT = 8.0
TIMEOUT = 20.0
SCAN_INTERVAL = 10.0

ROI_TRIGGER = (0.08, 0.98, 0.08, 0.87)
ROI_TRAIN = (0.54, 0.995, 0.90, 0.998)
ROI_BACK = (0.0, 0.20, 0.89, 1.0)
ROI_FULL = (0.0, 1.0, 0.0, 1.0)

TROOP_TYPES = ("assoulter", "shooter", "rider")
DEBUG_DIR = PROJECT_ROOT / "debug" / "troops"


class TroopsState(Enum):
    IDLE = auto()
    COLLECT_TROOPS = auto()
    FIND_HELMET = auto()
    FIND_TRAIN = auto()
    CHECK_REPLENISH = auto()
    REPLENISH_CONFIRM = auto()
    RETURN_HQ = auto()
    VERIFY_HOME = auto()
    RECOVER = auto()


class TroopsFlow:

    def __init__(self, log_fn=print, hq_visible=None):
        self.log = log_fn
        self.hq_visible = hq_visible
        self.state = TroopsState.IDLE
        self.state_ts = time.monotonic()
        self.last_action_ts = 0.0
        self.next_scan_ts = 0.0

        self.templates = {
            key: load_templates(
                str(TEMPLATES_DIR / "troops" / f"{key}.png")
            )
            for key in (
                *TROOP_TYPES,
                "elmo", "train", "back_arrow",
                "replenish", "confirm"
            )
        }

        self.ready = all(self.templates.values())
        self._log(f"initialized ready={self.ready}")

    def _log(self, msg):
        self.log(f"[TROOPS-FLOW] {msg}")

    def _in_schedule(self):
        return troops_schedule_active()

    def _home(self, img):
        if self.hq_visible is None:
            return False
        result = self.hq_visible(img)
        return bool(
            result[0] if isinstance(result, tuple) else result
        )

    def _state(self, state):
        self._log(f"{self.state.name} -> {state.name}")
        self.state = state
        self.state_ts = time.monotonic()
        self.last_action_ts = self.state_ts

    def _match(self, img, key, roi, threshold=THR):
        region, coords = crop_roi(img, roi)
        if region is None or region.size == 0:
            return None

        name, score, loc, hw = match_any(
            region, self.templates[key]
        )

        if not name or score < threshold:
            return None

        return (
            coords[0] + loc[0] + hw[1] // 2,
            coords[1] + loc[1] + hw[0] // 2,
            score
        )

    def _local_roi(self, img):
        h, w = img.shape[:2]
        x, y = self.target

        return (
            max(0, x / w - 0.115),
            min(1, x / w + 0.115),
            max(0, y / h - 0.075),
            min(1, y / h + 0.075)
        )

    def _tap(self, match, key):
        x, y, score = match
        adb_tap(x, y)
        self._log(f"{key} tap @ {x},{y} score={score:.3f}")

    def _debug(self, img, reason):
        try:
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            path = DEBUG_DIR / (
                f"{time.strftime('%Y%m%d_%H%M%S')}_"
                f"{self.state.name}_{reason}.png"
            )
            cv2.imwrite(str(path), img)
            self._log(f"debug={path}")
        except Exception as exc:
            self._log(f"debug error: {exc}")

    def _finish(self, reason, success=False):
        self._log(reason)
        self.next_scan_ts = time.monotonic() + (
            5 if success else 120
        )
        self._state(TroopsState.IDLE)
        WORKFLOW_MANAGER.release(Workflow.TROOPS)

    def _abort(self, img, reason):
        self._log(reason)
        self._debug(img, "error")

        if not self.opened_training or self._home(img):
            self._finish("aborted")
        else:
            self._state(TroopsState.RECOVER)

    def trigger(self, img):
        if (
            not self.ready
            or self.state != TroopsState.IDLE
            or not is_flow_enabled("troops")
            or not self._in_schedule()
            or time.monotonic() < self.next_scan_ts
        ):
            return

        self.next_scan_ts = time.monotonic() + SCAN_INTERVAL

        if not self._home(img):
            return

        if not WORKFLOW_MANAGER.can_run(Workflow.TROOPS):
            return

        best = None

        for key in TROOP_TYPES:
            match = self._match(img, key, ROI_TRIGGER)
            if match and (best is None or match[2] > best[1][2]):
                best = (key, match)

        if best is None:
            return

        if not WORKFLOW_MANAGER.acquire(Workflow.TROOPS):
            return

        self.target_key, match = best
        self.target = match[:2]
        self.opened_training = False
        self.train_taps = 0
        self.replenishments = 0

        self._log(
            f"trigger {self.target_key} score={match[2]:.3f}"
        )
        self._state(TroopsState.COLLECT_TROOPS)

    def step(self, img):
        if self.state == TroopsState.IDLE:
            return

        if not WORKFLOW_MANAGER.is_active(Workflow.TROOPS):
            return

        now = time.monotonic()

        if now - self.last_action_ts < ACTION_WAIT:
            return

        self.last_action_ts = now

        try:
            self._step(img, now)
        except Exception as exc:
            if self.state == TroopsState.RECOVER:
                self._finish(f"recovery error: {exc}")
            else:
                self._abort(img, f"error: {exc}")

    def _step(self, img, now):
        state = self.state

        if state == TroopsState.RECOVER:
            if self._home(img):
                self._finish("recovered to HQ")
                return

            if now - self.state_ts > TIMEOUT:
                self._debug(img, "recovery_timeout")
                self._finish("recovery timeout")
                return

            match = self._match(img, "back_arrow", ROI_BACK)
            if match:
                self._tap(match, "back_arrow recovery")
            return

        if now - self.state_ts > TIMEOUT:
            self._abort(img, f"timeout: {state.name}")
            return

        if state == TroopsState.COLLECT_TROOPS:
            if not self._in_schedule() or not is_flow_enabled("troops"):
                self._finish("outside schedule or disabled")
                return

            if not self._home(img):
                return

            match = self._match(
                img, self.target_key, self._local_roi(img)
            )
            if match:
                self.target = match[:2]
                self._tap(match, f"collect {self.target_key}")
                self._state(TroopsState.FIND_HELMET)
            return

        if state == TroopsState.FIND_HELMET:
            match = self._match(
                img, "elmo", self._local_roi(img)
            )
            if match:
                self.opened_training = True
                self._tap(match, "helmet")
                self._state(TroopsState.FIND_TRAIN)
            return

        if state == TroopsState.FIND_TRAIN:
            if self.train_taps and self._home(img):
                self._finish("returned to HQ after replenish")
                return

            match = self._match(img, "train", ROI_TRAIN)
            if match:
                self.train_taps += 1
                self._tap(match, f"train {self.target_key}")
                self._state(TroopsState.CHECK_REPLENISH)
            return

        if state == TroopsState.CHECK_REPLENISH:
            match = self._match(
                img, "replenish", ROI_FULL, THR_RESOURCE
            )

            if match:
                if self.replenishments >= 2:
                    self._abort(img, "replenish retry limit")
                    return

                self.replenishments += 1
                self._tap(match, "replenish all")
                self._state(TroopsState.REPLENISH_CONFIRM)
                return

            if now - self.state_ts < POPUP_WAIT:
                return

            self._log("no replenish popup -> RETURN_HQ")

            if self._match(img, "train", ROI_TRAIN):
                self._log("Train still visible: not verified")
                self._debug(img, "train_still_visible")

            self._state(TroopsState.RETURN_HQ)
            return

        if state == TroopsState.REPLENISH_CONFIRM:
            match = self._match(
                img, "confirm", ROI_FULL, THR_RESOURCE
            )

            if match:
                self._tap(match, "replenish confirmed")
                self._state(TroopsState.FIND_TRAIN)
            return

        if state == TroopsState.RETURN_HQ:
            if self._home(img):
                self._finish("returned to HQ", success=True)
                return

            match = self._match(img, "back_arrow", ROI_BACK)
            if match:
                self._tap(match, "back_arrow")
                self._state(TroopsState.VERIFY_HOME)
            return

        if state == TroopsState.VERIFY_HOME:
            if self._home(img):
                self._finish(
                    f"{self.target_key} completed", success=True
                )
