#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import re
import time
from enum import Enum

import cv2
import numpy as np
import pytesseract

from project_paths import RUNTIME_DIR, TEMPLATES_DIR, PROJECT_ROOT
from core.bot_utils import crop_roi, load_templates, match_any, adb_tap
from core.flow_control import is_flow_enabled
from core.workflow_manager import Workflow, WORKFLOW_MANAGER


XMAS_DIR = TEMPLATES_DIR / "christmas_event"
XMAS_SCHEDULE_FILE = RUNTIME_DIR / "xmas_schedule.txt"
DEBUG_DIR = PROJECT_ROOT / "debug" / "xmas"

RETRY_SEC = 10 * 60
RECHECK_MAX_SEC = 60 * 60
MIN_RECHECK_SEC = 30
ACTION_COOLDOWN_SEC = 2.0
STATE_TIMEOUT_SEC = 20.0
CLEANUP_TIMEOUT_SEC = 24.0

# Normalized ROI: (x_min, x_max, y_min, y_max).
ROI_TRIGGER = (0.58, 0.98, 0.07, 0.37)
ROI_CLAIM = (0.65, 0.99, 0.43, 0.56)
ROI_IDLE = (0.423, 0.577, 0.306, 0.327)
ROI_IDLE_BAR = (0.1025, 0.899, 0.309, 0.324)
ROI_RATE = (0.435, 0.665, 0.459, 0.491)
ROI_COLLECT = (0.25, 0.75, 0.68, 0.78)
ROI_COLLECT_COLOR = (0.31, 0.69, 0.715, 0.750)
ROI_CONGRATULATIONS = (0.05, 0.95, 0.20, 0.35)
ROI_REWARD = (0.474, 0.577, 0.378, 0.401)
ROI_EXIT = (0.78, 0.97, 0.20, 0.28)
ROI_ARROW = (0.0, 0.21, 0.89, 1.0)

MATCHES = {
    "trigger": ("xmas_trigger.png", ROI_TRIGGER, 0.85),
    "claim": ("xmas_claim.png", ROI_CLAIM, 0.85),
    "collect": ("xmas_collect.png", ROI_COLLECT, 0.85),
    "congrat": ("xmas_congratulations.png", ROI_CONGRATULATIONS, 0.80),
    "exit": ("xmas_exit.png", ROI_EXIT, 0.85),
    "arrow": ("xmas_arrow_back.png", ROI_ARROW, 0.85),
}


class XmasState(Enum):
    IDLE = 0
    FIND_XMAS = 1
    FIND_CLAIM = 2
    READ_IDLE_DURATION = 3
    FIND_COLLECT = 4
    WAIT_CONGRATULATIONS = 5
    RECHECK_IDLE_DURATION = 6
    EXIT_POPUP = 7
    EXIT_EVENT = 8
    VERIFY_HOME = 9
    RECOVER = 10


def _white_text_ocr(img, roi, whitelist, cutoff=160):
    crop, _ = crop_roi(img, roi)
    if crop is None or crop.size == 0:
        return ""
    # The game uses white characters with dark outlines.
    low = crop.min(axis=2).astype(np.int16)
    high = crop.max(axis=2).astype(np.int16)
    white = (low > cutoff) & ((high - low) < 65)
    mask = np.where(white, 0, 255).astype(np.uint8)
    mask = cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    mask = cv2.copyMakeBorder(mask, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    return pytesseract.image_to_string(
        mask, config=f"--psm 7 -c tessedit_char_whitelist={whitelist}",
        timeout=3,
    ).strip()


def _parse_idle(raw):
    m = re.fullmatch(r"\s*(\d{1,3}):(\d{2}):(\d{2})\s*", raw)
    if not m:
        return None
    h, minutes, seconds = map(int, m.groups())
    if minutes > 59 or seconds > 59:
        return None
    return h * 3600 + minutes * 60 + seconds


def _parse_rate(raw):
    # Require the hourly suffix, so a partial OCR like "400/" is not accepted.
    m = re.fullmatch(r"([\d,]+)\s*/h", raw)
    if not m:
        return None
    n = m.group(1)
    if not re.fullmatch(r"\d+|\d{1,3}(,\d{3})+", n):
        return None
    return int(n.replace(",", ""))


def _green(crop):
    b, g, r = crop.astype(np.int16).transpose(2, 0, 1)
    return (g > 95) & (g - r > 25) & (g - b > 35)


def _fill_ratio(img):
    crop, _ = crop_roi(img, ROI_IDLE_BAR)
    if crop is None or crop.size == 0:
        return None
    green = _green(crop)
    col = green.mean(axis=0)
    # Even through the white timer digits, green remains above/below them.
    # Use the rightmost green column, but only if the fill starts on the left.
    columns = np.flatnonzero(col > 0.18)
    if not columns.size:
        return 0.0
    width = len(col)
    if columns[0] > width * 0.04:
        return None
    edge = int(columns[-1]) + 1
    if np.mean(col[:edge] > 0.18) < 0.65:
        return None
    return min(1.0, edge / width)


def _collect_is_green(img):
    crop, _ = crop_roi(img, ROI_COLLECT_COLOR)
    if crop is None or crop.size == 0:
        return False
    return float(_green(crop).mean()) >= 0.25


def _schedule_policy(idle, fill):
    """Return (collect_now, seconds_until_check, cap_estimate, target).

    Prefer complete hours and stay below the inferred capacity. If the bar is
    too small to estimate confidently, collect after one full hour rather
    than assuming a fixed capacity. Probe at least hourly for changes.
    """
    cap = None
    if fill is not None and fill >= 0.94:
        return True, MIN_RECHECK_SEC, None, idle
    if fill is not None and 0.08 <= fill < 0.94 and idle > 0:
        cap = idle / fill
        # Keep a buffer for bar/OCR error and scheduler contention.
        target = max(3600, int((cap * 0.95) // 3600) * 3600)
    else:
        target = 3600
    wait = max(MIN_RECHECK_SEC, min(RECHECK_MAX_SEC, target - idle + 5))
    return idle >= target, wait, cap, target


class XmasFlow:
    @property
    def next_allowed(self):
        return self._next_allowed

    @next_allowed.setter
    def next_allowed(self, value):
        self._next_allowed = float(value)
        try:
            XMAS_SCHEDULE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = XMAS_SCHEDULE_FILE.with_suffix(".tmp")
            tmp.write_text(f"{self._next_allowed:.3f}\n", encoding="utf-8")
            tmp.replace(XMAS_SCHEDULE_FILE)
        except OSError as exc:
            self._log(f"schedule save failed: {exc}")

    def __init__(self, log_fn=print):
        self.log = log_fn
        self.state = XmasState.IDLE
        self.state_ts = time.monotonic()
        self.last_action_ts = 0.0
        self.cleanup_started = 0.0
        self.entered_event = False
        self.collect_tapped = False
        self.last_idle = None
        self.rate = None
        self.templates = {}
        for key, (filename, _, _) in MATCHES.items():
            self.templates[key] = load_templates(str(XMAS_DIR / filename))
        self.ready = all(self.templates.values())
        try:
            value = float(XMAS_SCHEDULE_FILE.read_text(encoding="utf-8").strip())
            self._next_allowed = min(max(0.0, value), time.time() + RECHECK_MAX_SEC) if math.isfinite(value) else 0.0
        except (OSError, ValueError):
            self._next_allowed = 0.0
        self._log("initialized")
        if not self.ready:
            self._log("missing template(s): " + ", ".join(k for k, v in self.templates.items() if not v))
        if self._next_allowed > time.time():
            self._log("next scheduled attempt: " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._next_allowed)))

    def _log(self, message):
        self.log(f"[XMAS-FLOW] {message}")

    def _state(self, state):
        self._log(f"{self.state.name} -> {state.name}")
        self.state = state
        self._rate_ocr_attempts = 0
        self.state_ts = time.monotonic()
        self.last_action_ts = self.state_ts

    def _debug(self, img, reason):
        try:
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = DEBUG_DIR / f"{stamp}_{self.state.name}_{reason}.png"
            cv2.imwrite(str(path), img)
            self._log(f"debug: {path}")
        except Exception as exc:
            self._log(f"debug save failed: {exc}")

    def _schedule(self, seconds, reason):
        seconds = max(MIN_RECHECK_SEC, int(seconds))
        self.next_allowed = time.time() + seconds
        self._log(f"{reason}: next check in {seconds}s at "
                  + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.next_allowed)))

    def _match(self, img, key):
        _, roi, thr = MATCHES[key]
        region, (ox, oy) = crop_roi(img, roi)
        if region is None or region.size == 0:
            return None
        name, score, loc, hw = match_any(region, self.templates[key])
        if not name or score < thr:
            return None
        return (ox + loc[0] + hw[1] // 2, oy + loc[1] + hw[0] // 2, score)

    def _tap(self, match, key):
        x, y, score = match
        adb_tap(x, y)
        self._log(f"{key} tap @ {x},{y} score={score:.3f}")

    def _finish(self):
        self._state(XmasState.IDLE)
        # No RELEASE state; release the manager lock exactly as DonationFlow.
        WORKFLOW_MANAGER.release(Workflow.XMAS)

    def _abort(self, img, reason):
        self._log(f"{reason}; retry")
        self._debug(img, "error")
        self._schedule(RETRY_SEC, reason)
        if not self.entered_event:
            self._finish()
            return
        self.cleanup_started = time.monotonic()
        self._state(XmasState.RECOVER)

    def trigger(self):
        if (not self.ready or not is_flow_enabled("xmas")
                or self.state != XmasState.IDLE or time.time() < self.next_allowed):
            return
        if not WORKFLOW_MANAGER.acquire(Workflow.XMAS):
            return
        self.entered_event = False
        self.collect_tapped = False
        self.last_idle = None
        self.rate = None
        self.cleanup_started = 0.0
        self._state(XmasState.FIND_XMAS)

    def _read_metrics(self, img):
        raw = _white_text_ocr(img, ROI_IDLE, "0123456789:")
        idle = _parse_idle(raw)
        if idle is None:
            self._log(f"idle OCR failed: {raw!r}")
            return None
        fill = _fill_ratio(img)
        cutoff = (200, 180, 160)[min(self._rate_ocr_attempts, 2)]
        rate_raw = _white_text_ocr(img, ROI_RATE, "0123456789,/h", cutoff=cutoff)
        rate = _parse_rate(rate_raw)

        if rate is None:
            self._rate_ocr_attempts += 1
            self._log(f"rate OCR retry {self._rate_ocr_attempts}/3 raw={rate_raw!r}")

            if self._rate_ocr_attempts < 3:
                return None

            self._debug(img, "rate_ocr_failed")

        self.rate = rate
        self._log(f"idle={raw} ({idle}s) fill={f'{fill:.1%}' if fill is not None else '?'} "
                  f"rate={rate if rate is not None else '?'} /h (OCR={rate_raw!r})")
        return idle, fill

    def _close_congrat(self, img):
        # The congratulations overlay is dismissed by tapping a neutral area,
        # away from Collect, the close button, and the Animal Helper controls.
        h, w = img.shape[:2]
        adb_tap(int(w * 0.50), int(h * 0.50))
        self._log("congratulations dismissed")

    def step(self, img):
        if self.state == XmasState.IDLE or not WORKFLOW_MANAGER.is_active(Workflow.XMAS):
            return
        now = time.monotonic()
        if now - self.last_action_ts < ACTION_COOLDOWN_SEC:
            return
        self.last_action_ts = now
        try:
            self._step(img, now)
        except Exception as exc:
            if self.state in (XmasState.RECOVER, XmasState.VERIFY_HOME):
                self._log(f"cleanup error: {exc}")
                if now - self.state_ts > CLEANUP_TIMEOUT_SEC:
                    self._finish()
            else:
                self._abort(img, f"exception: {exc}")

    def _step(self, img, now):
        state = self.state
        cleanup = state in (XmasState.EXIT_POPUP, XmasState.EXIT_EVENT, XmasState.VERIFY_HOME, XmasState.RECOVER)
        if not cleanup and not is_flow_enabled("xmas"):
            self._abort(img, "disabled during workflow")
            return
        if state == XmasState.RECOVER:
            if now - self.cleanup_started > CLEANUP_TIMEOUT_SEC:
                self._log("cleanup timeout; home not verified (no blind tap)")
                self._debug(img, "cleanup_timeout")
                self._finish()
                return
            if self._match(img, "congrat"):
                self._close_congrat(img)
            elif (match := self._match(img, "exit")):
                self._tap(match, "exit")
            elif self._match(img, "trigger"):
                self._log("home verified after recovery")
                self._finish()
            elif (match := self._match(img, "arrow")):
                self._tap(match, "arrow")
            return

        if now - self.state_ts > STATE_TIMEOUT_SEC:
            self._abort(img, f"timeout in {state.name}")
            return

        if state == XmasState.FIND_XMAS:
            if (match := self._match(img, "trigger")):
                self.entered_event = True
                self._tap(match, "trigger")
                self._state(XmasState.FIND_CLAIM)
            return

        if state == XmasState.FIND_CLAIM:
            if (match := self._match(img, "claim")):
                self._tap(match, "claim")
                self._state(XmasState.READ_IDLE_DURATION)
            return

        if state in (XmasState.READ_IDLE_DURATION, XmasState.RECHECK_IDLE_DURATION):
            if not self._match(img, "exit") or self._match(img, "congrat"):
                return
            metrics = self._read_metrics(img)
            if metrics is None:
                return
            idle, fill = metrics
            collect, delay, cap, target = _schedule_policy(idle, fill)
            self._log(f"cap_estimate={cap/3600:.2f}h target={target/3600:.2f}h" if cap else
                      f"cap_estimate=unknown target={target/3600:.2f}h")
            if state == XmasState.RECHECK_IDLE_DURATION:
                if self.last_idle is not None and idle >= self.last_idle:
                    self._debug(img, "idle_not_reduced")
                    self._schedule(RETRY_SEC, "collect not confirmed by idle reduction")
                else:
                    self._schedule(delay, "post-collect")
                self._state(XmasState.EXIT_POPUP)
                return
            self.last_idle = idle
            if collect and _collect_is_green(img):
                self._state(XmasState.FIND_COLLECT)
            else:
                self._schedule(MIN_RECHECK_SEC if collect else delay,
                               "Collect not enabled yet" if collect else "waiting for target idle duration")
                self._state(XmasState.EXIT_POPUP)
            return

        if state == XmasState.FIND_COLLECT:
            if self.collect_tapped:
                return
            if self._match(img, "exit") and _collect_is_green(img):
                if (match := self._match(img, "collect")):
                    self.collect_tapped = True
                    self._tap(match, "collect")
                    self._state(XmasState.WAIT_CONGRATULATIONS)
            return

        if state == XmasState.WAIT_CONGRATULATIONS:
            if self._match(img, "congrat"):
                raw = _white_text_ocr(img, ROI_REWARD, "0123456789.KMB,", cutoff=160)
                if re.fullmatch(r"\d+(?:[.,]\d+)?[KMB]?", raw):
                    self._log(f"collected Supply Token: {raw}")
                else:
                    self._log(f"collection confirmed; reward OCR unreadable: {raw!r}")
                    self._debug(img, "reward_ocr")
                self._close_congrat(img)
                self._state(XmasState.RECHECK_IDLE_DURATION)
            return

        if state == XmasState.EXIT_POPUP:
            if (match := self._match(img, "exit")):
                self._tap(match, "exit")
                self._state(XmasState.EXIT_EVENT)
            return

        if state == XmasState.EXIT_EVENT:
            if not self._match(img, "exit") and not self._match(img, "congrat"):
                if (match := self._match(img, "arrow")):
                    self._tap(match, "arrow")
                    self._state(XmasState.VERIFY_HOME)
            return

        if state == XmasState.VERIFY_HOME:
            if self._match(img, "trigger"):
                self._log("home verified; completed")
                self._finish()
