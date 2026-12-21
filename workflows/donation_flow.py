#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from project_paths import RUNTIME_DIR
from project_paths import TEMPLATES_DIR
import time
import re
import os
import cv2
import pytesseract
from enum import Enum
from typing import Optional

from config.donation_settings import read_donation_settings
from core.workflow_manager import Workflow, WORKFLOW_MANAGER
from core.bot_utils import load_image, crop_roi, load_templates, match_any, adb_tap, adb_long_press

# ============================================================
# DEBUG
# ============================================================

DEBUG_DONATION = False
DEBUG_DIR = "debug/donation"
os.makedirs(DEBUG_DIR, exist_ok=True)

def dbg_log(log_fn, msg):
    if DEBUG_DONATION:
        log_fn(msg)

# ============================================================
# CONFIG (INVARIATA)
# ============================================================

THR = 0.85
THR_RECOMMENDED = 0.56

ROI_ALLIANCE_ICON = (0.85, 0.98, 0.75, 0.95)
ROI_ALLIANCE_TECH = (0.0, 1.0, 0.0, 1.0)
ROI_RECOMMENDED   = (0.0, 1.0, 0.0, 1.0)
ROI_DONATE_BUTTON = (0.20, 0.80, 0.70, 0.90)
#ROI_TECH_BADGE = (0.40, 0.50, 0.585, 0.62)
ROI_TECH_BADGE = (0.42, 0.52, 0.612, 0.647)

ROI_ATTEMPTS = (0.45, 0.85, 0.62, 0.75)
ROI_COOLDOWN = (0.20, 0.95, 0.70, 0.92)

DEFAULT_COOLDOWN = 60
ACTION_COOLDOWN_SEC = 1.0

DONATION_HOLD_MS = 7000   # 7 secondi tengono premuto

# ============================================================
# OCR
# ============================================================

def _ocr_badge_number(img) -> Optional[int]:
    if img is None or img.size == 0:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # tieni solo il bianco del numero
    mask = cv2.inRange(hsv, (0,0,200), (180,40,255))
    
    mask = cv2.resize(mask, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)

    txt = pytesseract.image_to_string(
        mask, config="--psm 6 -c tessedit_char_whitelist=0123456789"
    ).strip()
    m = re.search(r"\d+", txt)
    return int(m.group(0)) if m else None

def _ocr_text(img):
    if img is None or img.size == 0:
        return ""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)[1]
    return pytesseract.image_to_string(gray, config="--psm 6")

def _parse_attempts(txt: str):
    m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))

def _parse_cooldown_seconds(txt: str) -> int:
    m = re.search(r"(\d+):(\d+):(\d+)", txt)
    if not m:
        return DEFAULT_COOLDOWN
    h, m_, s = map(int, m.groups())
    return h * 3600 + m_ * 60 + s

# ============================================================
# TEMPLATES (INVARIATI)
# ============================================================

def _load_donation_templates():
    def pick(path1, path2):
        t = load_templates(path1)
        if t:
            return t
        return load_templates(path2)

    return {
        "alliance_icon":   pick(str(TEMPLATES_DIR / "donation/alliance_icon.png"),   "alliance_icon.png"),
        "alliance_button": pick(str(TEMPLATES_DIR / "donation/alliance_button.png"), "alliance_button.png"),
        "recommended":     pick(str(TEMPLATES_DIR / "donation/recommended.png"),     "recommended.png"),
        "donate_button":   pick(str(TEMPLATES_DIR / "donation/donate_button.png"),   "donate_button.png"),
        "donate_yellow": load_templates(str(TEMPLATES_DIR / "donation/donate_yellow.png")),
    }

# ============================================================
# FLOW STATE
# ============================================================

class DonationState(Enum):
    IDLE = 0
    FIND_ALLIANCE_ICON = 1
    WAIT_ALLIANCE_MENU = 2
    FIND_TECH_BUTTON = 3
    FIND_RECOMMENDED = 4
    READ_ATTEMPTS = 5
    DONATE_LOOP = 6
    READ_COOLDOWN = 7

# ============================================================
# DONATION FLOW
# ============================================================

DONATION_SCHEDULE_FILE = str(RUNTIME_DIR / "donation_schedule.txt")
DONATION_RETRY_SECONDS = 10 * 60
DONATION_ICON_TIMEOUT_SEC = 5


class DonationFlow:
    @property
    def next_allowed(self):
        return self._next_allowed

    @next_allowed.setter
    def next_allowed(self, value):
        self._next_allowed = float(value)
        try:
            from pathlib import Path
            Path(DONATION_SCHEDULE_FILE).write_text(
                f"{self._next_allowed:.3f}\n",
                encoding="utf-8"
            )
        except OSError as exc:
            self.log(f"[DONATION-FLOW] schedule save failed: {exc}")

    def _load_schedule(self):
        try:
            from pathlib import Path
            value = float(
                Path(DONATION_SCHEDULE_FILE)
                .read_text(encoding="utf-8")
                .strip()
            )
            self._next_allowed = max(0.0, value)
        except (OSError, ValueError):
            self._next_allowed = 0.0

        if self._next_allowed > time.time():
            self.log(
                "[DONATION-FLOW] next scheduled attempt: "
                + time.strftime(
                    "%Y-%m-%d %H:%M:%S",
                    time.localtime(self._next_allowed)
                )
            )

    def __init__(self, log_fn=print, get_video_stream=None):
        self.log = log_fn
        self.get_video_stream = get_video_stream
        self.state = DonationState.IDLE
        self.last_action_ts = 0.0
        self.attempts_left = 0
        self._load_schedule()
        self.started_ts = 0.0
        self.initial_attempts = 0
        self.last_progress_ts = 0.0

        self.templates = _load_donation_templates()
        self.log("[DONATION-FLOW] inizializzato")

    # --------------------------------------------------------

    def _cooldown_ok(self) -> bool:
        return (time.time() - self.last_action_ts) >= ACTION_COOLDOWN_SEC

    def _mark_action(self):
        self.last_action_ts = time.time()

    # --------------------------------------------------------

    def trigger(self):
        if WORKFLOW_MANAGER.is_active(Workflow.TREASURE):
            return
        if self.state != DonationState.IDLE:
            return  # Già in corso, ignora
        if time.time() < self.next_allowed:
            return
        if not WORKFLOW_MANAGER.can_run(Workflow.GENERIC):
            return
        if not WORKFLOW_MANAGER.acquire(Workflow.DONATION):
            return

        self.started_ts = time.time()
        self.last_progress_ts = time.time()
    
        self.state = DonationState.FIND_ALLIANCE_ICON
        self._mark_action()
        self.log("[DONATION-FLOW] trigger -> FIND_ALLIANCE_ICON")

    # --------------------------------------------------------

    def step(self, img):
        if self.state == DonationState.IDLE:
            return

        if not self._cooldown_ok():
            return

        # watchdog: reset SOLO se non c'è progresso per troppo tempo
        STALL_TIMEOUT_SEC = 20
        if self.state != DonationState.IDLE and (time.time() - self.last_progress_ts) > STALL_TIMEOUT_SEC:
            self.log("[DONATION-FLOW] STALL → reset + release")
            self.next_allowed = time.time() + DONATION_RETRY_SECONDS
            self.state = DonationState.IDLE
            WORKFLOW_MANAGER.release(Workflow.DONATION)
            self._mark_action()
            return

        # ----------------------------------------------------
        # 1) Alliance icon
        # ----------------------------------------------------
        if self.state == DonationState.FIND_ALLIANCE_ICON:
            name, score, loc, hw = match_any(img, self.templates["alliance_icon"])

            if not name or score < THR:
                if time.time() - self.started_ts >= DONATION_ICON_TIMEOUT_SEC:
                    self.log(
                        "[DONATION-FLOW] alliance icon not found "
                        "-> release, retry in 10 min"
                    )
                    self.next_allowed = time.time() + DONATION_RETRY_SECONDS
                    self.state = DonationState.IDLE
                    WORKFLOW_MANAGER.release(Workflow.DONATION)
                    self._mark_action()
                return

            if name and score >= THR:
                cx = loc[0] + hw[1] // 2
                cy = loc[1] + hw[0] // 2
                adb_tap(cx, cy)
                self.log(f"[DONATION-FLOW] alliance icon tap score={score:.3f}")
                self.state = DonationState.WAIT_ALLIANCE_MENU
                self.last_progress_ts = time.time()
                self._mark_action()
            return

        # ----------------------------------------------------
        # 2) Alliance menu ready
        # ----------------------------------------------------
        if self.state == DonationState.WAIT_ALLIANCE_MENU:
            name, score, _, _ = match_any(img, self.templates["alliance_button"])
            if name and score >= 0.2:
                self.state = DonationState.FIND_TECH_BUTTON
                self.last_progress_ts = time.time()
                self._mark_action()
            return

        # ----------------------------------------------------
        # 3) Alliance tech button
        # ----------------------------------------------------
        if self.state == DonationState.FIND_TECH_BUTTON:
            roi, (ox, oy) = crop_roi(img, ROI_ALLIANCE_TECH)
            name, score, loc, hw = match_any(roi, self.templates["alliance_button"])
            if name and score >= THR:
                # ---- badge attempts (pallino rosso) ----
                # area relativa alla tile trovata: in alto a destra
                roi_badge, _ = crop_roi(img, ROI_TECH_BADGE)
                badge = roi_badge.copy()
        
                if DEBUG_DONATION:
                    cv2.imwrite(f"{DEBUG_DIR}/badge.png", badge)
        
                attempts = _ocr_badge_number(badge)
        
                if DEBUG_DONATION:
                    self.log(f"[DONATION-DEBUG] badge attempts OCR={attempts}")

                # -------------------------------------------------
                # badge NON presente (<10 tentativi)
                # -------------------------------------------------
                if attempts is None:
                    wait_seconds = 17 * 60 * 10
                    self.next_allowed = time.time() + wait_seconds
                
                    self.log("[DONATION-FLOW] no badge detected (<10 attempts) → next check in 170 min")
                
                    cleanup_coords = [(100, 2400)]
                    for (x, y) in cleanup_coords:
                        time.sleep(0.4)
                        adb_tap(x, y)
                
                    self.state = DonationState.IDLE
                    WORKFLOW_MANAGER.release(Workflow.DONATION)
                    self._mark_action()
                    return
        
                # se non legge nulla, NON rompere tutto: fallback "entra comunque"
                # (poi eventualmente stringiamo il crop)
                if attempts is not None and attempts < 20:
                    missing = 20 - attempts
                    if attempts == 19:
                        wait_seconds = 60 * 5 
                    else:
                        wait_seconds = missing * 17 * 60
                    self.next_allowed = time.time() + wait_seconds
                    self.log(f"[DONATION-FLOW] badge attempts={attempts}/20 → next check in {wait_seconds//60} min")
        
                    self.state = DonationState.IDLE
                    WORKFLOW_MANAGER.release(Workflow.DONATION)
                    self._mark_action()
                    return
        
                # se attempts==20 (o attempts None) allora prosegui col tap come prima
                adb_tap(
                    ox + loc[0] + hw[1] // 2,
                    oy + loc[1] + hw[0] // 2
                )
                self.log(f"[DONATION-FLOW] alliance tech tap score={score:.3f}")
                self.state = DonationState.FIND_RECOMMENDED
                self.last_progress_ts = time.time()
                self._mark_action()
            return

        # ----------------------------------------------------
        # 4) Recommended (👍 esagono, NON MAX)
        # ----------------------------------------------------
        if self.state == DonationState.FIND_RECOMMENDED:
            roi, (ox, oy) = crop_roi(img, ROI_RECOMMENDED)
            name, score, loc, hw = match_any(roi, self.templates["recommended"])
            if name and score >= THR_RECOMMENDED:
                # 👍 è a sinistra → spostiamo il click a destra
                tap_offset_x = int(hw[1] * 0.75)
                cx = ox + loc[0] + tap_offset_x
                cy = oy + loc[1] + hw[0] // 2
                adb_tap(cx, cy)
                self.last_progress_ts = time.time()
                time.sleep(0.5)
                self.log(f"[DONATION-FLOW] recommended tap score={score:.3f}")
                self.state = DonationState.READ_ATTEMPTS
                self.last_progress_ts = time.time()
                self._mark_action()
            return

        # ----------------------------------------------------
        # 5) OCR attempts
        # ----------------------------------------------------
        if self.state == DonationState.READ_ATTEMPTS:
            roi, _ = crop_roi(img, ROI_ATTEMPTS)
            txt = _ocr_text(roi)
        
            attempts, max_attempts = _parse_attempts(txt)
        
            if attempts is None:
                self.log(f"[DONATION-FLOW] OCR attempts FAILED '{txt.strip()}', retry")
                self._mark_action()
                return
        
            if attempts == 0:
                self.log("[DONATION-FLOW] no attempts left → read cooldown")
                self.state = DonationState.READ_COOLDOWN
                self._mark_action()
                return
        
            RECHARGE_MINUTES = 17
        
            if attempts < max_attempts:
                missing = max_attempts - attempts
                wait_seconds = missing * RECHARGE_MINUTES * 60
        
                self.next_allowed = time.time() + wait_seconds
        
                self.log(
                    f"[DONATION-FLOW] attempts={attempts}/{max_attempts} "
                    f"→ next check in {wait_seconds//60} min"
                )
        
                cleanup_coords = [(100, 2400), (100, 2400), (100, 2400)]
                for i, (x, y) in enumerate(cleanup_coords):
                    time.sleep(0.4)
                    adb_tap(x, y)
        
                self.state = DonationState.IDLE
                WORKFLOW_MANAGER.release(Workflow.DONATION)
                self._mark_action()
                return
        
            self.attempts_left = attempts
            self.initial_attempts = attempts
            self.last_progress_ts = time.time()
        
            self.state = DonationState.DONATE_LOOP
            self._mark_action()
            return

        # ----------------------------------------------------
        # 6) Donate loop
        # ----------------------------------------------------
        if self.state == DonationState.DONATE_LOOP:
        
            name, score, loc, hw = match_any(img, self.templates["donate_button"])
        
            if name and score >= THR:
                cx = loc[0] + hw[1] // 2
                cy = loc[1] + hw[0] // 2
        
                self.log(f"[DONATION-FLOW] HOLD donate for {DONATION_HOLD_MS} ms")
        
                settings = read_donation_settings()

                taps = settings["yellow_taps"]
                interval = settings["yellow_interval"]
                handled = False

                if taps > 0 and self.templates["donate_yellow"]:
                    yn, ys, yl, yh = match_any(
                        img, self.templates["donate_yellow"]
                    )

                    if yn and ys >= THR:
                        yx = yl[0] + yh[1] // 2
                        yy = yl[1] + yh[0] // 2

                        # Reject overlapping blue/yellow matches.
                        separate = (
                            loc[0] + hw[1] <= yl[0]
                            or yl[0] + yh[1] <= loc[0]
                            or loc[1] + hw[0] <= yl[1]
                            or yl[1] + yh[0] <= loc[1]
                        )

                        stream = (
                            self.get_video_stream()
                            if self.get_video_stream is not None
                            else None
                        )

                        if separate and stream is not None:
                            self.log(
                                f"[DONATION-FLOW] yellow matched "
                                f"score={ys:.3f} @ {yx},{yy} "
                                f"taps={taps} interval={interval}s"
                            )

                            try:
                                handled = stream.hold_with_taps(
                                    (cx, cy),
                                    (yx, yy),
                                    taps,
                                    interval,
                                    img.shape[1],
                                    img.shape[0]
                                )
                            except Exception as exc:
                                # Do not repeat a possibly partial gesture.
                                handled = True
                                self.log(
                                    f"[DONATION-FLOW] multitouch error: "
                                    f"{exc}; no automatic retry"
                                )

                if not handled:
                    if taps:
                        self.log(
                            "[DONATION-FLOW] multitouch unavailable "
                            "or yellow not recognized -> BLUE only"
                        )

                    adb_long_press(cx, cy, DONATION_HOLD_MS)
        
                self.attempts_left = 0
                time.sleep(0.5)
        
                self.last_progress_ts = time.time()
        
                self.state = DonationState.READ_COOLDOWN
        
                self._mark_action()
        
            return

        # ----------------------------------------------------
        # 7) OCR cooldown + END
        # ----------------------------------------------------
        if self.state == DonationState.READ_COOLDOWN:
            roi, _ = crop_roi(img, ROI_COOLDOWN)
            txt = _ocr_text(roi)
            sec = _parse_cooldown_seconds(txt)
            self.next_allowed = time.time() + sec
            self.donation_done_ts = time.time()
            self.log(f"[DONATION-FLOW] cooldown OCR='{txt.strip()}' -> {sec}s")

            # Cleanup UI: 3 tap in basso a sinistra (x=100, y varia)
            cleanup_coords = [(100, 2400), (100, 2400), (100, 2400)]
            for i, (x, y) in enumerate(cleanup_coords):
                time.sleep(0.5)
                adb_tap(x, y)
                self.log(f"[DONATION-FLOW] cleanup tap {i+1} @ ({x},{y})")

            self.state = DonationState.IDLE
            WORKFLOW_MANAGER.release(Workflow.DONATION)
            self.log("[DONATION-FLOW] completed -> IDLE")
            self._mark_action()
            return
    
