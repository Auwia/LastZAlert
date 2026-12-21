#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from project_paths import TEMPLATES_DIR
from core.game_calendar import game_weekday
import time
import re
import os
import cv2
import pytesseract
import subprocess

from enum import Enum
from typing import Optional

from core.workflow_manager import Workflow, WORKFLOW_MANAGER
from core.bot_utils import adb_tap, crop_roi, match_any, load_templates, load_image, adb_swipe
from core.flow_control import get_all_ministry_states

# ============================================================
# DEBUG
# ============================================================

DEBUG = False
DEBUG_DIR = "debug/ministry"
os.makedirs(DEBUG_DIR, exist_ok=True)

ADB_CMD = "adb"

def dbg_log(log_fn, msg):
    if DEBUG:
        log_fn(msg)

# ============================================================
# CONFIG
# ============================================================

THR = 0.85
ACTION_COOLDOWN_SEC = 1.0
OFFICER_TOTAL_SEC = 10 * 60  # 10 minuti

ROI_APPOINTMENT_LIST = (0.10, 0.90, 0.52, 0.62)
ROI_APPLICATION_NOTE = (0.18, 0.82, 0.74, 0.86)
ROI_OFFICER_NICKNAME = (0.0, 1.0, 0.0, 1.0)
ROI_OFFICER_DURATION = (0.18, 0.78, 0.34, 0.46)

ROI_OFFICER_NICKNAME = (0.20, 0.95, 0.30, 0.46)
NICKNAME_OFFICER_THRESHOLD = 0.70
NICKNAME_SCALES = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05)

CENTER_SCREEN = (540, 900)
BOTTOM_LEFT = (100, 2400)
BOTTOM_LEFT_PIXEL = (80, 2200)
BOTTOM_RIGHT = (1000, 2400)

USE_FIXED_MINISTRY_TAPS = False
TAP_CONSTRUCTION_FRAC = (0.50, 0.72)
TAP_SCIENCE_FRAC      = (0.17, 0.84)

FLOW_WATCHDOG_SEC = 360

USE_FIXED_NAV_TAPS = False
USE_FIXED_APPLY_TAPS = False

USE_FIXED_SEARCH_TAP = False
TAP_SEARCH_TIMEOUT_SEC = 20

# schermata mappa / ricerca capitale
TAP_SEARCH_FRAC      = (0.86, 0.17)   # lente blu a destra
TAP_SPECIAL_FRAC     = (0.26, 0.095)  # tab Special
TAP_GO_CAPITAL_FRAC  = (0.835, 0.20)  # primo GO della Capital

# popup capitale
TAP_PRES_PALACE_FRAC = (0.615, 0.695) # Presidential Palace

# schermata President
TAP_POSITION_FRAC    = (0.18, 0.80)   # Position Appointment

# popup officer
TAP_APPLY_FRAC       = (0.50, 0.81)   # bottone Apply

CAPITAL_LOAD_SLEEP_SEC = 4.0
PALACE_POPUP_SLEEP_SEC = 2.0
NOTE_READ_MAX_SEC = 12.0

# ============================================================
# OCR
# ============================================================
def _match_any_multiscale_local(roi_img, templates, scales=NICKNAME_SCALES):
    best_name = None
    best_score = 0.0
    best_loc = (0, 0)
    best_hw = (0, 0)
    best_scale = 1.0

    if roi_img is None or roi_img.size == 0:
        return best_name, best_score, best_loc, best_hw, best_scale

    rh, rw = roi_img.shape[:2]

    for name, tmpl in templates:
        th0, tw0 = tmpl.shape[:2]

        for scale in scales:
            tw = int(tw0 * scale)
            th = int(th0 * scale)

            if tw < 8 or th < 8:
                continue
            if rh < th or rw < tw:
                continue

            tmpl_s = cv2.resize(
                tmpl,
                (tw, th),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            )

            res = cv2.matchTemplate(roi_img, tmpl_s, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)

            if score > best_score:
                best_name = name
                best_score = float(score)
                best_loc = loc
                best_hw = (th, tw)
                best_scale = scale

    return best_name, best_score, best_loc, best_hw, best_scale

def _normalize_time_text(txt: str) -> str:
    if not txt:
        return ""

    txt = txt.strip()

    # rimuove spazi attorno ai due punti
    txt = re.sub(r"\s*:\s*", ":", txt)

    # rimuove spazi tra numeri (es: "4 8" → "48")
    txt = re.sub(r"(?<=\d)\s+(?=\d)", "", txt)

    # rimuove caratteri strani tipo newline
    txt = txt.replace("\n", "").replace("\r", "")

    return txt

def _parse_hhmmss(txt: str) -> Optional[int]:
    txt = _normalize_time_text(txt)

    m = re.search(r"(\d{1,2}:\d{2}:\d{2})", txt)
    if not m:
        return None

    h, m_, s = map(int, m.group(1).split(":"))
    return h*3600 + m_*60 + s

def _ocr_duration(roi):
    if roi is None or roi.size == 0:
        return ""

    h, w = roi.shape[:2]

    # ROI non valida: non chiamare Tesseract
    if w < 10 or h < 10:
        return ""

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    _, gray = cv2.threshold(
        gray,
        150,
        255,
        cv2.THRESH_BINARY
    )

    config = "--psm 7"

    try:
        return pytesseract.image_to_string(
            gray,
            config=config
        ).strip()
    except pytesseract.TesseractError as exc:
        print(f"[MINISTRY][OCR-DURATION] Tesseract error: {exc}")
        return ""

def _parse_application_note(txt: str) -> Optional[int]:
    txt = txt.strip()

    txt = _normalize_time_text(txt)

    # cerca QUALSIASI hh:mm:ss nel testo
    m = re.search(r"(\d{1,2}:\d{2}:\d{2})", txt)
    if not m:
        return None

    h, m_, s = map(int, m.group(1).split(":"))

    if h > 23 or m_ > 59 or s > 59:
        return None

    return int(time.time() + h * 3600 + m_ * 60 + s)

def _parse_application_note_bkp(txt: str) -> Optional[int]:
    """
    Ritorna timestamp UNIX del momento in cui l'incarico parte
    """
    txt = txt.strip()

    # Caso A: "will take office in 01:23:24"
    m = re.search(r"in\s+(\d+):(\d+):(\d+)", txt)
    if m:
        h, m_, s = map(int, m.groups())
        return int(time.time() + h*3600 + m_*60 + s)

    # Caso B: "will take office at 2026-01-29 19:23:40"
    m = re.search(r"at\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", txt)
    if m:
        dt = time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        return int(time.mktime(dt))

    return None

def _ocr_application_note_yellow(img):
    """
    OCR of the countdown in the yellow application note.
    """
    if img is None or img.size == 0:
        return ""

    try:
        h, w = img.shape[:2]

        # Isolate the countdown from the surrounding text.
        timer = img[
            int(h * 0.59):int(h * 0.75),
            int(w * 0.60):int(w * 0.86)
        ]

        if timer.size == 0:
            return ""

        hsv = cv2.cvtColor(timer, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(
            hsv,
            (15, 80, 120),
            (40, 255, 255)
        )

        mask = cv2.bitwise_not(mask)

        mask = cv2.resize(
            mask,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        mask = cv2.copyMakeBorder(
            mask,
            15, 15, 15, 15,
            cv2.BORDER_CONSTANT,
            value=255
        )

        config = "--psm 7 -c tessedit_char_whitelist=0123456789:"

        return pytesseract.image_to_string(
            mask,
            config=config,
            timeout=2
        )

    except Exception:
        return ""


def _ocr_application_note(img):
    if img is None or img.size == 0:
        return ""

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # range giallo (testato su UI simili)
    lower_yellow = (15, 80, 120)
    upper_yellow = (40, 255, 255)

    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # testo bianco su nero
    mask = cv2.bitwise_not(mask)

    # ingrandisci per OCR
    mask = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    config = "--psm 6 -c tessedit_char_whitelist=0123456789:"
    return pytesseract.image_to_string(mask, config=config)

def _ocr_time_only_bkp(img):
    if img is None or img.size == 0:
        return ""

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # leggero blur per togliere glow
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # adaptive threshold (molto meglio qui)
    gray = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        31, 5
    )

    config = "--psm 7 -c tessedit_char_whitelist=0123456789:"
    return pytesseract.image_to_string(gray, config=config)

def _ocr_text(img):
    if img is None or img.size == 0:
        return ""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)[1]
    return pytesseract.image_to_string(gray, config="--psm 6")

def _parse_scheduled(txt: str) -> int:
    m = re.search(r"\((\d+)\s*/\s*50\)", txt)
    return int(m.group(1)) if m else 0

def adb_keyevent(code: int):
    subprocess.run(
        [ADB_CMD, "shell", "input", "keyevent", str(code)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

# ============================================================
# TEMPLATES
# ============================================================

def _load_ministry_templates():
    return {
        "map":                 load_templates(str(TEMPLATES_DIR / "ministry/map.png")),
        "search":              load_templates(str(TEMPLATES_DIR / "ministry/search.png")),
        "special":             load_templates(str(TEMPLATES_DIR / "ministry/special.png")),
        "go_capital":          load_templates(str(TEMPLATES_DIR / "ministry/go_capital.png")),
        "pres_palace":         load_templates(str(TEMPLATES_DIR / "ministry/pres_palace.png")),
        "position":            load_templates(str(TEMPLATES_DIR / "ministry/position.png")),
        "sec_constr":          load_templates(str(TEMPLATES_DIR / "ministry/sec_construction.png")),
        "sec_agriculture":     load_templates(str(TEMPLATES_DIR / "ministry/sec_agriculture.png")),
        "sec_science":         load_templates(str(TEMPLATES_DIR / "ministry/sec_science.png")),
        "apply":               load_templates(str(TEMPLATES_DIR / "ministry/apply.png")),
        "confirm":             load_templates(str(TEMPLATES_DIR / "ministry/confirm.png")),
        "confirm_empty":       load_templates(str(TEMPLATES_DIR / "ministry/confirm_empty.png")),
        "sec_constr_title":    load_templates(str(TEMPLATES_DIR / "ministry/sec_constr_title.png")),
        "sec_science_title":   load_templates(str(TEMPLATES_DIR / "ministry/sec_science_title.png")),
        "go_hq":               load_templates(str(TEMPLATES_DIR / "ministry/go_hq.png")),
        "nickname":            load_templates(str(TEMPLATES_DIR / "ministry/nickname_auwia81.png")),
        "science_icon":        load_templates(str(TEMPLATES_DIR / "ministry/science_icon/science_icon.png")),
        "construction_icon":   load_templates(str(TEMPLATES_DIR / "ministry/construction_icon/construction_icon.png")),
    }

# ============================================================
# STATE MACHINE
# ============================================================

class MinistryState(Enum):
    IDLE = 0
    START = 1
    TAP_MAP = 2
    TAP_SEARCH = 3
    TAP_SPECIAL = 4
    TAP_GO = 5
    TAP_CENTER = 6
    TAP_PALACE = 7
    TAP_POSITION = 8
    TAP_CONSTRUCTION = 9
    READ_X = 10
    BACK_FROM_X = 11
    SCROLL_UP = 12
    TAP_SCIENCE = 13
    READ_Y = 14
    APPLY_SCIENCE = 15
    APPLY_CONSTRUCTION = 16
    APPLY_CONSTRUCTION_DONE = 17
    APPLY_SCIENCE_DONE = 18
    BACK_TO_HQ = 19
    DONE = 20
    CONFIRM = 21
    TAP_GO_HQ = 22
    READ_APPLICATION_NOTE = 23
    EXIT_MINISTRY = 24
    SELECT_MINISTRY = 25
    TAP_AGRICULTURE = 26
    READ_AGRICULTURE = 27
    NAVIGATE_WINNER = 28
    APPLY_WINNER = 29

STATE_TIMEOUTS = {
    MinistryState.TAP_MAP: 10,
    MinistryState.TAP_SPECIAL: 15,
    MinistryState.TAP_GO: 15,
    MinistryState.TAP_PALACE: 45,
    MinistryState.TAP_POSITION: 45,
    MinistryState.READ_X: 100,
    MinistryState.TAP_SCIENCE: 30,
    MinistryState.READ_Y: 100,
    MinistryState.TAP_AGRICULTURE: 30,
    MinistryState.READ_AGRICULTURE: 100,
    MinistryState.NAVIGATE_WINNER: 45,
    MinistryState.APPLY_WINNER: 50,
    MinistryState.APPLY_SCIENCE: 50,
    MinistryState.APPLY_CONSTRUCTION_DONE: 50,
    MinistryState.CONFIRM: 100,
    MinistryState.BACK_TO_HQ: 45,
}

# ============================================================
# MINISTRY FLOW
# ============================================================

def _daily_ministry_mode():
    """
    Select the ministry application strategy for the current day.

    Tuesday   -> Construction only
    Wednesday -> Science only
    Other days -> automatic queue comparison
    """
    weekday = game_weekday()

    if weekday == 1:  # Tuesday
        return "construction"

    if weekday == 2:  # Wednesday
        return "science"

    return "auto"


class MinistryFlow:
    def _tap_fixed_frac(self, img, frac, label, next_state=None, sleep_sec=0.4):
        """
        Tap fisso ma scalato sulla risoluzione dello screenshot corrente.
        Così non dipende da 918x2048 / 1080x2408 ecc.
        """
        if img is None or img.size == 0:
            return False

        h, w = img.shape[:2]
        x = int(w * frac[0])
        y = int(h * frac[1])

        adb_tap(x, y)
        time.sleep(sleep_sec)

        self.log(f"[MINISTRY] tap fixed {label} @ {x},{y}")

        if next_state:
            self.state = next_state

        self._mark_action()
        return True

    def _match_immediate_appointment_popup(self, img):
        from core.simple_events import SIMPLE_EVENTS

        cfg = SIMPLE_EVENTS["confirm_popup"]

        if not hasattr(self, "_appointment_popup_templates"):
            self._appointment_popup_templates = load_templates(
                cfg["templates"]
            )

        if not self._appointment_popup_templates:
            return None, 0.0

        roi, _ = crop_roi(img, cfg["roi"])

        if roi is None or roi.size == 0:
            return None, 0.0

        name, score, _, _ = match_any(
            roi,
            self._appointment_popup_templates
        )

        if name and score >= cfg["threshold"]:
            return name, score

        return None, score

    def _schedule_confirm_popup_cleanup(self, delay_sec: int):
        import threading
    
        # anticipo + ritardo (tolleranza)
        early = max(0, delay_sec - 10)
        late  = delay_sec + 20
    
        def worker():
            self.log(f"[MINISTRY] popup cleanup scheduled in {early}s")
    
            time.sleep(early)
    
            start = time.time()
            timeout = late - early
    
            while time.time() - start < timeout:
                try:
                    ctx = self.screenshot_ctx
                    SCREENSHOT_PATH = ctx["path"]
                    SCREENSHOT_LOCK = ctx["lock"]
                    load_image = ctx["load_image"]

                    from core.simple_events import SIMPLE_EVENTS
                    from core.bot_utils import match_any
    
                    with SCREENSHOT_LOCK:
                        img = load_image(SCREENSHOT_PATH)
    
                    if img is None:
                        time.sleep(0.5)
                        continue
    
                    cfg = SIMPLE_EVENTS["confirm_popup"]
                    roi, coords = crop_roi(img, cfg["roi"])
                    templates = load_templates(cfg["templates"])
    
                    name, score, loc, hw = match_any(roi, templates)
    
                    if score >= cfg["threshold"]:
                        self.log("[MINISTRY] confirm popup detected → closing")
                        adb_tap(50, 50)  # OUTSIDE
                        return
    
                except Exception as e:
                    self.log(f"[MINISTRY] popup watcher error: {e}")
    
                time.sleep(0.5)
    
            self.log("[MINISTRY] popup cleanup timeout")
    
        threading.Thread(target=worker, daemon=True).start()

    def _tap_template(self, img, key, next_state=None, offset=(0,0), score_thr=THR):
        name, score, loc, hw = match_any(img, self.templates[key])
        if name and score >= score_thr:
            cx = loc[0] + hw[1] // 2 + offset[0]
            cy = loc[1] + hw[0] // 2 + offset[1]
            adb_tap(cx, cy)
            time.sleep(0.4)
            self.log(f"[MINISTRY] tap {key} score={score:.3f} @ {cx},{cy}")
            if next_state:
                self.state = next_state
            self._mark_action()
            return True
        return False

    def _precheck_exit(self, img) -> bool:
        c_name, c_score, _, _ = match_any(img, self.templates["construction_icon"])
        s_name, s_score, _, _ = match_any(img, self.templates["science_icon"])
        n_name, n_score, _, _ = match_any(img, self.templates["nickname"])

        self.log(
            f"[MINISTRY][OFFICER-CHECK] "
            f"construction={c_name}:{c_score:.3f} "
            f"science={s_name}:{s_score:.3f} "
            f"nickname={n_name}:{n_score:.3f}"
        )

        if self._construction_icon_present(img): 
            self.log("[MINISTRY] precheck: already construction officer")
            return True
            
        if self._science_icon_present(img): 
            self.log("[MINISTRY] precheck: already science officer")
            return True
            
        if self._handle_current_officer(img):
            self.log("[MINISTRY] precheck: already officer")
            return True
    
        #if self._application_note_visible(img):
        #    self.log("[MINISTRY] precheck: application note visible")
        #    return True
    
        if self._already_applied(img):
            self.log("[MINISTRY] precheck: already applied (green row)")
            return True
    
        return False

    def _construction_icon_present(self, img) -> bool:
        name, score, _, _ = match_any(img, self.templates["construction_icon"])
        return name is not None and score >= 0.85
        
    def _science_icon_present(self, img) -> bool:
        name, score, _, _ = match_any(img, self.templates["science_icon"])
        return name is not None and score >= 0.85

    def _handle_current_officer(self, img) -> bool:
        if not self._is_current_officer(img):
            return False
    
        roi, _ = crop_roi(img, ROI_OFFICER_DURATION)
        txt = _ocr_duration(roi)
        elapsed = _parse_hhmmss(txt)
    
        if elapsed is None:
            # fallback: se non leggo, metto comunque un cooldown "breve"
            self.log("[MINISTRY] officer duration OCR failed → cooldown 10 min")
            self.cooldown_until = int(time.time()) + OFFICER_TOTAL_SEC
            return True
    
        remaining = max(0, OFFICER_TOTAL_SEC - elapsed)
        # buffer piccolo per sicurezza
        self.cooldown_until = int(time.time()) + remaining + 10
        self.log(f"[MINISTRY] already officer → remaining {remaining}s, cooldown set")
    
        return True

    def _is_current_officer(self, img) -> bool:
        roi, coords = crop_roi(img, ROI_OFFICER_NICKNAME)
    
        if roi is None or roi.size == 0:
            return False
    
        name, score, loc, hw, scale = _match_any_multiscale_local(
            roi,
            self.templates["nickname"]
        )
    
        self.log(
            f"[MINISTRY][NICKNAME-CHECK] "
            f"name={name} score={score:.3f} "
            f"scale={scale:.2f} "
            f"thr={NICKNAME_OFFICER_THRESHOLD:.2f} "
            f"roi={coords}"
        )
    
        if DEBUG:
            cv2.imwrite("debug/ministry/nickname_roi.png", roi)
    
        return name is not None and score >= NICKNAME_OFFICER_THRESHOLD

    def _application_note_visible(self, img) -> bool:
        roi, _ = crop_roi(img, ROI_APPLICATION_NOTE)
        if roi is None or roi.size == 0:
            return False
        
        cv2.imwrite(f"debug/ministry/application_note_visibile.png", roi)
        
        txt = _ocr_application_note_yellow(roi)
        self.log(f"[MINISTRY] NOTE raw OCR: {repr(txt)}")

        start_ts = _parse_application_note(txt)
    
        if start_ts is None:
            return False
    
        delay = start_ts - int(time.time())
        cooldown = start_ts + 600
        self.cooldown_until = cooldown
    
        self.log(
            f"[MINISTRY] application note visible → "
            f"delay={delay}s cooldown until {time.ctime(cooldown)}"
        )
    
        if delay > 0:
            self._schedule_confirm_popup_cleanup(delay)

        return _parse_hhmmss(txt) is not None

    def _already_applied(self, img) -> bool:
        """
        Rileva se l'utente è già nella lista (riga verde con cestino).
        NO OCR. Basato su colore.
        """
        roi, _ = crop_roi(img, (0.10, 0.90, 0.62, 0.82))  # zona lista
        if roi is None or roi.size == 0:
            return False
    
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
        # verde selezione riga
        lower = (35, 40, 40)
        upper = (85, 255, 255)
    
        mask = cv2.inRange(hsv, lower, upper)
        ratio = cv2.countNonZero(mask) / mask.size
    
        if DEBUG:
            self.log(f"[MINISTRY][ALREADY-APPLIED] green_ratio={ratio:.4f}")
        return ratio > 0.10

    def __init__(self, log_fn=print, screenshot_ctx=None):
        self.log = log_fn
        self.screenshot_ctx = screenshot_ctx
        self.state = MinistryState.IDLE
        self.last_action_ts = 0.0
        self.templates = _load_ministry_templates()
        # Legacy X/Y fields.
        # Kept temporarily while the Ministry selector is migrated.
        self.x = None
        self.y = None
        self.xy_read = False

        # Independent Ministry selector.
        self.ministry_candidates = []
        self.ministry_queues = {}
        self.ministry_winner = None
        self.current_ministry = None
        self.ministry_candidate_index = 0

        self.cooldown_until = 0
        self.state_started_ts = time.time()
        self.returning_to_construction = False
        self.note_read_started_ts = None
        self.daily_mode = "auto"
        self.enabled_ministries = {
            "construction": True,
            "science": True,
            "agriculture": True,
        }
        self.log("[MINISTRY-FLOW] inizializzato")

    def _build_ministry_candidates(self):
        """
        Build the list of ministries that are allowed to participate
        in this workflow run.

        Tuesday:
            Construction only, if enabled.

        Wednesday:
            Science only, if enabled.

        Other days:
            Every enabled ministry participates.

        Disabled ministries are never opened or inspected.
        """
        enabled = self.enabled_ministries

        if self.daily_mode == "construction":
            candidates = (
                ["construction"]
                if enabled.get("construction", True)
                else []
            )

        elif self.daily_mode == "science":
            candidates = (
                ["science"]
                if enabled.get("science", True)
                else []
            )

        else:
            # Order reflects the screen layout:
            # Construction and Agriculture are in the upper area.
            # Science requires scrolling down.
            candidates = [
                name
                for name in (
                    "construction",
                    "agriculture",
                    "science",
                )
                if enabled.get(name, True)
            ]

        self.ministry_candidates = candidates
        self.ministry_queues = {}
        self.ministry_winner = None
        self.current_ministry = None
        self.ministry_candidate_index = 0

        self.log(
            "[MINISTRY] candidates frozen = "
            + (
                ", ".join(
                    name.upper()
                    for name in candidates
                )
                if candidates
                else "NONE"
            )
        )

        return candidates

    def _candidate_queue_done(self, ministry, queue):
        """
        Store the queue for the ministry just inspected and advance
        to the next enabled candidate.
        """
        self.ministry_queues[ministry] = queue

        self.log(
            f"[MINISTRY] queue stored: "
            f"{ministry.upper()}={queue}"
        )

        self.ministry_candidate_index += 1
        self.current_ministry = None

        self.log(
            f"[MINISTRY] candidate completed → "
            f"{self.ministry_candidate_index}/"
            f"{len(self.ministry_candidates)} inspected"
        )

        return (
            self.ministry_candidate_index
            >= len(self.ministry_candidates)
        )

    def _finish_candidate_in_open_popup(self, ministry):
        """
        If the just-read ministry was the last candidate, select the
        smallest queue immediately.

        Return True when the current open popup is already the winner,
        so it can go directly to APPLY_WINNER without close/reopen.
        """
        if self.ministry_candidate_index < len(self.ministry_candidates):
            return False

        if not self.ministry_queues:
            return False

        self.ministry_winner = min(
            self.ministry_queues,
            key=self.ministry_queues.get
        )

        self.log(
            f"[MINISTRY] collected queues = {self.ministry_queues}"
        )
        self.log(
            f"[MINISTRY] WINNER = "
            f"{self.ministry_winner.upper()} "
            f"queue={self.ministry_queues[self.ministry_winner]}"
        )

        if self.ministry_winner == ministry:
            self.current_ministry = ministry
            self.log(
                f"[MINISTRY] winner already open = "
                f"{ministry.upper()} → APPLY directly"
            )
            self.state = MinistryState.APPLY_WINNER
            self._mark_action()
            return True

        return False

    def _cooldown_ok(self) -> bool:
        return (time.time() - self.last_action_ts) >= ACTION_COOLDOWN_SEC

    def _mark_action(self):
        self.last_action_ts = time.time()
        self.state_started_ts = time.time()

    def _abort_ministry_flow(self, img=None, reason="unknown"):
        self.log(f"[MINISTRY][ABORT] reason={reason} state={self.state.name}")

        self.xy_read = False
        self.returning_to_construction = False
        self.x = 0
        self.y = 0

        self.state = MinistryState.IDLE
        WORKFLOW_MANAGER.release(Workflow.MINISTRY)

        if hasattr(self, "started_ts"):
            del self.started_ts

        # prova a uscire da schermate/eventi/popup
        adb_keyevent(4)
        time.sleep(0.3)
        adb_keyevent(4)
        time.sleep(0.3)

        # se per caso siamo in world map e c'è HQ, prova a tornare HQ
        if img is not None:
            self._tap_template(img, "go_hq")

    def _state_timeout_reached(self) -> bool:
        timeout = STATE_TIMEOUTS.get(self.state)
        if timeout is None:
            return False

        elapsed = time.time() - self.last_action_ts
        return elapsed > timeout

    def _abort_flow_timeout(self, img=None):
        elapsed = time.time() - self.last_action_ts

        self.log(
            f"[MINISTRY][STATE-TIMEOUT] state={self.state.name} "
            f"elapsed={elapsed:.1f}s → abort flow"
        )

        self.xy_read = False
        self.returning_to_construction = False
        self.x = 0
        self.y = 0

        self.state = MinistryState.IDLE
        WORKFLOW_MANAGER.release(Workflow.MINISTRY)

        if hasattr(self, "started_ts"):
            del self.started_ts

        # pulizia schermata
        adb_keyevent(4)
        time.sleep(0.3)
        adb_keyevent(4)
        time.sleep(0.3)
        adb_keyevent(4)
        time.sleep(0.3)

        # se per caso vede il bottone HQ, lo tappa
        if img is not None:
            self._tap_template(img, "go_hq")

    def trigger(self):
        if self.state != MinistryState.IDLE:
            return
    
        now = time.time()
        if now < self.cooldown_until:
            return
    
        if not WORKFLOW_MANAGER.acquire(Workflow.MINISTRY):
            return

        # Freeze the daily ministry strategy for this workflow run.
        # It must not change while the workflow is already running.
        self.daily_mode = _daily_ministry_mode()
        self.enabled_ministries = get_all_ministry_states()

        self.log(
            f"[MINISTRY] daily mode frozen = {self.daily_mode.upper()}"
        )
        self.log(
            "[MINISTRY] enabled ministries frozen: "
            f"construction={'ON' if self.enabled_ministries.get('construction', True) else 'OFF'} "
            f"science={'ON' if self.enabled_ministries.get('science', True) else 'OFF'} "
            f"agriculture={'ON' if self.enabled_ministries.get('agriculture', True) else 'OFF'}"
        )
    
        self._build_ministry_candidates()

        # Nothing is allowed today: release the workflow immediately.
        if not self.ministry_candidates:
            self.log("[MINISTRY] no enabled candidates → release")
            self.state = MinistryState.IDLE
            WORKFLOW_MANAGER.release(Workflow.MINISTRY)
            return

        time.sleep(0.3)
        self.state = MinistryState.TAP_MAP
        self.started_ts = time.time()
        self._mark_action()
        self.log("[MINISTRY-FLOW] trigger -> TAP_MAP")

    def step(self, img):
        if (
            self.state not in (MinistryState.IDLE, MinistryState.DONE)
            and hasattr(self, "started_ts")
            and time.time() - self.started_ts > FLOW_WATCHDOG_SEC
        ):
            self.log(f"[MINISTRY][WATCHDOG] timeout in state={self.state.name}")
            self.xy_read = False
            self.state = MinistryState.IDLE
            WORKFLOW_MANAGER.release(Workflow.MINISTRY)
            if hasattr(self, "started_ts"):
                del self.started_ts
            adb_keyevent(4)
            time.sleep(0.3)
            adb_keyevent(4)
            time.sleep(0.3)
            adb_keyevent(4)
            time.sleep(0.3)
            self._tap_template(img, "go_hq")
            return

        if self.state == MinistryState.DONE:
            return

        if self.state == MinistryState.IDLE or not self._cooldown_ok():
            return

        if self.state != MinistryState.TAP_SEARCH and self._state_timeout_reached():
            self._abort_flow_timeout(img)
            return

        def tap_and_next(x, y, next_state):
            adb_tap(x, y)
            time.sleep(0.1)
            self.state = next_state
            self._mark_action()

        # --- Step machine below ---
        if self.state == MinistryState.TAP_MAP:
            name, score, loc, hw = match_any(img, self.templates["map"])
            elapsed = time.time() - self.last_action_ts
            self.log(f"[MINISTRY] TAP_MAP match={name} score={score:.3f} elapsed={elapsed:.1f}s")
        
            if name and score >= THR:
                adb_tap(loc[0] + hw[1] // 2, loc[1] + hw[0] // 2)
                time.sleep(0.4)
                self.log(f"[MINISTRY] tap map score={score:.3f}")
                self.state = MinistryState.TAP_SEARCH
                self._mark_action()
            return

        if self.state == MinistryState.TAP_SEARCH:
            elapsed = time.time() - self.last_action_ts

            # La lente NON deve essere fixed: serve anche come verifica schermata.
            name, score, loc, hw = match_any(img, self.templates["search"])
            self.log(
                f"[MINISTRY] TAP_SEARCH match={name} "
                f"score={score:.3f} elapsed={elapsed:.1f}s"
            )

            if name and score >= 0.80:
                cx = loc[0] + hw[1] // 2
                cy = loc[1] + hw[0] // 2
                adb_tap(cx, cy)
                time.sleep(0.8)
                self.log(f"[MINISTRY] tap search score={score:.3f} @ {cx},{cy}")
                self.state = MinistryState.TAP_SPECIAL
                self._mark_action()
                return

            if elapsed > TAP_SEARCH_TIMEOUT_SEC:
                self._abort_ministry_flow(img, reason="search_icon_not_found")
                return

            return

        if self.state == MinistryState.TAP_SPECIAL:
            if USE_FIXED_NAV_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_SPECIAL_FRAC,
                    "special",
                    MinistryState.TAP_GO,
                    sleep_sec=0.8
                )
                return

            if self._tap_template(img, "special", MinistryState.TAP_GO):
                return

        if self.state == MinistryState.TAP_GO:
            if USE_FIXED_NAV_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_GO_CAPITAL_FRAC,
                    "go_capital",
                    MinistryState.TAP_CENTER,
                    sleep_sec=CAPITAL_LOAD_SLEEP_SEC
                )
                return

            if self._tap_template(img, "go_capital", MinistryState.TAP_CENTER):
                time.sleep(CAPITAL_LOAD_SLEEP_SEC)
                return

        if self.state == MinistryState.TAP_CENTER:
            self.log(f"[MINISTRY][TAP_CENTER] enter center={CENTER_SCREEN}  screen={img.shape[1]}x{img.shape[0]}" )

            time.sleep(3.0)
            
            self.log(
                f"[MINISTRY][TAP_CENTER] CLICK @ "
                f"{CENTER_SCREEN[0]},{CENTER_SCREEN[1]}"
            )
            adb_tap(*CENTER_SCREEN)
            time.sleep(PALACE_POPUP_SLEEP_SEC)
            self.state = MinistryState.TAP_PALACE
            self._mark_action()
            self.log("[MINISTRY][TAP_CENTER] done → TAP_PALACE")
            return

        if self.state == MinistryState.TAP_PALACE:
            if USE_FIXED_NAV_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_PRES_PALACE_FRAC,
                    "pres_palace",
                    MinistryState.TAP_POSITION,
                    sleep_sec=2.0
                )
                return

            name, score, loc, hw = match_any(
                img,
                self.templates["pres_palace"]
            )

            self.log(
                f"[MINISTRY][TAP_PALACE] "
                f"match={name} score={score:.3f} "
                f"loc={loc} size={hw} thr={THR:.2f}"
            )

            if name and score >= THR:
                cx = loc[0] + hw[1] // 2
                cy = loc[1] + hw[0] // 2

                self.log(
                    f"[MINISTRY][TAP_PALACE] CLICK @ "
                    f"{cx},{cy} score={score:.3f}"
                )

                adb_tap(cx, cy)
                time.sleep(0.4)

                self.state = MinistryState.TAP_POSITION
                self._mark_action()

            return

        if self.state == MinistryState.TAP_POSITION:
            if USE_FIXED_NAV_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_POSITION_FRAC,
                    "position",
                    MinistryState.SELECT_MINISTRY,
                    sleep_sec=1.0
                )
                return

            if self._tap_template(img, "position", MinistryState.SELECT_MINISTRY):
                return

        if self.state == MinistryState.SELECT_MINISTRY:
            if not self.ministry_candidates:
                self.log("[MINISTRY] no candidates after Position → EXIT")
                self.state = MinistryState.EXIT_MINISTRY
                self._mark_action()
                return

            if self.ministry_candidate_index >= len(self.ministry_candidates):
                self.log(
                    f"[MINISTRY] collected queues = {self.ministry_queues}"
                )

                if not self.ministry_queues:
                    self.log("[MINISTRY] no queues collected → EXIT")
                    self.state = MinistryState.EXIT_MINISTRY
                    self._mark_action()
                    return

                self.ministry_winner = min(
                    self.ministry_queues,
                    key=self.ministry_queues.get
                )

                self.log(
                    f"[MINISTRY] WINNER = "
                    f"{self.ministry_winner.upper()} "
                    f"queue={self.ministry_queues[self.ministry_winner]}"
                )

                self.log(
                    f"[MINISTRY] navigating to winner "
                    f"{self.ministry_winner.upper()}"
                )

                # After inspecting Science the list is scrolled down.
                # Construction and Agriculture are in the upper section,
                # so restore the upper part before searching for them.
                if (
                    self.ministry_candidates
                    and self.ministry_candidates[-1] == "science"
                    and self.ministry_winner in (
                        "construction",
                        "agriculture",
                    )
                ):
                    self.log(
                        "[MINISTRY] winner is in upper section "
                        "→ scroll back up"
                    )
                    adb_swipe(
                        1000, 1000,
                        1000, 2000,
                        300
                    )
                    time.sleep(0.6)

                self.state = MinistryState.NAVIGATE_WINNER
                self._mark_action()
                return

            ministry = self.ministry_candidates[
                self.ministry_candidate_index
            ]
            self.current_ministry = ministry

            self.log(
                f"[MINISTRY] candidate "
                f"{self.ministry_candidate_index + 1}/"
                f"{len(self.ministry_candidates)} "
                f"= {ministry.upper()}"
            )

            if ministry == "construction":
                self.state = MinistryState.TAP_CONSTRUCTION
                self._mark_action()
                return

            if ministry == "science":
                # Science is below the currently visible section.
                self.log(
                    "[MINISTRY] Construction not selected "
                    "→ skip it → scroll to Science"
                )
                self.state = MinistryState.SCROLL_UP
                self._mark_action()
                return

            if ministry == "agriculture":
                self.log(
                    "[MINISTRY] Agriculture selected "
                    "→ TAP_AGRICULTURE"
                )
                self.state = MinistryState.TAP_AGRICULTURE
                self._mark_action()
                return

            self.log(
                f"[MINISTRY] unknown candidate={ministry!r} → EXIT"
            )
            self.state = MinistryState.EXIT_MINISTRY
            self._mark_action()
            return

        if self.state == MinistryState.TAP_AGRICULTURE:
            self.log("[MINISTRY][TAP_AGRICULTURE] enter")

            name, score, loc, hw = match_any(
                img,
                self.templates["sec_agriculture"]
            )

            self.log(
                f"[MINISTRY][TAP_AGRICULTURE] "
                f"match={name} score={score:.3f} "
                f"loc={loc} size={hw} thr={THR:.2f}"
            )

            if name and score >= THR:
                if self._tap_template(
                    img,
                    "sec_agriculture",
                    MinistryState.READ_AGRICULTURE
                ):
                    self.current_ministry = "agriculture"
                    self.log(
                        "[MINISTRY] tap sec_agriculture "
                        "→ READ_AGRICULTURE"
                    )
                    return

            return

        if self.state == MinistryState.READ_AGRICULTURE:
            time.sleep(0.3)

            roi, _ = crop_roi(
                img,
                ROI_APPOINTMENT_LIST
            )

            if roi is None or roi.size == 0:
                self.log(
                    "[MINISTRY] Agriculture ROI empty "
                    "→ waiting for next frame"
                )
                return

            if DEBUG:
                cv2.imwrite(
                    "debug/ministry/roi_ministry_agriculture_timer.png",
                    roi
                )
                cv2.imwrite(
                    "debug/ministry/ministry_agriculture_full.png",
                    img
                )

            # Same common checks used by the other ministries.
            if (
                self._handle_current_officer(img)
                or self._application_note_visible(img)
                or self._already_applied(img)
            ):
                self.log(
                    "[MINISTRY] agriculture: already officer / "
                    "application present → EXIT"
                )
                self.state = MinistryState.EXIT_MINISTRY
                self._mark_action()
                return

            txt = _ocr_text(roi)
            queue = _parse_scheduled(txt)

            self.log(
                f"[MINISTRY] READ_AGRICULTURE = {queue}"
            )

            self._candidate_queue_done(
                "agriculture",
                queue
            )

            if self._finish_candidate_in_open_popup("agriculture"):
                return

            # Close Agriculture popup and return to the appointment list.
            adb_tap(*BOTTOM_LEFT_PIXEL)
            time.sleep(0.4)

            self.log(
                "[MINISTRY] Agriculture inspected "
                "→ close popup → SELECT_MINISTRY"
            )

            self.state = MinistryState.SELECT_MINISTRY
            self._mark_action()
            return

        if self.state == MinistryState.TAP_CONSTRUCTION:
            next_state = (
                MinistryState.APPLY_CONSTRUCTION_DONE
                if self.returning_to_construction
                else MinistryState.READ_X
            )
        
            # Quando torniamo da Science la lista è scrollata:
            # NON usare il tap fisso, ma il riconoscimento del template.
            if self.returning_to_construction:
                if self._tap_template(img, "sec_constr", next_state):
                    self.log("[MINISTRY] construction re-detected after scroll")
                return
        
            # Caso normale: usa i tap fissi
            if USE_FIXED_MINISTRY_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_CONSTRUCTION_FRAC,
                    "secretary_construction",
                    next_state
                )
                return
        
            # Fallback senza tap fissi
            if self._tap_template(img, "sec_constr", next_state):
                return

        if self.state == MinistryState.READ_X:
            time.sleep(0.3)

            if self.xy_read:
                return

            name, score, _, _ = match_any(img, self.templates["sec_constr_title"])
            if not name or score < 0.8:
                return  # popup non pronto, aspetta frame successivo
        
            roi, _ = crop_roi(img, ROI_APPOINTMENT_LIST)
            if roi is None or roi.size == 0:
                self.log("[MINISTRY] ROI vuota, attendo frame successivo")
                return

            if DEBUG:
                cv2.imwrite("debug/ministry/roi_ministry_timer.png", roi)
                cv2.imwrite("debug/ministry/ministry_full.png", img)

            if (
                self._handle_current_officer(img)
                or self._application_note_visible(img)
                or self._already_applied(img)
            ):
                self.log("[MINISTRY] già ufficiale / application presente → EXIT")
                self.state = MinistryState.EXIT_MINISTRY
                self._mark_action()
                return

            txt = _ocr_text(roi)
            queue = _parse_scheduled(txt)

            self.x = queue

            self.log(
                f"[MINISTRY] READ_CONSTRUCTION = {queue}"
            )

            self._candidate_queue_done(
                "construction",
                queue
            )

            # Zero is the minimum possible queue.
            # Apply immediately without inspecting other ministries.
            if queue == 0 and self.ministry_candidate_index < len(self.ministry_candidates):
                self.ministry_winner = "construction"
                self.current_ministry = "construction"

                self.log(
                    "[MINISTRY] CONSTRUCTION queue=0 "
                    "-> skip remaining candidates -> APPLY directly"
                )

                self.state = MinistryState.APPLY_WINNER
                self._mark_action()
                return

            if self._finish_candidate_in_open_popup("construction"):
                return

            adb_tap(*BOTTOM_LEFT_PIXEL)
            time.sleep(0.4)

            self.log(
                "[MINISTRY] Construction inspected "
                "→ close popup → SELECT_MINISTRY"
            )

            self.state = MinistryState.SELECT_MINISTRY
            self._mark_action()
            return

        if self.state == MinistryState.BACK_FROM_X:
            self.log(
                f"[MINISTRY] BACK_FROM_X → tap close @ "
                f"{BOTTOM_LEFT[0]},{BOTTOM_LEFT[1]}"
            )
            adb_tap(*BOTTOM_LEFT_PIXEL)
            time.sleep(0.4)

            self.log("[MINISTRY][BACK_FROM_X] done → SCROLL_UP")
            self.state = MinistryState.SCROLL_UP
            self._mark_action()
            return

        if self.state == MinistryState.SCROLL_UP:
            self.log("[MINISTRY][SCROLL_UP] enter")
            adb_swipe(1000, 2000, 1000, 1000, 300)
            self.log("[MINISTRY][SCROLL_UP] swipe done → TAP_SCIENCE")
            self.state = MinistryState.TAP_SCIENCE
            self._mark_action()
            return

        if self.state == MinistryState.TAP_SCIENCE:
            self.log("[MINISTRY][TAP_SCIENCE] enter")

            if USE_FIXED_MINISTRY_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_SCIENCE_FRAC,
                    "secretary_science",
                    MinistryState.READ_Y
                )
                return

            name, score, loc, hw = match_any(
                img,
                self.templates["sec_science"]
            )

            self.log(
                f"[MINISTRY][TAP_SCIENCE] "
                f"match={name} score={score:.3f} "
                f"loc={loc} size={hw} thr={THR:.2f}"
            )

            if name and score >= THR:
                if self._tap_template(
                    img,
                    "sec_science",
                    MinistryState.READ_Y
                ):
                    return

            return

        if self.state == MinistryState.READ_Y:
            time.sleep(0.3)

            name, score, _, _ = match_any(
                img,
                self.templates["sec_science_title"]
            )

            if not name or score < 0.8:
                return

            roi, _ = crop_roi(
                img,
                ROI_APPOINTMENT_LIST
            )

            if roi is None or roi.size == 0:
                self.log(
                    "[MINISTRY] ROI vuota, attendo frame successivo"
                )
                return

            if DEBUG:
                cv2.imwrite(
                    "debug/ministry/roi_ministry_science_timer.png",
                    roi
                )
                cv2.imwrite(
                    "debug/ministry/ministry_science_full.png",
                    img
                )

            if (
                self._handle_current_officer(img)
                or self._application_note_visible(img)
                or self._already_applied(img)
            ):
                self.log(
                    "[MINISTRY] science: già ministro/application presente → EXIT"
                )
                self.state = MinistryState.EXIT_MINISTRY
                self._mark_action()
                return

            txt = _ocr_text(roi)
            queue = _parse_scheduled(txt)

            self.y = queue

            self.log(
                f"[MINISTRY] READ_SCIENCE = {queue}"
            )

            self._candidate_queue_done(
                "science",
                queue
            )

            if self._finish_candidate_in_open_popup("science"):
                return

            adb_tap(*BOTTOM_LEFT_PIXEL)
            time.sleep(0.4)

            self.log(
                "[MINISTRY] Science inspected "
                "→ close popup → SELECT_MINISTRY"
            )

            self.state = MinistryState.SELECT_MINISTRY
            self._mark_action()
            return

        # -------------------------
        # NAVIGATE TO SELECTED WINNER
        # -------------------------
        if self.state == MinistryState.NAVIGATE_WINNER:
            winner = self.ministry_winner

            if winner == "construction":
                template_key = "sec_constr"
            elif winner == "agriculture":
                template_key = "sec_agriculture"
            elif winner == "science":
                template_key = "sec_science"
            else:
                self.log(
                    f"[MINISTRY] invalid winner={winner} → EXIT"
                )
                self.state = MinistryState.EXIT_MINISTRY
                self._mark_action()
                return

            name, score, loc, hw = match_any(
                img,
                self.templates[template_key]
            )

            self.log(
                f"[MINISTRY][WINNER] "
                f"{winner.upper()} "
                f"match={name} score={score:.3f}"
            )

            if name and score >= THR:
                if self._tap_template(
                    img,
                    template_key,
                    MinistryState.APPLY_WINNER
                ):
                    self.current_ministry = winner
                    self.log(
                        f"[MINISTRY] winner opened = "
                        f"{winner.upper()}"
                    )
                    return

            return

        # -------------------------
        # APPLY SELECTED WINNER
        # -------------------------
        if self.state == MinistryState.APPLY_WINNER:
            winner = self.ministry_winner

            # Safety checks again after reopening the winner.
            if self._is_current_officer(img):
                self.log(
                    f"[MINISTRY] already officer "
                    f"({winner}) → application note"
                )
                self.state = MinistryState.READ_APPLICATION_NOTE
                self._mark_action()
                return

            if self._application_note_visible(img):
                self.log(
                    f"[MINISTRY] application already active "
                    f"({winner}) → application note"
                )
                self.state = MinistryState.READ_APPLICATION_NOTE
                self._mark_action()
                return

            if self._already_applied(img):
                self.log(
                    f"[MINISTRY] already applied "
                    f"({winner}) → application note"
                )
                self.state = MinistryState.READ_APPLICATION_NOTE
                self._mark_action()
                return

            if USE_FIXED_APPLY_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_APPLY_FRAC,
                    f"apply_{winner}",
                    MinistryState.CONFIRM,
                    sleep_sec=0.8
                )
                return

            if self._tap_template(
                img,
                "apply",
                score_thr=0.6
            ):
                self.log(
                    f"[MINISTRY] APPLY tapped "
                    f"for {winner.upper()}"
                )
                self.state = MinistryState.CONFIRM
                self._mark_action()

            return

        # -------------------------
        # APPLY SCIENCE
        # -------------------------
        if self.state == MinistryState.APPLY_SCIENCE:
            if USE_FIXED_APPLY_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_APPLY_FRAC,
                    "apply_science",
                    MinistryState.CONFIRM,
                    sleep_sec=0.8
                )
                return

            if self._tap_template(img, "apply", score_thr=0.6):
                self.state = MinistryState.CONFIRM
                self._mark_action()
            return
        
        # -------------------------
        # APPLY CONSTRUCTION
        # -------------------------
        if self.state == MinistryState.APPLY_CONSTRUCTION:
            self.log("[MINISTRY] construction chosen → switching back to construction")
            self.returning_to_construction = True
            adb_tap(*BOTTOM_LEFT)  # chiude popup science
            time.sleep(0.3)
            self.state = MinistryState.TAP_CONSTRUCTION
            self._mark_action()
            return

        if self.state == MinistryState.APPLY_CONSTRUCTION_DONE:
            self.returning_to_construction = False
            time.sleep(0.3)
        
            # 1. già ufficiale
            if self._is_current_officer(img):
                self.log("[MINISTRY] già ufficiale (construction) → note")
                self.state = MinistryState.READ_APPLICATION_NOTE
                self._mark_action()
                return
        
            # 2. application già approvata / in corso
            if self._application_note_visible(img):
                self.log("[MINISTRY] application già in corso → note")
                self.state = MinistryState.READ_APPLICATION_NOTE
                self._mark_action()
                return
        
            # 3. già applicato (riga verde)
            if self._already_applied(img):
                self.log("[MINISTRY] già applicato (construction) → note")
                self.state = MinistryState.READ_APPLICATION_NOTE
                self._mark_action()
                return
        
            # 4. solo ora cerco Apply
            if USE_FIXED_APPLY_TAPS:
                self._tap_fixed_frac(
                    img,
                    TAP_APPLY_FRAC,
                    "apply_construction",
                    MinistryState.CONFIRM,
                    sleep_sec=0.8
                )
                return

            if self._tap_template(img, "apply", score_thr=0.6):
                self.state = MinistryState.CONFIRM
                self._mark_action()
            return

        if self.state == MinistryState.CONFIRM:
        
            # caso 1: application note già visibile
            if self._application_note_visible(img):
                self.log("[MINISTRY] confirm skipped → application note visible")
                self.state = MinistryState.READ_APPLICATION_NOTE
                self._mark_action()
                return
        
            # caso 2: già ufficiale (edge case raro ma reale)
            if self._handle_current_officer(img):
                self.log("[MINISTRY] confirm skipped → already officer")
                self.state = MinistryState.EXIT_MINISTRY
                self._mark_action()
                return
        
            # caso 3: compare davvero il bottone Confirm
            confirmed = self._tap_template(
                img, "confirm", MinistryState.READ_APPLICATION_NOTE
            )

            if not confirmed:
                roi, coords = crop_roi(img, (0.04, 0.53, 0.51, 0.65))
                confirmed = self._tap_template(
                    roi,
                    "confirm_empty",
                    MinistryState.READ_APPLICATION_NOTE,
                    offset=coords[:2],
                    score_thr=0.90
                )

            if confirmed:
                # siamo arrivati alla fase finale: non voglio che il watchdog globale
                # scatti prima dell'OCR della application note
                self.started_ts = time.time()
                time.sleep(2.2)
                return
        
            # altrimenti: aspetta frame successivo (NO timeout qui)
            return

        if self.state == MinistryState.READ_APPLICATION_NOTE:

                first_check = self.note_read_started_ts is None

                if first_check:
                    self.note_read_started_ts = time.time()
                    self._immediate_popup_seen = False
                    self._immediate_popup_attempts = 0
                    self._immediate_popup_misses = 0

                popup_name, popup_score = (
                    self._match_immediate_appointment_popup(img)
                )

                if popup_name:

                    if not self._immediate_popup_seen:
                        self._immediate_popup_seen = True

                        self.cooldown_until = (
                            int(time.time()) + OFFICER_TOTAL_SEC
                        )

                        self.log(
                            f"[MINISTRY] IMMEDIATE APPOINTMENT "
                            f"template={popup_name} "
                            f"score={popup_score:.3f}"
                        )

                        self.log(
                            "[MINISTRY] appointment already active "
                            "-> skip countdown OCR; cooldown 10 min"
                        )

                        cv2.imwrite(
                            f"debug/ministry/immediate_appointment_"
                            f"{time.strftime('%Y%m%d_%H%M%S')}.png",
                            img
                        )

                    self._immediate_popup_misses = 0

                    if self._immediate_popup_attempts >= 3:
                        self.log(
                            "[MINISTRY] appointment popup still visible "
                            "-> release for simple events cleanup"
                        )

                        self.cooldown_until = (
                            int(time.time()) + OFFICER_TOTAL_SEC
                        )

                        self.note_read_started_ts = None
                        self._immediate_popup_seen = False

                        self.xy_read = False
                        self.x = 0
                        self.y = 0

                        self.state = MinistryState.IDLE
                        WORKFLOW_MANAGER.release(Workflow.MINISTRY)

                        if hasattr(self, "started_ts"):
                            del self.started_ts

                        self._mark_action()
                        return

                    adb_tap(50, 50)

                    self._immediate_popup_attempts += 1

                    self.log(
                        f"[MINISTRY] closing appointment popup "
                        f"attempt={self._immediate_popup_attempts}/3"
                    )

                    self._mark_action()
                    return

                if self._immediate_popup_seen:

                    self._immediate_popup_misses += 1

                    # Verify absence on two consecutive frames.
                    if self._immediate_popup_misses < 2:
                        self._mark_action()
                        return

                    self.log(
                        "[MINISTRY] appointment popup closed "
                        "-> EXIT_MINISTRY"
                    )

                    self.note_read_started_ts = None
                    self._immediate_popup_seen = False
                    self.state = MinistryState.EXIT_MINISTRY
                    self._mark_action()
                    return

                # The appointment popup may already have disappeared.
                # Check whether our nickname is the current officer.
                if first_check and self._handle_current_officer(img):

                    self.log(
                        "[MINISTRY] already appointed "
                        "-> skip countdown OCR"
                    )

                    self.note_read_started_ts = None
                    self.state = MinistryState.EXIT_MINISTRY

                    self._mark_action()
                    return
    
                roi, _ = crop_roi(img, ROI_APPLICATION_NOTE)
                if roi is None or roi.size == 0:
                    return
    
                cv2.imwrite(
                    f"debug/ministry/roi_application_note_{time.strftime('%Y%m%d_%H%M%S')}.png",
                    roi
                )
    
                txt = _ocr_application_note_yellow(roi)
                self.log(f"[MINISTRY][OCR NOTE] {repr(txt)}")
    
                start_ts = _parse_application_note(txt)
    
                delay = 0
    
                if start_ts is None:
                    elapsed_note = time.time() - self.note_read_started_ts
    
                    self.log(
                        f"[MINISTRY] application note OCR vuoto, retry "
                        f"{elapsed_note:.1f}/{NOTE_READ_MAX_SEC:.1f}s"
                    )
    
                    if elapsed_note < NOTE_READ_MAX_SEC:
                        self._mark_action()
                        time.sleep(1.0)
                        return
    
                    self.log(
                        "[MINISTRY] application note non leggibile dopo retry "
                        "→ fallback cooldown 10 min"
                    )
    
                    self.cooldown_until = int(time.time()) + 600
                    self.note_read_started_ts = None
    
                    self.state = MinistryState.EXIT_MINISTRY
                    self._mark_action()
                    return
    
                self.note_read_started_ts = None
    
                delay = start_ts - int(time.time())
                cooldown = start_ts + 600
                self.cooldown_until = cooldown
    
                self.log(f"[MINISTRY] cooldown until {time.ctime(cooldown)}")
    
                if delay > 0:
                    self._schedule_confirm_popup_cleanup(delay)
    
                self.log("[MINISTRY] ministry finished → exiting")
                self.state = MinistryState.EXIT_MINISTRY
                return

        if self.state == MinistryState.EXIT_MINISTRY:
            adb_tap(*BOTTOM_LEFT)
            time.sleep(0.4)
            adb_tap(*BOTTOM_LEFT)
            time.sleep(0.4)
            adb_tap(*BOTTOM_LEFT)
            self._mark_action()
            self.state = MinistryState.BACK_TO_HQ
            return

        if self.state == MinistryState.BACK_TO_HQ:
            if self._tap_template(img, "go_hq"):
                self.xy_read = False
                self.x = 0
                self.y = 0
                self.state = MinistryState.IDLE
                WORKFLOW_MANAGER.release(Workflow.MINISTRY)
                if hasattr(self, "started_ts"):
                    del self.started_ts
                self.log("[MINISTRY-FLOW] completed -> IDLE")
            return

