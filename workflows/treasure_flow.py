# treasure_flow.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from project_paths import TEMPLATES_DIR, template_path
from project_paths import PROJECT_ROOT
import os
import re
import time
import random
import threading
import subprocess
from enum import Enum
from typing import Optional, Tuple, List
from core.workflow_manager import WORKFLOW_MANAGER, Workflow
from datetime import datetime

import cv2
import numpy as np

# ============================================================
# CONFIG (puoi modificarle da fuori se vuoi)
# ============================================================
DEBUG = True
DEBUG_MISS_SNAPSHOT_SEC = 10.0

from core.treasure_recorder import TreasureRecorder, RECORD_START_SECONDS
from core.flow_control import is_treasure_record_enabled

ADB_CMD = "adb"

# Templates folder (creala nel progetto)
# Suggerito:
# treasure_flow/
#   chat_link/         (template della scritta/link "Explore Treasure" nella chat)
#   helicopter/        (template elicottero in fiamme / elicottero)
#   magnifier/         (template lente)
#   march/             (template bottone March)
TEMPL_DIR = str(TEMPLATES_DIR / "treasure_flow")
CHAT_LINK_DIR   = os.path.join(TEMPL_DIR, "chat_link")
HELI_DIR        = os.path.join(TEMPL_DIR, "helicopter")
MAGNIFIER_DIR   = os.path.join(TEMPL_DIR, "magnifier")
MARCH_DIR       = os.path.join(TEMPL_DIR, "march")

# Match thresholds (tarali)
THR_CHAT_LINK   = 0.67
THR_HELI = 0.65
THR_MAGNIFIER   = 0.80
THR_MARCH       = 0.85

TOKEN_DIR = os.path.join(TEMPL_DIR, "gold_token")
CONGR_DIR = os.path.join(TEMPL_DIR, "congratulations")

THR_TOKEN = 0.81
THR_CONGR = 0.73

ROI_TOKEN_AREA = (0.28, 0.72, 0.36, 0.68)

TIMEOUT_TOKEN_SEC = 15.0
TIMEOUT_CONGR_SEC = 55.0

# Loop / timings
FLOW_TICK_SEC = 0.25
ACTION_COOLDOWN_SEC = 1.2

# Quando timer <= 15 sec, spam tap
SPAM_WHEN_REMAINING_SEC = 15
SPAM_TAPS_PER_SECOND = 75       # frequenza desiderata in tap/s
SPAM_TAP_RADIUS_PX = 0          # 0 = centro esatto dell'elicottero
SPAM_EXTRA_SECONDS = 1.0        # secondi extra dopo il countdown

# Se non leggiamo più il timer per N tick, consideriamo "finito"
# Per-state timeouts (seconds).
TIMEOUT_CHAT_LINK_SEC = 80.0
TIMEOUT_MAP_ICONS_SEC = 580.0
TIMEOUT_MAGNIFIER_SEC = 80.0
TIMEOUT_MARCH_SEC = 80.0
TIMEOUT_AFTER_MARCH_SEC = 80.0

STATE_TIMEOUTS = {
    "IN_CHAT_FIND_LINK": TIMEOUT_CHAT_LINK_SEC,
    "IN_MAP_FIND_HELI": TIMEOUT_MAP_ICONS_SEC,
    "IN_HELI_FIND_MAGNIFIER": TIMEOUT_MAGNIFIER_SEC,
    "IN_TEAM_FIND_MARCH": TIMEOUT_MARCH_SEC,
    "AFTER_MARCH_TAP_HELI": TIMEOUT_AFTER_MARCH_SEC,
}


# ============================================================
# ROI (fractions x1,x2,y1,y2) - tarale con i tuoi screenshot
# ============================================================

# Link "Explore Treasure" nella chat: zona chat centrale
#ROI_CHAT_LINK = (0.0, 1.0, 0.0, 1.0)
ROI_CHAT_LINK = (0.02, 0.98, 0.18, 0.92)

# Elicottero sulla mappa: spesso centro/basso
ROI_HELI = (0.0, 1.0, 0.0, 1.0) #backup: (0.15, 0.85, 0.25, 0.80)

# Lente "Explore" sotto elicottero: zona sotto elicottero
ROI_MAGNIFIER = (0.15, 0.85, 0.15, 0.80) #backup: (0.35, 0.65, 0.55, 0.85)

# Bottone March: pop-up centrale/basso
ROI_MARCH = (0.0, 1.0, 0.0, 1.0)

# Timer sopra (come nel tuo screenshot con lente e timer vicino/ sopra)
# Metti qui la fascia dove compare tipo "01:59:54" ecc
ROI_TIMER_TEXT = (0.42, 0.59, 0.33, 0.37)


# Icona "Headquarters" in basso a destra nella mappa
# (zona fissa, tappo al centro)
ROI_HEADQUARTERS_BTN = (0.78, 0.98, 0.78, 0.98)

# ============================================================
# OCR (opzionale)
# ============================================================

_HAS_TESSERACT = False
try:
    import pytesseract  # type: ignore
    _HAS_TESSERACT = True
except Exception:
    _HAS_TESSERACT = False


# ============================================================
# UTIL BASE
# ============================================================

def adb_tap(x: int, y: int):
    subprocess.run([ADB_CMD, "shell", "input", "tap", str(x), str(y)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def load_image(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img

def crop_roi(img, roi_frac: Tuple[float, float, float, float]):
    h, w = img.shape[:2]
    x1, x2, y1, y2 = roi_frac
    xs = int(w * x1); xe = int(w * x2)
    ys = int(h * y1); ye = int(h * y2)
    xs = max(0, min(xs, w - 1))
    xe = max(xs + 1, min(xe, w))
    ys = max(0, min(ys, h - 1))
    ye = max(ys + 1, min(ye, h))
    return img[ys:ye, xs:xe], (xs, ys, xe, ye)

def load_templates_from_dir(directory: str) -> List[Tuple[str, np.ndarray]]:
    directory = template_path(directory)
    templates = []
    if not os.path.isdir(directory):
        return templates
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            continue
        full = os.path.join(directory, name)
        im = cv2.imread(full, cv2.IMREAD_COLOR)
        if im is None:
            continue
        templates.append((name, im))
    return templates

def match_any_exact_sqdiff(
    roi_img: np.ndarray,
    templates: List[Tuple[str, np.ndarray]]
):
    """
    Matching 1:1 pixel-exact usando TM_SQDIFF_NORMED.
    Ritorna il template più simile (diff più basso).
    """
    roi_g = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)

    best_name = None
    best_diff = 1.0
    best_loc = (0, 0)
    best_hw = (0, 0)

    for name, tmpl in templates:
        tmpl_g = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
        th, tw = tmpl_g.shape[:2]
        rh, rw = roi_g.shape[:2]

        if rh < th or rw < tw:
            continue

        res = cv2.matchTemplate(
            roi_g, tmpl_g, cv2.TM_SQDIFF_NORMED
        )
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)

        if min_val < best_diff:
            best_diff = float(min_val)
            best_name = name
            best_loc = min_loc
            best_hw = (th, tw)

    return best_name, best_diff, best_loc, best_hw

def match_any(roi_img: np.ndarray, templates: List[Tuple[str, np.ndarray]]):
    best_name = None
    best_score = 0.0
    best_loc = (0, 0)
    best_hw = (0, 0)

    for name, tmpl in templates:
        th, tw = tmpl.shape[:2]
        rh, rw = roi_img.shape[:2]
        if rh < th or rw < tw:
            continue
        res = cv2.matchTemplate(roi_img, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score > best_score:
            best_score = float(score)
            best_name = name
            best_loc = loc
            best_hw = (th, tw)
    return best_name, best_score, best_loc, best_hw

def tap_match_in_fullscreen(roi_coords, match_loc, tmpl_hw):
    xs, ys, xe, ye = roi_coords
    mx, my = match_loc
    th, tw = tmpl_hw
    cx = xs + mx + tw // 2
    cy = ys + my + th // 2
    adb_tap(cx, cy)
    time.sleep(0.8)
    return cx, cy

def tap_center_of_roi(img, roi_frac):
    _, (xs, ys, xe, ye) = crop_roi(img, roi_frac)
    cx = (xs + xe) // 2
    cy = (ys + ye) // 2
    adb_tap(cx, cy)
    time.sleep(0.8)
    return cx, cy

def parse_timer_text_to_seconds(text: str) -> Optional[int]:
    """Interpreta MM:SS e HH:MM:SS correggendo gli spazi OCR."""
    text = text.strip()

    # Spazio che sostituisce i due punti.
    text = re.sub(r"(?<=\d)\s+(?=\d{2}(?:\s|$))", ":", text)

    # Elimina gli altri spazi.
    text = re.sub(r"\s+", "", text)

    # Non accettare corrispondenze parziali.
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", text)
    if not m:
        return None

    a, b, c = m.groups()
    a, b = int(a), int(b)

    if c is None:
        return a * 60 + b if b < 60 else None

    c = int(c)
    return a * 3600 + b * 60 + c if a < 24 and b < 60 and c < 60 else None

def log_event(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def spam_tap_target(img, cx, cy, duration,
                    target_fn=None, stop_event=None):
    h, w = img.shape[:2]
    rate = max(1.0, float(SPAM_TAPS_PER_SECOND))
    interval = 1.0 / rate
    radius = max(0, int(SPAM_TAP_RADIUS_PX))
    taps = 0

    proc = subprocess.Popen(
        [ADB_CMD, "shell", "-T"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )

    started = time.monotonic()
    deadline = started + duration

    try:
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                break

            tick_start = time.monotonic()

            if target_fn is not None:
                cx, cy = target_fn()

            dx = dy = 0

            if radius > 0:
                while True:
                    dx = random.randint(-radius, radius)
                    dy = random.randint(-radius, radius)
                    if dx * dx + dy * dy <= radius * radius:
                        break

            x = max(0, min(w - 1, cx + dx))
            y = max(0, min(h - 1, cy + dy))

            proc.stdin.write(
                f"input tap {x} {y} && echo TAP_OK || echo TAP_ERROR\n"
            )
            proc.stdin.flush()

            import select
            remaining = deadline - time.monotonic()

            if remaining <= 0:
                break

            ready, _, _ = select.select(
                [proc.stdout], [], [], min(2.0, remaining)
            )

            if not ready:
                break

            if proc.stdout.readline().strip() != "TAP_OK":
                break

            taps += 1

            delay = interval - (time.monotonic() - tick_start)
            if delay > 0:
                time.sleep(min(delay, max(0, deadline - time.monotonic())))

    except (BrokenPipeError, OSError):
        pass

    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()

    return taps


# ============================================================
# FLOW STATE MACHINE
# ============================================================

class FlowState(Enum):
    IDLE = 0
    GO_CHAT = 1
    IN_CHAT_FIND_LINK = 2
    IN_MAP_FIND_HELI = 3
    IN_HELI_FIND_MAGNIFIER = 4
    IN_TEAM_FIND_MARCH = 5
    AFTER_MARCH_TAP_HELI = 6
    DIGGING_WAIT_TIMER = 7
    DIGGING_SPAM = 8
    RETURN_HQ = 9
    WAIT_TOKEN = 10
    WAIT_CONGR = 11

class TreasureFlow:
    """
    Uso:
      flow = TreasureFlow(log_fn=...)
      flow.trigger()  # quando il treasure è stato rilevato
      flow.step(img)  # chiamata ad ogni tick con lo screenshot corrente
    """
    def __init__(self, log_fn=print, stop_record_fn=None):
        os.makedirs("debug/treasure", exist_ok=True)
        self.log = log_fn
        self.stop_record_fn = stop_record_fn
        self.recorder = TreasureRecorder(log_fn)

        self.spam_thread = None
        self.spam_stop_event = threading.Event()
        self.spam_target = None
        self.spam_target_lock = threading.Lock()
        self.spam_result = 0
        self.record_requested = False
        self.state = FlowState.IDLE
        self.last_action_ts = 0.0
        self.timer_missing_ticks = 0
        self.heli_missing_ticks = 0
        self.timer_disappeared_ts = None
        self.last_timer_ocr_ts = 0.0
        self.last_timer_seconds = None
        self.state_enter_ts = time.time()
        self.flow_start_ts = None
        self.debug_dir = None
        self.debug_counter = 0
        self.debug_last_state = None
        self.debug_last_miss_ts = 0.0

        self.t_chat = load_templates_from_dir(CHAT_LINK_DIR)
        self.t_heli = load_templates_from_dir(HELI_DIR)
        self.t_mag  = load_templates_from_dir(MAGNIFIER_DIR)
        self.t_march= load_templates_from_dir(MARCH_DIR)
        self.t_token = load_templates_from_dir(TOKEN_DIR)
        self.t_congr = load_templates_from_dir(CONGR_DIR)
        self.t_chat_ui = load_templates_from_dir(os.path.join(TEMPL_DIR, "chat_ui"))

        if not _HAS_TESSERACT:
            self.log("[TREASURE-FLOW] OCR timer: pytesseract NON disponibile (spam <=5s disabilitato)")

    def debug_snapshot(self, img, label):
        if not DEBUG or img is None or not self.debug_dir:
            return

        self.debug_counter += 1
        filename = (
            f"{self.debug_counter:04d}_"
            f"{self.state.name}_{label}.png"
        )
        path = os.path.join(self.debug_dir, filename)

        if cv2.imwrite(path, img):
            self.log(f"[TREASURE-DEBUG][SCREENSHOT] {path}")
        else:
            self.log(f"[TREASURE-DEBUG][ERROR] cannot save {path}")

    def debug_match_miss(self, img, label, name, score, threshold):
        if not DEBUG or (name and score >= threshold):
            return

        now = time.monotonic()

        if now - self.debug_last_miss_ts < DEBUG_MISS_SNAPSHOT_SEC:
            return

        self.debug_last_miss_ts = now

        self.log(
            f"[TREASURE-DEBUG][MISS] "
            f"state={self.state.name} "
            f"target={label} "
            f"score={score:.3f} "
            f"threshold={threshold:.3f}"
        )

        self.debug_snapshot(img, f"miss_{label}")

    def debug_match(self, label, name, score, threshold, loc, hw, img=None):
        if not DEBUG:
            return

        self.log(
            f"[TREASURE-DEBUG][MATCH] "
            f"state={self.state.name} "
            f"elapsed={self._seconds_in_state():.2f}s "
            f"target={label} "
            f"template={name} "
            f"score={score:.3f} "
            f"threshold={threshold:.3f} "
            f"matched={bool(name and score >= threshold)} "
            f"loc={loc} hw={hw}"
        )

        if img is not None:
            self.debug_match_miss(img, label, name, score, threshold)

    def read_timer_seconds(self, img) -> Optional[int]:
        if not _HAS_TESSERACT:
            return None
        roi, _ = crop_roi(img, ROI_TIMER_TEXT)
        # OCR benchmark: min BGR / 210 / 3x / no blur
        if roi is None or roi.size == 0:
            return None

        b, g, r = cv2.split(roi)
        g = cv2.min(cv2.min(b, g), r)
        g = cv2.resize(g, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        _, th = cv2.threshold(g, 210, 255, cv2.THRESH_BINARY)
        # whitelist per ridurre rumore
        config = "--psm 7 -c tessedit_char_whitelist=0123456789:"
        ocr_started = time.perf_counter()
        try:
            txt = pytesseract.image_to_string(
                th, config=config, timeout=2.0
            )
        except RuntimeError as exc:
            self.log(f"[TREASURE][OCR] error: {exc}")
            return None

        self.log(
            f"[TREASURE][PERF] OCR="
            f"{(time.perf_counter() - ocr_started) * 1000:.1f}ms"
        )
        self.log(f"[TREASURE-FLOW] OCR raw='{txt}'")
        sec = parse_timer_text_to_seconds(txt)

        if DEBUG:
            self.log(
                f"[TREASURE-DEBUG][OCR] "
                f"state={self.state.name} "
                f"raw={txt!r} seconds={sec}"
            )

        cv2.imwrite("debug/treasure/timer_roi.png", roi)
        cv2.imwrite("debug/treasure/timer_thresh.png", th)

        return sec

    def trigger(self, coords=None, loc=None, hw=None):
    
        if not WORKFLOW_MANAGER.acquire(Workflow.TREASURE):
            return
    
        self.start_coords = coords
        self.start_loc = loc
        self.start_hw = hw
        self.chat_attempts = 0
        self._treasure_start_patch = None

        self.record_requested = False
        self.flow_start_ts = time.time()
        self._timer_wait_started = None

        if DEBUG:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.debug_dir = os.path.join(
                "debug", "treasure", f"run_{run_id}"
            )
            os.makedirs(self.debug_dir, exist_ok=True)
            self.debug_counter = 0
            self.debug_last_state = None
            self.log(f"[TREASURE-DEBUG][RUN] {self.debug_dir}")
        self.set_state(FlowState.GO_CHAT)
        self.timer_missing_ticks = 0
        self.heli_missing_ticks = 0
        self.timer_disappeared_ts = None
        self.last_timer_ocr_ts = 0.0
        self.last_timer_seconds = None
        self.log("[TREASURE-FLOW] trigger -> GO_CHAT")

    def set_state(self, new_state: FlowState):
        previous = self.state
        elapsed = time.time() - self.state_enter_ts

        self.state = new_state
        self.state_enter_ts = time.time()

        self.log(
            f"[TREASURE-DEBUG][STATE] "
            f"{previous.name} -> {new_state.name} "
            f"previous_duration={elapsed:.2f}s"
        )

        self.debug_last_state = None
        self.debug_last_miss_ts = 0.0

    def _seconds_in_state(self):
        return time.time() - self.state_enter_ts

    def _match_digging_heli(self, img):
        started = time.perf_counter()

        roi, coords = crop_roi(img, ROI_HELI)
        hint = getattr(self, "_digging_heli_hint", None)

        name = None
        score = 0.0
        loc = None
        hw = None
        mode = "FULL"

        if hint is not None:
            (mx, my), (th, tw) = hint

            margin = 100
            rh, rw = roi.shape[:2]

            x1 = max(0, mx - margin)
            y1 = max(0, my - margin)
            x2 = min(rw, mx + tw + margin)
            y2 = min(rh, my + th + margin)

            local_roi = roi[y1:y2, x1:x2]

            if local_roi.size > 0:
                try:
                    name, score, loc, hw = match_any(
                        local_roi, self.t_heli
                    )
                except cv2.error:
                    name = None
                    score = 0.0

                if name is not None and score >= THR_HELI:
                    loc = (loc[0] + x1, loc[1] + y1)
                    mode = "LOCAL"

        # Original ROI remains the fallback.
        if mode == "FULL":
            name, score, loc, hw = match_any(
                roi, self.t_heli
            )

        if name is not None and score >= THR_HELI:
            self._digging_heli_hint = (loc, hw)

        elapsed = (time.perf_counter() - started) * 1000

        if mode != getattr(self, "_digging_match_mode", None):
            self.log(
                f"[TREASURE][HELI-TRACK] mode={mode} "
                f"score={score:.3f} duration={elapsed:.1f}ms"
            )
            self._digging_match_mode = mode

        return name, score, loc, hw, coords

    def _get_spam_target(self):
        with self.spam_target_lock:
            return self.spam_target

    def _set_spam_target(self, x, y):
        with self.spam_target_lock:
            self.spam_target = (x, y)

    def _run_spam(self, img, cx, cy, duration):
        started = time.monotonic()

        try:
            self.spam_result = spam_tap_target(
                img, cx, cy, duration,
                target_fn=self._get_spam_target,
                stop_event=self.spam_stop_event
            )
        except Exception as exc:
            self.log(f"[TREASURE-FLOW] spam error: {exc}")
        finally:
            actual = time.monotonic() - started
            rate = self.spam_result / actual if actual > 0 else 0

            self.log(
                f"[TREASURE-FLOW] spam completed "
                f"taps={self.spam_result} "
                f"planned={duration:.1f}s "
                f"actual={actual:.2f}s "
                f"rate={rate:.2f} taps/s"
            )

    def _finish(self, reason):
        self.spam_stop_event.set()

        if self.spam_thread and self.spam_thread.is_alive():
            self.spam_thread.join()

        self.spam_thread = None

        self.log(f"[TREASURE-FLOW] finish: {reason}")

        self.recorder.stop()

        if self.stop_record_fn:
            self.stop_record_fn()

        self.set_state(FlowState.IDLE)
        self.flow_start_ts = None
        self.timer_disappeared_ts = None
        WORKFLOW_MANAGER.release(Workflow.TREASURE)

    def _check_state_timeout(self):
        timeout = STATE_TIMEOUTS.get(self.state.name)

        if timeout is None:
            return False

        elapsed = self._seconds_in_state()

        if elapsed <= timeout:
            return False

        self._finish(
            f"state timeout {self.state.name} "
            f"elapsed={elapsed:.1f}s limit={timeout:.1f}s"
        )
        return True

    def _cooldown_ok(self) -> bool:
        return (time.time() - self.last_action_ts) >= ACTION_COOLDOWN_SEC

    def _mark_action(self):
        self.last_action_ts = time.time()

    def _close_treasure_popup(self, img):
        try:
            return self._close_treasure_popup_impl(img)
        except Exception as exc:
            self.log(f"[TREASURE][POPUP] error: {exc}")
            return False

    def _close_treasure_popup_impl(self, img):
        from core.simple_events import SIMPLE_EVENTS
        from core.bot_utils import load_templates

        cfg = SIMPLE_EVENTS["confirm_popup"]

        if not hasattr(self, "_treasure_popup_templates"):
            self._treasure_popup_templates = load_templates(
                cfg["templates"]
            )

        if not self._treasure_popup_templates:
            return False

        started = time.perf_counter()

        roi, _ = crop_roi(img, cfg["roi"])
        name, score, _, _ = match_any(
            roi, self._treasure_popup_templates
        )

        self.log(
            f"[TREASURE][PERF] popup matching="
            f"{(time.perf_counter() - started) * 1000:.1f}ms "
            f"template={name} score={score:.3f}"
        )

        if name and score >= cfg["threshold"]:
            adb_tap(50, 50)
            self._mark_action()
            self.log(
                f"[TREASURE] appointment popup closed "
                f"template={name} score={score:.3f}"
            )
            return True

        return False

    def _treasure_icon_patch(self, img):
        if (
            self.start_coords is None
            or self.start_loc is None
            or self.start_hw is None
        ):
            return None

        x0, y0 = self.start_coords[:2]
        tx, ty = self.start_loc
        h, w = self.start_hw[:2]

        x = x0 + tx
        y = y0 + ty

        patch = img[y:y+h, x:x+w]

        if patch.size == 0 or patch.shape[:2] != (h, w):
            return None

        return patch

    def step(self, img):
        if self.state == FlowState.IDLE:
            return

        if DEBUG and self.debug_last_state != self.state:
            self.debug_snapshot(img, "state_entry")
            self.debug_last_state = self.state

        # --------------------------------------------------
        # PER-STATE TIMEOUT
        # --------------------------------------------------
        if self._check_state_timeout():
            return

        # sicurezza anti-ripetizione
        if not self._cooldown_ok() and self.state not in (FlowState.DIGGING_SPAM,):
            return

        # -------------------------
        # 1) GO_CHAT: a questo punto tu hai già tappato il tesoro altrove o lo farai qui
        # Se vuoi farlo qui: aggiungi template del "tesoro" e tap.
        # Per ora consideriamo che dopo trigger tu sia già finito in chat o stai per finirci.
        # -------------------------
        if self.state == FlowState.GO_CHAT:
            self._digging_heli_hint = None
            self._digging_match_mode = None
            if self._close_treasure_popup(img):
                return

            if self.start_coords is None:
                self.log("[TREASURE-FLOW] missing coords")
                self._finish("flow stopped")
                return

            if self.chat_attempts == 0:
                patch = self._treasure_icon_patch(img)
                if patch is not None:
                    self._treasure_start_patch = patch.copy()

            cx, cy = tap_match_in_fullscreen(
                self.start_coords,
                self.start_loc,
                self.start_hw
            )
        
            self.chat_attempts += 1
            self.log(
                f"[TREASURE-FLOW] tap treasure @ {cx},{cy} "
                f"attempt={self.chat_attempts}/3"
            )
        
            time.sleep(1.2)

            # Piccolo delay e passa a cercare il link in chat
            self.set_state(FlowState.IN_CHAT_FIND_LINK)
            self._mark_action()
            self.log("[TREASURE-FLOW] -> IN_CHAT_FIND_LINK")
            return

        # -------------------------
        # 2) IN_CHAT_FIND_LINK: trova "Explore Treasure" e tappalo
        # -------------------------
        if self.state == FlowState.IN_CHAT_FIND_LINK:
            # --- CHECK: siamo ancora in chat? ---
            chat_ui_started = time.perf_counter()
            roi_chat_ui, _ = crop_roi(img, (0.0, 1.0, 0.0, 1.0))  # zona input chat
            name_ui, score_ui, loc_ui, hw_ui = match_any(
                roi_chat_ui, self.t_chat_ui
            )
            self.log(
                f"[TREASURE][PERF] chat UI="
                f"{(time.perf_counter() - chat_ui_started) * 1000:.1f}ms"
            )

            self.debug_match(
                "chat_ui", name_ui, score_ui, 0.6, loc_ui, hw_ui, img
            )

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            debug_dir = "debug/chat_ui"
            os.makedirs(debug_dir, exist_ok=True)
        
            if not (name_ui and score_ui >= 0.6):
                # Do not infer navigation from a missing UI template.
                self.log(
                    f"[TREASURE-FLOW] chat UI uncertain "
                    f"score={score_ui:.3f}; checking treasure link"
                )

            if not self.t_chat:
                self.log("[TREASURE-FLOW] manca template chat_link/, stop flow")
                self._finish("flow stopped")
                return

            roi, coords = crop_roi(img, ROI_CHAT_LINK)

            self.log(f"[DEBUG] ROI_CHAT_LINK: x={coords[0]}, y={coords[1]}, w={roi.shape[1]}, h={roi.shape[0]}")

            chat_link_started = time.perf_counter()
            name, score, loc, hw = match_any(roi, self.t_chat)
            self.log(
                f"[TREASURE][PERF] chat link="
                f"{(time.perf_counter() - chat_link_started) * 1000:.1f}ms"
            )
            self.debug_match("chat_link", name, score, THR_CHAT_LINK, loc, hw, img)
            if name:
                self.log(f"[DEBUG] Match trovato: template={name}, score={score:.3f}, pos={loc}, dim={hw}")
            else:
                self.log(f"[DEBUG] Nessun match nella ROI della chat (link non trovato)")

            if name and score >= THR_CHAT_LINK:
                xs, ys, _, _ = coords
                cx, cy = tap_match_in_fullscreen(coords, loc, hw)
                self._mark_action()
                self.log(f"[TREASURE-FLOW] chat link tap @ {cx},{cy} score={score:.3f} thr={THR_CHAT_LINK}")
                time.sleep(2.5)
                self.set_state(FlowState.IN_MAP_FIND_HELI)
            else:
                    self.log(f"[TREASURE-FLOW] link non ancora valido: score={score:.3f} < thr={THR_CHAT_LINK}")

            if (
                not (name and score >= THR_CHAT_LINK)
                and not (name_ui and score_ui >= 0.6)
                and self.chat_attempts < 3
                and self._seconds_in_state() >= 2.0
            ):
                if self._close_treasure_popup(img):
                    return

                patch = self._treasure_icon_patch(img)
                original = self._treasure_start_patch

                if (
                    patch is not None
                    and original is not None
                    and patch.shape == original.shape
                    and original.std() > 1.0
                ):
                    retry_score = float(cv2.matchTemplate(
                        patch, original, cv2.TM_CCOEFF_NORMED
                    )[0, 0])

                    if retry_score >= 0.90:
                        self.log(
                            f"[TREASURE] chat retry "
                            f"score={retry_score:.3f} "
                            f"next_attempt={self.chat_attempts + 1}/3"
                        )

                        self.set_state(FlowState.GO_CHAT)
                        return

            cv2.imwrite("debug/treasure/debug_roi_chat_link.png", roi)

            return

        # -------------------------
        # 3) IN_MAP_FIND_HELI: trova elicottero e tappalo
        # -------------------------
        if self.state == FlowState.IN_MAP_FIND_HELI:
            if not self.t_heli:
                self.log("[TREASURE-FLOW] manca template helicopter/, stop flow")
                self._finish("flow stopped")
                return

            heli_started = time.perf_counter()
            roi, coords = crop_roi(img, ROI_HELI)
            name, score, loc, hw = match_any(roi, self.t_heli)

            self.log(
                f"[TREASURE][PERF] helicopter matching="
                f"{(time.perf_counter() - heli_started) * 1000:.1f}ms"
            )
            self.debug_match("helicopter", name, score, THR_HELI, loc, hw, img)
            if name and score >= THR_HELI:
                cx, cy = tap_match_in_fullscreen(coords, loc, hw)
                self._mark_action()
                self.log(f"[TREASURE-FLOW] heli tap @ {cx},{cy} score={score:.3f} thr={THR_HELI}")
                self.set_state(FlowState.IN_HELI_FIND_MAGNIFIER)
            return

        # -------------------------
        # 4) IN_HELI_FIND_MAGNIFIER: trova la lente "Explore" e tappala
        # -------------------------
        if self.state == FlowState.IN_HELI_FIND_MAGNIFIER:
            if not self.t_mag:
                self.log("[TREASURE-FLOW] manca template magnifier/, stop flow")
                self._finish("flow stopped")
                return

            roi, coords = crop_roi(img, ROI_MAGNIFIER)
            name, score, loc, hw = match_any(roi, self.t_mag)
            self.debug_match("magnifier", name, score, THR_MAGNIFIER, loc, hw, img)
            if name and score >= THR_MAGNIFIER:
                cx, cy = tap_match_in_fullscreen(coords, loc, hw)
                self._mark_action()
                self.log(f"[TREASURE-FLOW] magnifier tap @ {cx},{cy} score={score:.3f} thr={THR_MAGNIFIER}")
                self.set_state(FlowState.IN_TEAM_FIND_MARCH)
                return

            # Lente non riconosciuta: controlla se il timer è già visibile.
            roi_heli, _ = crop_roi(img, ROI_HELI)
            heli_name, heli_score, _, _ = match_any(roi_heli, self.t_heli)

            if heli_name and heli_score >= THR_HELI:
                self.heli_missing_ticks = 0
            else:
                self.heli_missing_ticks += 1
                self.log(
                    f"[TREASURE-FLOW] helicopter missing "
                    f"{self.heli_missing_ticks}/5"
                )
                if self.heli_missing_ticks >= 5:
                    self._finish("helicopter disappeared")
                    return

            sec = self.read_timer_seconds(img)

            if sec is not None:
                self.log(
                    f"[TREASURE-FLOW] timer already visible ({sec}s) "
                    "-> DIGGING_WAIT_TIMER"
                )
                self.timer_missing_ticks = 0
                self._mark_action()
                self.set_state(FlowState.DIGGING_WAIT_TIMER)

            return

        # -------------------------
        # 5) IN_TEAM_FIND_MARCH: tap sul bottone March (team già selezionato di default)
        # -------------------------
        if self.state == FlowState.IN_TEAM_FIND_MARCH:
            # Verifica che almeno una macchina sia libera (icona Z).
            car_sleep_path = os.path.join(
                TEMPLATES_DIR,
                "treasure_flow", "car_sleep", "car_sleep.png"
            )
            car_sleep = cv2.imread(car_sleep_path)

            if car_sleep is not None:
                # Le tre macchine sono nella colonna destra.
                roi_sleep, _ = crop_roi(
                    img, (0.82, 1.0, 0.38, 0.65)
                )
                _, sleep_score, _, _ = match_any(
                    roi_sleep, [("car_sleep.png", car_sleep)]
                )

                self.log(
                    f"[TREASURE-FLOW] car_sleep score={sleep_score:.3f}"
                )

                if sleep_score < 0.84:
                    self.log(
                        "[TREASURE-FLOW] no free cars "
                        "-> skip MARCH -> DIGGING_WAIT_TIMER"
                    )
                    self.timer_missing_ticks = 0
                    self._mark_action()
                    self.set_state(FlowState.DIGGING_WAIT_TIMER)
                    return

            # MARCH opzionale: attendi al massimo 15 secondi.
            if self.t_march:
                roi, coords = crop_roi(img, ROI_MARCH)
                name, score, loc, hw = match_any(roi, self.t_march)
                self.debug_match("march", name, score, THR_MARCH, loc, hw, img)

                if name and score >= THR_MARCH:
                    cx, cy = tap_match_in_fullscreen(coords, loc, hw)
                    self._mark_action()
                    self.log(
                        f"[TREASURE-FLOW] MARCH tap @ {cx},{cy} "
                        f"score={score:.3f} thr={THR_MARCH}"
                    )
                    self.set_state(FlowState.AFTER_MARCH_TAP_HELI)
                    self.timer_missing_ticks = 0
                    return

            if time.time() - self.state_enter_ts >= 15.0:
                self.log(
                    "[TREASURE-FLOW] MARCH non trovato entro 15s "
                    "-> DIGGING_WAIT_TIMER"
                )
                self.timer_missing_ticks = 0
                self._mark_action()
                self.set_state(FlowState.DIGGING_WAIT_TIMER)

            return

        # -------------------------
        # AFTER_MARCH_TAP_HELI
        # -------------------------
        if self.state == FlowState.AFTER_MARCH_TAP_HELI:
            roi, coords = crop_roi(img, ROI_HELI)
            name, score, loc, hw = match_any(roi, self.t_heli)
            self.debug_match("helicopter", name, score, THR_HELI, loc, hw, img)

            if name and score >= THR_HELI:
                self.log("[TREASURE-FLOW] helicopter visible -> wait timer (no second tap)")
                self._mark_action()
                self.set_state(FlowState.DIGGING_WAIT_TIMER)

            return

        # -------------------------
        # 6) DIGGING_WAIT_TIMER: aspetta timer OCR; se <=5 -> SPAM
        # -------------------------
        if self.state == FlowState.DIGGING_WAIT_TIMER:
            # Elicottero presente: il workflow deve continuare.
            (
                heli_name, heli_score,
                heli_loc, heli_hw, heli_coords
            ) = self._match_digging_heli(img)

            if heli_name is not None and heli_score >= THR_HELI:
                self.heli_missing_ticks = 0
                self.state_enter_ts = time.time()
                self._timer_wait_started = None
            else:
                self.heli_missing_ticks += 1
                self.log(
                    f"[TREASURE-FLOW] helicopter missing "
                    f"{self.heli_missing_ticks}/5"
                )
                if self.heli_missing_ticks >= 5:
                    self._finish("helicopter disappeared")
                    return

            # OCR ogni 2s; sotto i 20s ogni 0.5s.
            now = time.monotonic()
            interval = 0.5 if (
                self.last_timer_seconds is not None
                and self.last_timer_seconds < 20
            ) else 2.0

            if now - self.last_timer_ocr_ts < interval:
                return

            self.last_timer_ocr_ts = now
            sec = self.read_timer_seconds(img)

            if sec is not None:
                self.last_timer_seconds = sec

            if sec is None:
                # OCR opzionale: non interrompere il workflow.
                self.timer_missing_ticks += 1
                return

            self._timer_wait_started = None

            # Timer presente
            self.timer_missing_ticks = 0
            self.log(f"[TREASURE-FLOW] timer={sec}s")

            if sec <= RECORD_START_SECONDS and not self.record_requested:
                if is_treasure_record_enabled():
                    self.record_requested = True
                    self.recorder.start()

            if sec <= SPAM_WHEN_REMAINING_SEC and _HAS_TESSERACT:

                if heli_name is None or heli_score < THR_HELI:
                    self.log("[TREASURE-FLOW] spam skipped: helicopter not visible")
                    return

                xs, ys = heli_coords[:2]
                mx, my = heli_loc
                th, tw = heli_hw

                cx = xs + mx + tw // 2
                cy = ys + my + th // 2

                self.set_state(FlowState.DIGGING_SPAM)
                self._mark_action()

                duration = float(sec) + SPAM_EXTRA_SECONDS
                spam_start = time.monotonic()

                self.log(
                    f"[TREASURE-FLOW] spam target=({cx},{cy}) "
                    f"heli_score={heli_score:.3f} "
                    f"radius={SPAM_TAP_RADIUS_PX}px "
                    f"requested={SPAM_TAPS_PER_SECOND} taps/s "
                    f"duration={duration:.1f}s"
                )

                self._set_spam_target(cx, cy)
                self.spam_stop_event.clear()
                self.spam_result = 0

                self.spam_thread = threading.Thread(
                    target=self._run_spam,
                    args=(img, cx, cy, duration),
                    daemon=True,
                    name="treasure-spam"
                )
                self.spam_thread.start()

            return

        # -------------------------
        # 7) DIGGING_SPAM: tap come un demonio nella zona fra elicottero e timer
        #    Stop quando timer finisce (non leggibile per N tick)
        # -------------------------
        if self.state == FlowState.DIGGING_SPAM:

            if self.spam_thread and self.spam_thread.is_alive():

                name, score, loc, hw, coords = (
                    self._match_digging_heli(img)
                )

                if name is not None and score >= THR_HELI:
                    xs, ys = coords[:2]
                    mx, my = loc
                    th, tw = hw

                    cx = xs + mx + tw // 2
                    cy = ys + my + th // 2

                    previous = self._get_spam_target()
                    self._set_spam_target(cx, cy)

                    if previous != (cx, cy):
                        self.log(
                            f"[TREASURE-SPAM] target updated "
                            f"{previous} -> ({cx},{cy}) "
                            f"score={score:.3f}"
                        )

                # Se l'elicottero scompare, manteniamo
                # l'ultima posizione valida.
                return

            self.spam_thread = None

            if self.spam_result == 0:
                self.log(
                    "[TREASURE-FLOW] spam failed: no confirmed taps"
                )
                self.set_state(FlowState.DIGGING_WAIT_TIMER)
                return

            self.set_state(FlowState.WAIT_TOKEN)
            self._mark_action()
            return

        # -------------------------
        # 8) RETURN_HQ: tappa Headquarters e reset
        # -------------------------
        # Recupero doblone dopo lo spam.
        if self.state == FlowState.WAIT_TOKEN:

            # Lo spam potrebbe aver gia' aperto la ricompensa.
            congr_name, congr_score, _, _ = match_any(
                img, self.t_congr
            )

            if congr_name and congr_score >= THR_CONGR:
                self.log("[WAIT_TOKEN] Congratulations already visible")
                self.set_state(FlowState.WAIT_CONGR)
                return

            roi, coords = crop_roi(img, ROI_TOKEN_AREA)

            token_name, score, loc, hw = match_any(
                roi, self.t_token
            )

            self.log(
                f"[WAIT_TOKEN] template={token_name} "
                f"score={score:.3f} "
                f"elapsed={self._seconds_in_state():.2f}s"
            )

            if token_name and score >= THR_TOKEN:
                self.debug_snapshot(img, "token_found")

                x, y = tap_match_in_fullscreen(
                    coords, loc, hw
                )

                self.log(
                    f"[WAIT_TOKEN] TAP token={token_name} "
                    f"score={score:.3f} @ {x},{y}"
                )

                self._mark_action()
                self.set_state(FlowState.WAIT_CONGR)
                return

            if self._seconds_in_state() > TIMEOUT_TOKEN_SEC:
                self.log("[WAIT_TOKEN] timeout -> RETURN_HQ")
                self.set_state(FlowState.RETURN_HQ)

            return

        # Verifica e chiusura ricompensa.
        if self.state == FlowState.WAIT_CONGR:

            name, score, _, _ = match_any(
                img, self.t_congr
            )

            self.log(
                f"[WAIT_CONGR] score={score:.3f} "
                f"elapsed={self._seconds_in_state():.2f}s"
            )

            if name and score >= THR_CONGR:
                self.debug_snapshot(img, "reward")

                if _HAS_TESSERACT:
                    try:
                        gray = cv2.cvtColor(
                            img, cv2.COLOR_BGR2GRAY
                        )
                        gray = cv2.threshold(
                            gray, 150, 255, cv2.THRESH_BINARY
                        )[1]
                        txt = pytesseract.image_to_string(
                            gray, config="--psm 6"
                        )
                        self.log(f"REWARD: {txt}")
                    except Exception as exc:
                        self.log(f"[WAIT_CONGR] OCR error: {exc}")

                adb_tap(50, 50)
                self._mark_action()
                self.set_state(FlowState.RETURN_HQ)
                return

            if self._seconds_in_state() > TIMEOUT_CONGR_SEC:
                self.log("[WAIT_CONGR] timeout -> RETURN_HQ")
                self.set_state(FlowState.RETURN_HQ)

            return

        if self.state == FlowState.RETURN_HQ:
            cx, cy = tap_center_of_roi(img, ROI_HEADQUARTERS_BTN)
            self._mark_action()
            self.log(f"[TREASURE-FLOW] tap Headquarters @ {cx},{cy} -> IDLE")
            self._finish("flow completed")

            return


# ============================================================
# THREAD READY-TO-USE (tu lo colleghi al tuo screenshot_producer)
# ============================================================

def treasure_flow_watcher(stop_evt: threading.Event,
                         screenshot_path: str,
                         screenshot_lock: Optional[threading.Lock] = None,
                         log_fn=print):
    """
    - screenshot_path: lo stesso file che aggiorna screenshot_producer
    - screenshot_lock: se nel tuo main hai un lock globale, passalo qui
    """
    flow = TreasureFlow(log_fn=log_fn)

    # espone una funzione comoda: chiamala dal tuo treasure_watcher quando rilevi
    # esempio:
    #   flow.trigger()
    treasure_flow_watcher.flow = flow  # type: ignore

    while not stop_evt.is_set():
        if screenshot_lock:
            with screenshot_lock:
                img = load_image(screenshot_path)
        else:
            img = load_image(screenshot_path)

        if img is not None:
            flow.step(img)

        time.sleep(FLOW_TICK_SEC)
