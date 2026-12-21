#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from project_paths import RUNTIME_DIR
from project_paths import TEMPLATES_DIR, template_path
from project_paths import PROJECT_ROOT
import os
import subprocess
import threading
import time
from datetime import datetime
from core.game_calendar import game_day_key, zombie_tank_schedule_active
from typing import List, Tuple

import cv2
import numpy as np
import requests

from config import DISCORD_WEBHOOK_URL

from workflows.bounty_flow import BountyFlow
from workflows.truck_flow import TruckFlow
from workflows.kill_zombie_flow import KillZombieFlow
from workflows.vault_flow import VaultFlow
from workflows.donation_flow import DonationFlow
from workflows.xmas_flow import XmasFlow
from workflows.troops_flow import TroopsFlow
from workflows.forziere_flow import ForziereFlow
from workflows.heal_flow import HealFlow
from workflows.hero_flow import HeroFlow
from config.hero_schedule import hero_slot_key
from workflows.ministry_flow import MinistryFlow
from workflows.rally_flow import RallyFlow, RALLY_TRIGGER_ROI
from workflows.research_flow import ResearchFlow
from workflows.workers_flow import WorkersFlow
from workflows.complete_research_flow import CompleteResearchFlow
from workflows.tank_flow import TankFlow
from core.simple_events import SIMPLE_EVENTS
from workflows.treasure_flow_simplified import TreasureFlowSimplified
from workflows.treasure_flow import TreasureFlow

from core.workflow_manager import WORKFLOW_MANAGER, Workflow
from core.flow_control import (
    is_flow_enabled,
    get_treasure_flow_mode,
)

# Treasure workflow selection is loaded at startup.
TREASURE_FLOW_MODE = get_treasure_flow_mode()

# ============================================================
# CONFIG
# ============================================================

BASE_DIR = str(PROJECT_ROOT)

ADB_CMD = "adb"
ADB_DEVICE = "192.168.0.95:5555"

DEBUG = False
DEBUG_EVENTS_ONLY = True
DEBUG_SAVE_ROIS = False

# ============================================================
# EXECUTION ENGINE
# ============================================================

# False = comportamento attuale
# True  = nuovo motore sincronizzato agli screenshot
ENABLE_SCREENSHOT_DRIVEN_ENGINE = True

# Piccola pausa prima di acquisire il frame successivo.
# In questa prima fase NON sostituisce gli sleep interni ai workflow.
SCREENSHOT_DRIVEN_DELAY_SEC = 0.30
# ============================================================


# ============================================================
# HERO SCHEDULE
# ============================================================

HERO_LAST_RUN_PATH = str(RUNTIME_DIR / "hero_last_run.txt")
HERO_ACTIVE_SLOT = None

ENABLE_MULTI_RESOURCE_COLLECTION = True

# TANK: same daily schedule as KILL ZOMBIE.
ENABLE_TANK_FLOW = True
TANK_LAST_RUN_PATH = str(RUNTIME_DIR / "tank_last_run.txt")


def _tank_already_ran_today(now):
    try:
        with open(TANK_LAST_RUN_PATH, encoding="utf-8") as f:
            return f.read().strip() == game_day_key(now)
    except FileNotFoundError:
        return False


def _mark_tank_completed_today():
    today = game_day_key()
    with open(TANK_LAST_RUN_PATH, "w", encoding="utf-8") as f:
        f.write(today + "\n")
    log_event(f"[TANK] completed today={today}")




DEBUG_DIR = os.path.join(BASE_DIR, "debug")
DEBUG_RALLY_DIR = os.path.join(DEBUG_DIR, "rally")
os.makedirs(DEBUG_DIR, exist_ok=True)
os.makedirs(DEBUG_RALLY_DIR, exist_ok=True)

SCREENSHOT_PATH = os.path.join(DEBUG_DIR, "screen_treasure.png")
SCREENSHOT_LOCK = threading.Lock()
SCREENSHOT_ERROR_COUNT = 0
SCREENSHOT_ERROR_MAX = 3
SCREENSHOT_ACTIVE_INTERVAL_SEC = 0.30
SCREENSHOT_IDLE_INTERVAL_SEC = 1.20

MAIN_LOOP_ACTIVE_SLEEP_SEC = 0.08
MAIN_LOOP_IDLE_SLEEP_SEC = 0.80

TEMPLATES_TREASURES_DIR = os.path.join(TEMPLATES_DIR, "treasures")
TEMPLATES_HEAL_DIR = os.path.join(TEMPLATES_DIR, "heal")
TEMPLATES_HQ_UPGRADE_DIR = os.path.join(TEMPLATES_DIR, "hq_upgrade")

MATCH_THRESHOLD_TREASURE = 0.75
MATCH_THRESHOLD_HEAL = 0.85
MATCH_THRESHOLD_HOSPITAL = 0.85
MATCH_THRESHOLD_HQ = 0.55

MIN_SECONDS_BETWEEN_TREASURE_ALERTS = 2
CONSECUTIVE_HITS_REQUIRED_TREASURE = 1
TREASURE_SCAN_INTERVAL_SEC = 1.5

HEAL_ICON_ROI = (0.697, 0.937, 0.581, 0.693)
HOSPITAL_BANNER_ROI = (0.0, 1.0, 0.0, 0.22)
HOSPITAL_FIRST_ROW_NUMBER_LABEL_ROI = (0.78, 0.93, 0.33, 0.42)
HEAL_BATCH_DEFAULT = 100
HEAL_BATCH_ALREADY_SET = False

HQ_BUBBLE_ROI = (0.50, 0.82, 0.84, 0.97)
HQ_GIFT_ROI = (0.15, 0.85, 0.20, 0.70)
HQ_OPEN_ROI = (0.30, 0.70, 0.45, 0.80)
HQ_CONFIRM_ROI = (0.25, 0.75, 0.60, 0.90)
HQ_COOLDOWN_SEC = 5

TREASURE_ROI = (0.50, 0.82, 0.84, 0.97)

RESOURCE_EVENTS = {"wood", "meal", "electricity", "alloy", "zelt", "experience"}
MULTI_RESOURCE_BLOCK_SECONDS = 1

MINISTRY_BLOCKER_ICON_DIR = os.path.join(
    TEMPLATES_DIR,
    "ministry",
    "blocker_icons",
)
HQ_VIEW_DIR = os.path.join(TEMPLATES_DIR, "ministry", "hq_view")

MINISTRY_BLOCKER_THRESHOLD = 0.80

# Last blocker reported in the log.
# Used only to suppress duplicate detection messages.
_last_ministry_blocker_name = None
HQ_VIEW_THRESHOLD = 0.80

HQ_VIEW_ROI = (0.72, 1.00, 0.82, 1.00)
LEFT_ICON_ROI = (0.00, 0.16, 0.33, 0.82)
TOP_ICON_ROI = (0.14, 0.55, 0.07, 0.12)

DONATION_MAIN_COOLDOWN_SEC = 180
RESEARCH_MAIN_COOLDOWN_SEC = 120

# ============================================================
# RUNTIME STATE
# ============================================================

_last_multi_resource_time = 0.0
_last_treasure_scan_ts = 0.0
_last_treasure_alert_ts = 0.0
_treasure_hits = 0
_last_hq_action_ts = 0.0
_last_donation_main_trigger = 0.0
_last_research_main_trigger = 0.0
_frame_counter = 0

CAPTURE_MODE = os.environ.get(
    "LASTZ_CAPTURE_MODE", "stream"
).lower()

_video_stream = None
_video_last_id = 0
_video_capture_source = None
_video_missing_since = None
_video_retry_after = 0.0

VIDEO_FAILURE_TIMEOUT = 5.0
VIDEO_RETRY_COOLDOWN = 30.0


_perf_tick_stats = {}

_simple_event_templates = {}
_last_fire_simple_event = {}
_last_generic_fire = 0.0

# GENERIC state across successive screenshots.
_generic_scan = {
    "active": False,
    "events": [],
    "index": 0,
    "executed": [],
    "started": 0.0,
    "wait_frame": None,
    "wait_mtime": None,
    "wait_started": 0.0,
}

GENERIC_SCAN_TIMEOUT_SEC = 90.0
GENERIC_FRAME_TIMEOUT_SEC = 15.0


_hq_upgrade_state = {"state": "IDLE"}
_hq_templates = None
_destroyer_flow = None

HEAL_ICON_TEMPLATES = []
MINISTRY_BLOCKER_TEMPLATES = []
HQ_VIEW_TEMPLATES = []
TREASURE_TEMPLATES = []

flows = {
    "bounty": None,
    "truck": None,
    "kill_zombie": None,
    "vault": None,
    "donation": None,
    "xmas": None,
    "troops": None,
    "ministry": None,
    "forziere": None,
    "hero": None,
    "research": None,
    "rally": None,
    "treasure": None,
}

# ============================================================
# LOG / ADB / IMAGE HELPERS
# ============================================================

def log_event(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(cmd: List[str], timeout: int = 30) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
            text=True,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 1, "", "timeout"


def check_adb_device() -> bool:
    code, out, err = run_cmd(
        [ADB_CMD, "-s", ADB_DEVICE, "get-state"],
        timeout=5
    )

    if code != 0 or out.strip() != "device":
        print(f"[!] Device {ADB_DEVICE} unavailable: {err.strip()}")
        return False

    print(f"[+] Device: {ADB_DEVICE}")
    return True


def reset_adb() -> None:
    try:
        print(f"[ADB] reconnecting to {ADB_DEVICE}")

        subprocess.run(
            [ADB_CMD, "disconnect", ADB_DEVICE],
            timeout=5
        )

        subprocess.run(
            [ADB_CMD, "connect", ADB_DEVICE],
            timeout=10,
            check=True
        )

        print("[ADB] waiting for device")

        subprocess.run(
            [ADB_CMD, "-s", ADB_DEVICE, "wait-for-device"],
            timeout=10,
            check=True
        )

        if check_adb_device():
            print("[ADB] device reconnected")
        else:
            print("[ADB] device reconnection failed")

    except Exception as exc:
        print("[ADB] reset failed:", exc)


def adb_tap(x: int, y: int) -> None:
    subprocess.run([ADB_CMD, "shell", "input", "tap", str(x), str(y)])


def adb_keyevent(code: int) -> None:
    subprocess.run([ADB_CMD, "shell", "input", "keyevent", str(code)])


def adb_input_text(txt: str) -> None:
    subprocess.run([ADB_CMD, "shell", "input", "text", txt.replace(" ", "%s")])


def load_image(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None and DEBUG:
        print("[!] Impossibile leggere immagine:", path)
    return img


def crop_roi(img, roi_frac: Tuple[float, float, float, float]):
    h, w = img.shape[:2]
    x1, x2, y1, y2 = roi_frac
    xs = max(0, min(int(w * x1), w - 1))
    xe = max(xs + 1, min(int(w * x2), w))
    ys = max(0, min(int(h * y1), h - 1))
    ye = max(ys + 1, min(int(h * y2), h))
    return img[ys:ye, xs:xe], (xs, ys, xe, ye)


def load_templates_from_dir(directory: str) -> List[Tuple[str, np.ndarray]]:
    directory = template_path(directory)
    templates = []
    if not os.path.isdir(directory):
        log_event(f"[!] Directory '{directory}' non trovata.")
        return templates

    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            continue

        full = os.path.join(directory, name)
        img = cv2.imread(full, cv2.IMREAD_COLOR)
        if img is None:
            print("[!] Template non leggibile:", full)
            continue

        templates.append((name, img))

    log_event(f"[+] Caricati {len(templates)} template da '{directory}'")
    return templates


def match_any(roi_img: np.ndarray, templates: List[Tuple[str, np.ndarray]]):
    best_name = None
    best_score = 0.0
    best_loc = (0, 0)
    best_hw = (0, 0)

    if roi_img is None or roi_img.size == 0:
        return best_name, best_score, best_loc, best_hw

    rh, rw = roi_img.shape[:2]
    for name, tmpl in templates:
        th, tw = tmpl.shape[:2]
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


def match_any_multiscale(
    roi_img: np.ndarray,
    templates: List[Tuple[str, np.ndarray]],
    scales=(0.80, 0.90, 1.0, 1.10, 1.20),
):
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
            if tw < 8 or th < 8 or rh < th or rw < tw:
                continue

            tmpl_s = cv2.resize(
                tmpl,
                (tw, th),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
            )
            res = cv2.matchTemplate(roi_img, tmpl_s, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > best_score:
                best_score = float(score)
                best_name = name
                best_loc = loc
                best_hw = (th, tw)
                best_scale = scale

    return best_name, best_score, best_loc, best_hw, best_scale


def match_any_fast_scaled(roi_img, templates, scale=0.5):
    if roi_img is None or roi_img.size == 0:
        return None, 0.0, (0, 0), (0, 0)

    perf_total_t0 = time.time() if DEBUG else None

    # 1) Resize ROI
    perf_t0 = time.time() if DEBUG else None

    small_roi = cv2.resize(
        roi_img,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    if DEBUG:
        perf_resize_roi = time.time() - perf_t0

    # 2) Resize templates
    perf_t0 = time.time() if DEBUG else None

    scaled_templates = []

    for name, tmpl in templates:
        th, tw = tmpl.shape[:2]
        tmpl_s = cv2.resize(
            tmpl,
            (max(8, int(tw * scale)), max(8, int(th * scale))),
            interpolation=cv2.INTER_AREA,
        )
        scaled_templates.append((name, tmpl_s))

    if DEBUG:
        perf_resize_templates = time.time() - perf_t0

    # 3) Template matching
    perf_t0 = time.time() if DEBUG else None

    name, score, loc, hw = match_any(small_roi, scaled_templates)

    if DEBUG:
        perf_match = time.time() - perf_t0
        perf_total = time.time() - perf_total_t0

        log_event(
            f"[FAST-PERF] scale={scale:.2f} "
            f"templates={len(templates):2d} "
            f"roi_resize={perf_resize_roi:.4f}s "
            f"tmpl_resize={perf_resize_templates:.4f}s "
            f"match={perf_match:.4f}s "
            f"total={perf_total:.4f}s"
        )

    if name is None:
        return None, score, loc, hw

    return (
        name,
        score,
        (int(loc[0] / scale), int(loc[1] / scale)),
        (int(hw[0] / scale), int(hw[1] / scale))
    )


def tap_match_in_fullscreen(roi_coords, match_loc, tmpl_hw):
    xs, ys, _, _ = roi_coords
    mx, my = match_loc
    th, tw = tmpl_hw
    cx = xs + mx + tw // 2
    cy = ys + my + th // 2
    adb_tap(cx, cy)
    return cx, cy


def tap_outside_popup(img):
    h, w = img.shape[:2]
    x = int(w * 0.04)
    y = int(h * 0.58)
    adb_tap(x, y)
    return x, y


def send_notification(text: str) -> bool:
    if not DISCORD_WEBHOOK_URL:
        log_event(f"[DISCORD] webhook non configurato: {text}")
        return False

    try:
        log_event(f"[DISCORD] sending: {text}")
        resp = requests.post(DISCORD_WEBHOOK_URL, json={"content": text}, timeout=10)
        log_event(f"[DISCORD] status={resp.status_code} ok={resp.ok}")
        return resp.ok
    except Exception as exc:
        log_event(f"[DISCORD] error: {exc}")
        return False


def timed_tick(name, fn, *args):
    if not DEBUG:
        return fn(*args)

    t0 = time.time()
    try:
        return fn(*args)
    finally:
        dur = time.time() - t0
        stats = _perf_tick_stats.setdefault(
            name,
            {"count": 0, "total": 0.0, "max": 0.0}
        )
        stats["count"] += 1
        stats["total"] += dur
        stats["max"] = max(stats["max"], dur)

        if dur >= 0.30:
            log_event(f"[SLOW-TICK] {name} dur={dur:.2f}s")


def print_perf_stats():
    if not DEBUG or not _perf_tick_stats:
        return

    log_event("[PERF] ===== TICK STATS =====")

    for name, stats in _perf_tick_stats.items():
        count = stats["count"]
        total = stats["total"]
        max_dur = stats["max"]
        avg = total / count if count else 0.0

        log_event(
            f"[PERF] {name:<15} "
            f"count={count:6d} "
            f"avg={avg:.4f}s "
            f"max={max_dur:.4f}s "
            f"total={total:.2f}s"
        )

    log_event("[PERF] ======================")


# ============================================================
# SCREENSHOT PRODUCER
# ============================================================

def take_screenshot(path: str) -> bool:
    try:
        proc = subprocess.run(
            [ADB_CMD, "exec-out", "screencap", "-p"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="ignore")
            print("[SCREENSHOT] screencap failed:", err)
            return False

        with open(path, "wb") as file:
            file.write(proc.stdout)
        return True
    except Exception as exc:
        print("[SCREENSHOT] exception:", exc)
        return False

# Latest frame cache and asynchronous monitor publisher.
ASYNC_STREAM_PNG = os.environ.get("LASTZ_ASYNC_PNG", "1") == "1"

_ram_frame = None
_ram_frame_ts = 0.0
_ram_frame_lock = threading.Lock()

_png_condition = threading.Condition()
_png_pending = None
_png_thread = None
_png_stop = False
_png_generation = 0


def cache_frame(img):
    global _ram_frame, _ram_frame_ts

    with _ram_frame_lock:
        _ram_frame = img.copy()
        _ram_frame_ts = time.monotonic()


def load_latest_frame(path=None):
    if ENABLE_SCREENSHOT_DRIVEN_ENGINE:
        with _ram_frame_lock:
            if (
                _ram_frame is not None
                and time.monotonic() - _ram_frame_ts <= 3.0
            ):
                return _ram_frame.copy()
        return None

    return load_image(path or SCREENSHOT_PATH)


def png_publisher():
    global _png_pending

    tmp_path = SCREENSHOT_PATH + ".async.tmp"

    log_event("[PNG] asynchronous publisher started")

    while True:
        with _png_condition:
            _png_condition.wait_for(
                lambda: _png_pending is not None or _png_stop
            )

            if _png_stop:
                return

            img, generation = _png_pending
            _png_pending = None

        started = time.perf_counter()

        try:
            ok, png = cv2.imencode(
                ".png",
                img,
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )

            if not ok:
                raise RuntimeError("PNG encoding failed")

            with open(tmp_path, "wb") as f:
                f.write(png.tobytes())

            with _png_condition:
                if generation == _png_generation and not _png_stop:
                    with SCREENSHOT_LOCK:
                        os.replace(tmp_path, SCREENSHOT_PATH)

            elapsed = (time.perf_counter() - started) * 1000


        except Exception as exc:
            log_event(f"[PNG][ASYNC] error: {exc}")

        finally:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                log_event(f"[PNG] cleanup error: {exc}")


def publish_frame_async(img):
    global _png_pending, _png_thread

    with _png_condition:
        if _png_stop:
            return

        if _png_thread is None or not _png_thread.is_alive():
            _png_thread = threading.Thread(
                target=png_publisher,
                name="png-publisher",
                daemon=True,
            )
            _png_thread.start()

        # Replace pending frame instead of building a queue.
        _png_pending = (img.copy(), _png_generation)
        _png_condition.notify()


def invalidate_png_publisher():
    global _png_pending, _png_generation

    with _png_condition:
        _png_generation += 1
        _png_pending = None


def stop_png_publisher():
    global _png_stop, _png_pending

    with _png_condition:
        _png_stop = True
        _png_pending = None
        _png_condition.notify_all()

    if _png_thread is not None:
        _png_thread.join(timeout=3.0)


def capture_fresh_frame():
    global _video_stream, _video_last_id
    global _video_capture_source
    global _video_missing_since, _video_retry_after
    global SCREENSHOT_ERROR_COUNT, _frame_counter

    if (
        CAPTURE_MODE == "stream"
        and time.monotonic() >= _video_retry_after
    ):
        try:
            if _video_stream is None:
                from core.video_stream import VideoStream

                _video_stream = VideoStream(
                    serial=os.environ.get("ADB_DEVICE") or ADB_DEVICE,
                    log_fn=log_event,
                )

                _video_stream.start()

            capture_started = time.perf_counter()
            deadline = time.monotonic() + 0.5

            if _video_last_id == 0:
                deadline = time.monotonic() + 20

            result = None

            while time.monotonic() < deadline:
                result = _video_stream.latest(
                    max_age=0.5,
                    after_id=_video_last_id,
                )

                if result is not None:
                    break

                time.sleep(0.02)

            if result is None:
                now = time.monotonic()

                if _video_missing_since is None:
                    _video_missing_since = now

                missing = now - _video_missing_since

                if (
                    _video_last_id != 0
                    and missing < VIDEO_FAILURE_TIMEOUT
                ):
                    return None

                status = _video_stream.status()

                if status["connected"] and _video_last_id != 0 and missing < 30:
                    if _video_capture_source != "lz4-probe":
                        log_event(
                            "[VIDEO] No fresh frame; "
                            "keeping H264 connected, probing LZ4"
                        )
                        _video_capture_source = "lz4-probe"

                    invalidate_png_publisher()
                    img = capture_lz4_frame()

                    if img is not None:
                        cache_frame(img)

                    return img

                log_event(
                    f"[VIDEO] fallback: no fresh frame; "
                    f"missing={missing:.2f}s "
                    f"status={status}"
                )

            if result is not None:
                _video_missing_since = None
                img, frame_id, age = result

                if img.shape[:2] != (2408, 1080):
                    raise ValueError(
                        f"Unexpected stream resolution: {img.shape}"
                    )

                frame_wait_ms = (
                    time.perf_counter() - capture_started
                ) * 1000

                cache_started = time.perf_counter()
                cache_frame(img)

                if ASYNC_STREAM_PNG:
                    publish_frame_async(img)

                    cache_ms = (
                        time.perf_counter() - cache_started
                    ) * 1000

                else:
                    png_started = time.perf_counter()

                    ok, png = cv2.imencode(
                        ".png",
                        img,
                        [cv2.IMWRITE_PNG_COMPRESSION, 1],
                    )

                    if not ok:
                        raise RuntimeError("Stream PNG encoding failed")

                    tmp_path = SCREENSHOT_PATH + ".stream.tmp"

                    with open(tmp_path, "wb") as f:
                        f.write(png.tobytes())

                    with SCREENSHOT_LOCK:
                        os.replace(tmp_path, SCREENSHOT_PATH)

                    png_ms = (
                        time.perf_counter() - png_started
                    ) * 1000

                    if frame_wait_ms > 500 or png_ms > 500:
                        log_event(
                            f"[CAPTURE][PERF] "
                            f"wait={frame_wait_ms:.1f}ms "
                            f"png_write={png_ms:.1f}ms "
                            f"decoded_age={age * 1000:.1f}ms"
                        )

                _video_last_id = frame_id
                _frame_counter += 1
                SCREENSHOT_ERROR_COUNT = 0

                if _video_capture_source != "stream":
                    log_event("[CAPTURE] H264 STREAM active")
                    _video_capture_source = "stream"

                return img

        except Exception as exc:
            log_event(f"[VIDEO] capture error: {exc}")

    if _video_stream is not None:
        log_event("[VIDEO] stopping stream before fallback")

        if not _video_stream.stop():
            log_event("[VIDEO] stream still stopping")
            return None

        _video_stream = None
        _video_last_id = 0
        _video_missing_since = None
        _video_retry_after = (
            time.monotonic() + VIDEO_RETRY_COOLDOWN
        )

        log_event(
            f"[VIDEO] retry in {VIDEO_RETRY_COOLDOWN:.0f}s"
        )

    if _video_capture_source != "lz4":
        log_event("[CAPTURE] LZ4/RAW active")
        _video_capture_source = "lz4"

    invalidate_png_publisher()

    img = capture_lz4_frame()

    if img is not None:
        cache_frame(img)

    return img


def capture_lz4_frame():
    """
    Modalità screenshot-driven.

    Esegue SINCRONAMENTE:
        ADB screencap RAW + LZ4 (fallback RAW)
        -> conversione RGBA/BGR
        -> salvataggio PNG per monitor
        -> ritorno immagine

    Quando questa funzione ritorna, img appartiene sicuramente
    allo screenshot appena acquisito.
    """
    global SCREENSHOT_ERROR_COUNT, _frame_counter

    tmp_path = SCREENSHOT_PATH + ".frame.tmp"

    try:
        perf_total_t0 = time.time() if DEBUG else None
        perf_adb_t0 = time.time() if DEBUG else None

        raw = None

        try:
            import lz4.frame

            proc = subprocess.run(
                [
                    ADB_CMD,
                    "exec-out",
                    "screencap | /data/local/tmp/lz4 -1 -c",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )

            if proc.returncode == 0 and proc.stdout:
                raw = lz4.frame.decompress(proc.stdout)

                if len(raw) < 12:
                    raise ValueError("Invalid LZ4 RAW frame")
            else:
                raise RuntimeError(
                    proc.stderr.decode("utf-8", errors="ignore")
                )

        except Exception as e:
            log_event(f"[FRAME] LZ4 failed -> RAW fallback: {e}")

            proc = subprocess.run(
                [ADB_CMD, "exec-out", "screencap"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )

            raw = proc.stdout

        if DEBUG:
            perf_adb = time.time() - perf_adb_t0

        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="ignore")

            log_event(f"[FRAME] screencap failed: {err}")
            SCREENSHOT_ERROR_COUNT += 1

            if SCREENSHOT_ERROR_COUNT >= SCREENSHOT_ERROR_MAX:
                log_event("[FRAME] troppi errori -> reset adb")
                reset_adb()
                SCREENSHOT_ERROR_COUNT = 0

            return None

        perf_decode_t0 = time.time() if DEBUG else None

        if len(raw) < 12:
            log_event("[FRAME] RAW header non valido")
            SCREENSHOT_ERROR_COUNT += 1
            return None

        width, height, pixel_format = np.frombuffer(
            raw, dtype="<u4", count=3
        ).tolist()

        header_size = len(raw) - width * height * 4

        if (
            width <= 0
            or height <= 0
            or pixel_format != 1
            or header_size not in (12, 16)
        ):
            log_event(
                f"[FRAME] RAW format invalid: "
                f"{width}x{height} format={pixel_format} "
                f"header={header_size}"
            )
            SCREENSHOT_ERROR_COUNT += 1
            return None

        rgba = np.frombuffer(
            raw, dtype=np.uint8, offset=header_size
        ).reshape(height, width, 4)

        img = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

        if DEBUG:
            perf_decode = time.time() - perf_decode_t0

        perf_file_t0 = time.time() if DEBUG else None

        ok, png = cv2.imencode(
            ".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )

        if not ok:
            log_event("[FRAME] PNG encoding failed")
            return None

        with open(tmp_path, "wb") as f:
            f.write(png.tobytes())

        with SCREENSHOT_LOCK:
            os.replace(tmp_path, SCREENSHOT_PATH)

        SCREENSHOT_ERROR_COUNT = 0

        if DEBUG:
            perf_file = time.time() - perf_file_t0

        _frame_counter += 1

        if DEBUG:
            perf_total = time.time() - perf_total_t0
            perf_mb = len(proc.stdout) / (1024 * 1024)

            log_event(
                f"[FRAME {_frame_counter:06d}] "
                f"captured {img.shape[1]}x{img.shape[0]}"
            )

            log_event(
                f"[FRAME-PERF] "
                f"adb={perf_adb:.3f}s "
                f"file={perf_file:.3f}s "
                f"decode={perf_decode:.3f}s "
                f"total={perf_total:.3f}s "
                f"bytes={perf_mb:.2f}MB"
            )

        return img

    except subprocess.TimeoutExpired:
        log_event("[FRAME] adb screencap TIMEOUT")
        SCREENSHOT_ERROR_COUNT += 1
        return None

    except Exception as exc:
        log_event(f"[FRAME] exception: {exc}")
        SCREENSHOT_ERROR_COUNT += 1
        return None

def wait_new_frame(delay=0.6):
    time.sleep(delay)
    with SCREENSHOT_LOCK:
        take_screenshot(SCREENSHOT_PATH)


def screenshot_producer(stop_evt: threading.Event) -> None:
    global SCREENSHOT_ERROR_COUNT
    tmp_path = SCREENSHOT_PATH + ".tmp"

    while not stop_evt.is_set():
        try:
            proc = subprocess.run(
                [ADB_CMD, "exec-out", "screencap", "-p"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
                check=False,
            )

            if proc.returncode != 0 or not proc.stdout:
                err = proc.stderr.decode(errors="ignore")
                print("[SCREENSHOT] screencap failed:", err)
                SCREENSHOT_ERROR_COUNT += 1
                if "error: closed" in err.lower():
                    SCREENSHOT_ERROR_COUNT = SCREENSHOT_ERROR_MAX
            else:
                SCREENSHOT_ERROR_COUNT = 0
                with open(tmp_path, "wb") as file:
                    file.write(proc.stdout)
                with SCREENSHOT_LOCK:
                    os.replace(tmp_path, SCREENSHOT_PATH)

        except subprocess.TimeoutExpired:
            print("[SCREENSHOT] adb screencap TIMEOUT – retry")
            SCREENSHOT_ERROR_COUNT += 1
        except Exception as exc:
            print("[SCREENSHOT] exception:", exc)
            SCREENSHOT_ERROR_COUNT += 1

        if SCREENSHOT_ERROR_COUNT >= SCREENSHOT_ERROR_MAX:
            print("[SCREENSHOT] troppi errori -> reset adb")
            reset_adb()
            SCREENSHOT_ERROR_COUNT = 0

        time.sleep(SCREENSHOT_ACTIVE_INTERVAL_SEC if any_workflow_active() else SCREENSHOT_IDLE_INTERVAL_SEC)

# ============================================================
# FLOW TICKS
# ============================================================

def treasure_detect_tick(stop_evt: threading.Event, img=None) -> None:
    global _last_treasure_scan_ts, _last_treasure_alert_ts, _treasure_hits

    if not is_flow_enabled("treasure"):
        return

    if stop_evt.is_set() or not TREASURE_TEMPLATES:
        return

    now_scan = time.time()
    if now_scan - _last_treasure_scan_ts < TREASURE_SCAN_INTERVAL_SEC:
        return
    _last_treasure_scan_ts = now_scan

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is None:
        return

    roi, coords = crop_roi(img, TREASURE_ROI)
    if DEBUG_SAVE_ROIS:
        cv2.imwrite(os.path.join(DEBUG_DIR, "roi_treasure.png"), roi)

    name, score, loc, hw = match_any(roi, TREASURE_TEMPLATES)
    if score >= MATCH_THRESHOLD_TREASURE:
        _treasure_hits += 1
    else:
        _treasure_hits = 0

    now = time.time()
    if _treasure_hits < CONSECUTIVE_HITS_REQUIRED_TREASURE:
        return
    if now - _last_treasure_alert_ts < MIN_SECONDS_BETWEEN_TREASURE_ALERTS:
        return

    log_event(f"[TREASURE] rilevato {name} score={score:.3f}")
    send_notification(f"🎁 Tesoro rilevato! ({name}) score={score:.2f}")

    # Read the selected mode when a new treasure is detected.
    # Never replace a TreasureFlow that is already running.
    global TREASURE_FLOW_MODE

    requested_mode = get_treasure_flow_mode()

    if requested_mode != TREASURE_FLOW_MODE:
        if requested_mode == "original":
            flows["treasure"] = TreasureFlow(log_event)
        else:
            flows["treasure"] = TreasureFlowSimplified(log_event)

        TREASURE_FLOW_MODE = requested_mode
        log_event(f"[TREASURE] mode selected -> {TREASURE_FLOW_MODE}")

    flow = flows.get("treasure")
    if flow is not None:
        flow.trigger(coords, loc, hw)
        log_event(f"[TREASURE] detected -> {TREASURE_FLOW_MODE} flow")
    else:
        log_event("[TREASURE] detected but workflow busy -> waiting")

    _last_treasure_alert_ts = now
    _treasure_hits = 0

def treasure_flow_tick(img=None) -> None:
    flow = flows.get("treasure")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        flow.step(img)

def heal_tick(heal_flow: HealFlow, img=None) -> None:
    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    if (
        is_flow_enabled("heal")
        and heal_flow.state.name == "IDLE"
        and WORKFLOW_MANAGER.can_run(Workflow.HEAL)
        and not WORKFLOW_MANAGER.is_active(Workflow.GENERIC)
        and not WORKFLOW_MANAGER.is_active(Workflow.TREASURE)
        and not WORKFLOW_MANAGER.is_active(Workflow.MINISTRY)
        and not WORKFLOW_MANAGER.is_active(Workflow.RALLY)
    ):
        roi, coords = crop_roi(img, HEAL_ICON_ROI)
        name, score, loc, hw = match_any(roi, HEAL_ICON_TEMPLATES)
        if score >= MATCH_THRESHOLD_HEAL:
            xs, ys, _, _ = coords
            mx, my = loc
            th, tw = hw
            cx = xs + mx + tw // 2
            cy = ys + my + th // 2
            heal_flow.trigger((cx, cy))
            log_event(f"[HEAL] cerotto rilevato {name} score={score:.3f} @ {cx},{cy}")

    heal_flow.step(img)

def bounty_tick(img=None) -> None:
    flow = flows.get("bounty")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    flow.step(img)

def vault_tick(img=None) -> None:

    flow = flows.get("vault")

    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        flow.step(img)


def kill_zombie_tick(img=None) -> None:
    flow = flows.get("kill_zombie")

    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        flow.step(img)


def truck_tick(img=None) -> None:
    flow = flows.get("truck")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        flow.step(img)


def troops_tick(img=None) -> None:
    flow = flows.get("troops")
    if flow is None:
        return
    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is not None:
        flow.step(img)


def xmas_tick(img=None) -> None:
    flow = flows.get("xmas")
    if flow is None:
        return
    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is not None:
        flow.step(img)


def donation_tick(img=None) -> None:
    flow = flows.get("donation")

    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    flow.step(img)

def ministry_tick(img=None) -> None:
    flow = flows.get("ministry")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    flow.step(img)

def forziere_tick(img=None) -> None:
    flow = flows.get("forziere")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    flow.step(img)

def tank_tick(img=None) -> None:
    flow = flows.get("tank")
    if flow is not None:
        flow.step(img)


def maybe_trigger_tank(img=None) -> None:
    if not ENABLE_TANK_FLOW or not is_flow_enabled("tank"):
        return

    flow = flows.get("tank")
    if flow is None or flow.state.name != "IDLE":
        return

    now = datetime.now()

    if not zombie_tank_schedule_active(now):
        return

    if _tank_already_ran_today(now):
        return

    if not WORKFLOW_MANAGER.is_idle():
        return

    if img is None or not hq_view_visible(img):
        return

    if flow.trigger():
        log_event(
            f"[TANK] weekly trigger -> "
            f"{now.strftime('%Y-%m-%d %H:%M:%S')}"
        )


def hero_tick(img=None) -> None:
    flow = flows.get("hero")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    flow.step(img)

def research_tick(img=None) -> None:
    flow = flows.get("research")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    flow.step(img)

def rally_tick(img=None) -> None:
    flow = flows.get("rally")
    if flow is None:
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    flow.step(img)
    if DEBUG_SAVE_ROIS:
        roi, _ = crop_roi(img, RALLY_TRIGGER_ROI)
        cv2.imwrite(os.path.join(DEBUG_RALLY_DIR, "trigger_roi.png"), roi)

# ============================================================
# SIMPLE EVENTS / HQ / MINISTRY HELPERS
# ============================================================

def simple_event_watcher_tick(stop_evt: threading.Event, img=None) -> bool:
    global _simple_event_templates
    global _last_fire_simple_event
    global _last_generic_fire
    global _last_multi_resource_time

    scan = _generic_scan

    def finish_scan(reason):
        global _last_generic_fire

        executed = list(scan["executed"])
        elapsed = time.monotonic() - scan["started"]

        if reason != "completed":
            log_event(
                f"[SIMPLE EVENTS] interrupted reason={reason} "
                f"duration={elapsed:.1f}s"
            )

        scan["active"] = False
        scan["events"] = []
        scan["index"] = 0
        scan["executed"] = []
        scan["wait_frame"] = None
        scan["wait_mtime"] = None

        _last_generic_fire = time.time()

        WORKFLOW_MANAGER.release(Workflow.GENERIC)


        return bool(executed)

    # --------------------------------------------------------
    # START SCAN
    # --------------------------------------------------------

    if not scan["active"]:

        if stop_evt.is_set() or not is_flow_enabled("generic"):
            return False

        if time.time() - _last_generic_fire < 1:
            return False

        if not _simple_event_templates:
            for ev_name, cfg in SIMPLE_EVENTS.items():
                templates = load_templates_from_dir(cfg["templates"])

                if templates:
                    _simple_event_templates[ev_name] = templates

            _last_fire_simple_event = {
                name: 0.0
                for name in _simple_event_templates
            }

            log_event(
                f"[SIMPLE EVENTS] templates loaded="
                f"{len(_simple_event_templates)}"
            )

        if not WORKFLOW_MANAGER.acquire(Workflow.GENERIC):
            return False

        scan["active"] = True
        scan["events"] = list(_simple_event_templates.items())
        scan["index"] = 0
        scan["executed"] = []
        scan["started"] = time.monotonic()
        scan["wait_frame"] = None
        scan["wait_mtime"] = None


    # --------------------------------------------------------
    # CONTINUE SCAN
    # --------------------------------------------------------

    try:
        if stop_evt.is_set() or not is_flow_enabled("generic"):
            return finish_scan("stopped")

        if (
            time.monotonic() - scan["started"]
            >= GENERIC_SCAN_TIMEOUT_SEC
        ):
            return finish_scan("timeout")

        # Wait for a newer screenshot after the previous TAP.
        if scan["wait_frame"] is not None:

            if ENABLE_SCREENSHOT_DRIVEN_ENGINE:
                fresh = _frame_counter > scan["wait_frame"]

            else:
                try:
                    fresh = (
                        os.stat(SCREENSHOT_PATH).st_mtime_ns
                        > scan["wait_mtime"]
                    )
                except OSError:
                    fresh = False

            if not fresh:
                if (
                    time.monotonic() - scan["wait_started"]
                    >= GENERIC_FRAME_TIMEOUT_SEC
                ):
                    return finish_scan("frame_timeout")

                return False

            scan["wait_frame"] = None
            scan["wait_mtime"] = None

        # Use the image already provided by the engine.
        if img is None:
            img = load_latest_frame(SCREENSHOT_PATH)

        if img is None:
            return False

        # ----------------------------------------------------
        # CHECK ALL REMAINING EVENTS
        # ----------------------------------------------------

        while scan["index"] < len(scan["events"]):

            if stop_evt.is_set() or not is_flow_enabled("generic"):
                return finish_scan("stopped")

            if (
                time.monotonic() - scan["started"]
                >= GENERIC_SCAN_TIMEOUT_SEC
            ):
                return finish_scan("timeout")

            ev_name, templates = scan["events"][scan["index"]]

            # Advance before processing.
            # A TAP resumes at the following event.
            scan["index"] += 1

            cfg = SIMPLE_EVENTS[ev_name]
            now = time.time()
            if now - _last_fire_simple_event[ev_name] < cfg["cooldown"]:
                continue

            roi_img, roi_coords = crop_roi(img, cfg["roi"])

            perf_t0 = time.time() if DEBUG else None

            if ev_name in ("confirm_popup", "cancel_popup"):
                name_t, score, loc, hw = match_any_fast_scaled(
                    roi_img, templates, scale=0.35
                )
            else:
                name_t, score, loc, hw = match_any(roi_img, templates)

            if DEBUG:
                perf_dur = time.time() - perf_t0
                log_event(
                    f"[SIMPLE-PERF] {ev_name:<16} "
                    f"templates={len(templates):2d} "
                    f"dur={perf_dur:.4f}s "
                    f"score={score:.3f}"
                )

            if DEBUG and ev_name == "cancel_popup" and score >= cfg["threshold"]:
                log_event(
                    f"[CANCEL-POS] template={name_t} "
                    f"score={score:.3f} "
                    f"loc={loc} "
                    f"size={hw}"
                )

            if score < cfg["threshold"]:
                continue

            if ENABLE_MULTI_RESOURCE_COLLECTION and ev_name in RESOURCE_EVENTS:
                if now - _last_multi_resource_time < MULTI_RESOURCE_BLOCK_SECONDS:
                    continue
                _last_multi_resource_time = now

            tap_mode = cfg.get("tap")
            if tap_mode == "OUTSIDE":
                cx, cy = tap_outside_popup(img)
            elif tap_mode == "center":
                cx = img.shape[1] // 2
                cy = img.shape[0] // 2
                adb_tap(cx, cy)
            elif tap_mode == "bottom_center":
                cx = img.shape[1] // 2
                cy = int(img.shape[0] * 0.95)
                adb_tap(cx, cy)
            elif tap_mode == "bottom_right":
                cx = int(img.shape[1] * 0.97)
                cy = int(img.shape[0] * 0.97)
                adb_tap(cx, cy)
            else:
                cx, cy = tap_match_in_fullscreen(roi_coords, loc, hw)

            log_event(f"[SIMPLE EVENTS] TAP event={ev_name} @ {cx},{cy}")

            if ev_name == "confirm_popup":
                h, w = img.shape[:2]
            
                x = int(w * 0.92)
                y = int(h * 0.945)
            
                time.sleep(1.0)
                adb_tap(x, y)
                time.sleep(1.0)
                adb_tap(x, y)
            
                log_event(f"[SIMPLE EVENTS] CALIBRA dopo confirm_popup @ {x},{y}")

            _last_fire_simple_event[ev_name] = time.time()
            scan["executed"].append(ev_name)

            # Wait for the next screenshot from the existing engine.
            scan["wait_frame"] = _frame_counter

            if not ENABLE_SCREENSHOT_DRIVEN_ENGINE:
                try:
                    scan["wait_mtime"] = (
                        os.stat(SCREENSHOT_PATH).st_mtime_ns
                    )
                except OSError:
                    scan["wait_mtime"] = 0

            scan["wait_started"] = time.monotonic()


            return True

        return finish_scan("completed")

    except Exception:
        if scan["active"]:
            finish_scan("error")
        raise


def _ensure_hq_lock() -> bool:
    if WORKFLOW_MANAGER.is_active(Workflow.HQ):
        return True
    return WORKFLOW_MANAGER.acquire(Workflow.HQ)


def get_destroyer_flow():
    global _destroyer_flow

    if _destroyer_flow is None:
        from workflows.destroyer_upgrade_flow import DestroyerUpgradeFlow

        _destroyer_flow = DestroyerUpgradeFlow(
            log_event,
            crop_roi,
            match_any,
            tap_match_in_fullscreen
        )

    return _destroyer_flow


def destroyer_tick(img):
    get_destroyer_flow().step(img)


def hq_upgrade_watcher_tick(stop_evt: threading.Event, img=None) -> None:
    global _hq_templates, _last_hq_action_ts

    if _hq_templates is None:
        _hq_templates = load_templates_from_dir(TEMPLATES_HQ_UPGRADE_DIR)
        if not _hq_templates:
            log_event("[HQ] Nessun template trovato. Tick disabilitato.")
            return

    if stop_evt.is_set():
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    
    if img is None:
        return

    state = _hq_upgrade_state["state"]

    if state == "IDLE":
        if not (
            is_flow_enabled("hq")
            or is_flow_enabled("destroyer")
        ):
            return

        roi, coords = crop_roi(img, HQ_BUBBLE_ROI)
        name, score, loc, hw = match_any(roi, _hq_templates)
        if score >= MATCH_THRESHOLD_HQ and name and "bubble" in name.lower():
            now = time.time()

            if now - _last_hq_action_ts < HQ_COOLDOWN_SEC:
                return

            if not WORKFLOW_MANAGER.acquire(Workflow.HQ):
                return

            _last_hq_action_ts = now
            tap_match_in_fullscreen(coords, loc, hw)
            log_event("[HQ] bubble -> chat")
            _hq_upgrade_state["state"] = "CHAT_OPENED"
            time.sleep(2)
        return

    if not _ensure_hq_lock():
        return

    if state == "CHAT_OPENED":

        if is_flow_enabled("destroyer"):
            if get_destroyer_flow().start(img, popup_only=True):
                _hq_upgrade_state["state"] = "IDLE"
                return

        roi, coords = crop_roi(img, HQ_GIFT_ROI)
        name, score, loc, hw = match_any(roi, _hq_templates)
        if (
            is_flow_enabled("hq")
            and score >= MATCH_THRESHOLD_HQ
            and name
            and "gift" in name.lower()
        ):
            tap_match_in_fullscreen(coords, loc, hw)
            log_event("[HQ] gift banner")
            _hq_upgrade_state["state"] = "GIFT_OPENED"
            time.sleep(2)
        else:
            if is_flow_enabled("destroyer"):
                if get_destroyer_flow().start(img):
                    _hq_upgrade_state["state"] = "IDLE"
                    return

            _hq_upgrade_state["state"] = "IDLE"
            WORKFLOW_MANAGER.release(Workflow.HQ)
        return

    if state == "GIFT_OPENED":

        if is_flow_enabled("destroyer"):
            if get_destroyer_flow().start(img, popup_only=True):
                _hq_upgrade_state["state"] = "IDLE"
                return

        roi, coords = crop_roi(img, HQ_OPEN_ROI)
        name, score, loc, hw = match_any(roi, _hq_templates)
        if score >= MATCH_THRESHOLD_HQ and name and "open" in name.lower():
            tap_match_in_fullscreen(coords, loc, hw)
            log_event("[HQ] OPEN")
            _hq_upgrade_state["state"] = "WAIT_CONFIRM"
            time.sleep(2)
        else:
            _hq_upgrade_state["state"] = "IDLE"
            WORKFLOW_MANAGER.release(Workflow.HQ)
        return

    if state == "WAIT_CONFIRM":
        roi, coords = crop_roi(img, HQ_CONFIRM_ROI)
        name, score, loc, hw = match_any(roi, _hq_templates)
        if score >= MATCH_THRESHOLD_HQ and name and "confirm" in name.lower():
            tap_match_in_fullscreen(coords, loc, hw)
            log_event("[HQ] CONFIRM -> DONE")
        _hq_upgrade_state["state"] = "IDLE"
        WORKFLOW_MANAGER.release(Workflow.HQ)
        time.sleep(3)

def hq_view_visible(img) -> bool:
    if not HQ_VIEW_TEMPLATES:
        return False

    roi, _ = crop_roi(img, HQ_VIEW_ROI)
    name, score, _, _ = match_any(roi, HQ_VIEW_TEMPLATES)
    if not DEBUG_EVENTS_ONLY:
        log_event(f"[HQ-VIEW] match={name} score={score:.3f}")
    return name is not None and score >= HQ_VIEW_THRESHOLD


def officer_icon_visible(img) -> bool:
    """
    Return True when any Ministry blocker icon is visible.

    Every template stored in ministry/blocker_icons automatically
    becomes a Ministry blocker. No Python change is required when
    adding new blocker icons.
    """
    if not MINISTRY_BLOCKER_TEMPLATES:
        return False

    roi_left, _ = crop_roi(img, LEFT_ICON_ROI)
    roi_top, _ = crop_roi(img, TOP_ICON_ROI)

    if DEBUG_SAVE_ROIS:
        cv2.imwrite(
            os.path.join(DEBUG_DIR, "officer_left.png"),
            roi_left
        )
        cv2.imwrite(
            os.path.join(DEBUG_DIR, "officer_top.png"),
            roi_top
        )

    left_name, left_score, _, _ = match_any(
        roi_left,
        MINISTRY_BLOCKER_TEMPLATES
    )

    top_name, top_score, _, _ = match_any(
        roi_top,
        MINISTRY_BLOCKER_TEMPLATES
    )

    if top_score > left_score:
        best_name = top_name
        best_score = top_score
        best_source = "TOP"
        best_scale = 1.0
    else:
        best_name = left_name
        best_score = left_score
        best_source = "LEFT"
        best_scale = 1.0

    visible = (
        best_name is not None
        and best_score >= MINISTRY_BLOCKER_THRESHOLD
    )

    # Log blocker only when its state changes.
    # Avoid repeating the same detection on every scan.
    global _last_ministry_blocker_name

    current_blocker = best_name if visible else None

    if current_blocker != _last_ministry_blocker_name:
        if current_blocker is not None and DEBUG:
            log_event(
                f"[MINISTRY BLOCKER] detected={best_name} "
                f"score={best_score:.3f} "
                f"source={best_source} "
                f"scale={best_scale:.2f}"
            )
        elif _last_ministry_blocker_name is not None:
            log_event(
                f"[MINISTRY BLOCKER] cleared="
                f"{_last_ministry_blocker_name}"
            )

        _last_ministry_blocker_name = current_blocker

    elif DEBUG and not DEBUG_EVENTS_ONLY:
        log_event(
            f"[MINISTRY BLOCKER] best={best_name} "
            f"score={best_score:.3f} "
            f"source={best_source}"
        )

    return visible


# ============================================================
# SCHEDULING HELPERS
# ============================================================

def any_workflow_active() -> bool:
    return any(
        WORKFLOW_MANAGER.is_active(flow)
        for flow in (
            Workflow.GENERIC,
            Workflow.DONATION,
            Workflow.XMAS,
            Workflow.TROOPS,
            Workflow.COMPLETE_RESEARCH,
            Workflow.RESEARCH,
            Workflow.RALLY,
            Workflow.MINISTRY,
            Workflow.TREASURE,
            Workflow.HEAL,
            Workflow.FORZIERE,
            Workflow.HQ,
            Workflow.DESTROYER,
            Workflow.HERO,
            Workflow.BOUNTY,
            Workflow.TRUCK,
            Workflow.KILL_ZOMBIE,
            Workflow.VAULT,
        )
    )

def no_workflow_active() -> bool:
    return not any_workflow_active()


def can_start_common(flow: Workflow) -> bool:
    return WORKFLOW_MANAGER.can_run(flow) and no_workflow_active()


def _hero_today_key(now=None):
    return hero_slot_key(now)


def _hero_already_ran_today(now=None) -> bool:

    slot = hero_slot_key(now)

    if slot is None:
        return False

    try:
        with open(HERO_LAST_RUN_PATH, "r", encoding="utf-8") as f:
            return slot in f.read().splitlines()

    except FileNotFoundError:
        return False

    except Exception as exc:
        log_event(f"[HERO] errore lettura last-run: {exc}")
        return True


def _mark_hero_completed_today() -> None:

    global HERO_ACTIVE_SLOT

    slot = HERO_ACTIVE_SLOT

    if slot is None:
        log_event("[HERO] no active slot to mark")
        return

    try:

        try:
            with open(HERO_LAST_RUN_PATH, encoding="utf-8") as f:
                slots = f.read().splitlines()
        except FileNotFoundError:
            slots = []

        if slot not in slots:
            slots.append(slot)

        tmp = HERO_LAST_RUN_PATH + ".tmp"

        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(slots[-32:]) + "\n")

        os.replace(tmp, HERO_LAST_RUN_PATH)

        log_event(f"[HERO] completed slot={slot}")

    except Exception as exc:
        log_event(f"[HERO] errore scrittura last-run: {exc}")

    finally:
        HERO_ACTIVE_SLOT = None


def _hero_in_start_window(now=None) -> bool:
    return hero_slot_key(now) is not None


def init_research_flow():
    try:
        return ResearchFlow(log_event, notify_fn=send_notification)
    except TypeError:
        flow = ResearchFlow(log_event)
        setattr(flow, "notify", send_notification)
        return flow

# ============================================================
# MAIN LOOP
# ============================================================

def load_runtime_templates() -> None:
    global HEAL_ICON_TEMPLATES, MINISTRY_BLOCKER_TEMPLATES
    global HQ_VIEW_TEMPLATES, TREASURE_TEMPLATES

    MINISTRY_BLOCKER_TEMPLATES = load_templates_from_dir(
        MINISTRY_BLOCKER_ICON_DIR
    )
    HEAL_ICON_TEMPLATES = load_templates_from_dir(TEMPLATES_HEAL_DIR)
    HQ_VIEW_TEMPLATES = load_templates_from_dir(HQ_VIEW_DIR)
    TREASURE_TEMPLATES = load_templates_from_dir(TEMPLATES_TREASURES_DIR)


def init_flows():
    flows["bounty"] = BountyFlow(log_event)
    flows["truck"] = TruckFlow(
        log_event,
        hq_visible=hq_view_visible,
    )
    flows["kill_zombie"] = KillZombieFlow(
        log_event,
        hq_visible=hq_view_visible,
    )
    flows["vault"] = VaultFlow(
        log_event,
        hq_visible=hq_view_visible,
    )
    flows["xmas"] = XmasFlow(log_event)
    flows["troops"] = TroopsFlow(log_event, hq_visible=hq_view_visible)
    flows["donation"] = DonationFlow(
        log_event,
        get_video_stream=lambda: _video_stream
    )
    flows["ministry"] = MinistryFlow(
        log_fn=log_event,
        screenshot_ctx={"path": SCREENSHOT_PATH, "lock": SCREENSHOT_LOCK, "load_image": load_latest_frame},
    )
    flows["forziere"] = ForziereFlow(log_event)
    flows["hero"] = HeroFlow(
        log_event,
        on_complete=_mark_hero_completed_today,
    )
    flows["tank"] = TankFlow(
        log_event,
        on_complete=_mark_tank_completed_today,
    )
    flows["rally"] = RallyFlow(log_event)
    if TREASURE_FLOW_MODE == "original":
        flows["treasure"] = TreasureFlow(log_event)
    else:
        flows["treasure"] = TreasureFlowSimplified(log_event)

    log_event(
        f"[TREASURE] workflow mode={TREASURE_FLOW_MODE}"
    )
    flows["research"] = init_research_flow()
    flows["complete_research"] = CompleteResearchFlow(log_event)
    return HealFlow(log_event)

def maybe_trigger_vault(img=None) -> None:

    if not is_flow_enabled("vault"):
        return

    flow = flows.get("vault")

    if flow is None or flow.state.name != "IDLE":
        return

    if not can_start_common(Workflow.VAULT):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        flow.trigger(img)


def maybe_trigger_kill_zombie(img=None) -> None:
    if not is_flow_enabled("kill_zombie"):
        return

    flow = flows.get("kill_zombie")

    if flow is None or flow.state.name != "IDLE":
        return

    if not flow._in_schedule():
        return

    if not can_start_common(Workflow.KILL_ZOMBIE):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        flow.trigger(img)


def maybe_trigger_truck(img=None) -> None:
    request = RUNTIME_DIR / "truck_run_once.request"

    force = False

    try:
        age = time.time() - request.stat().st_mtime

        if age > 120:
            request.unlink(missing_ok=True)
            log_event("[TRUCK] manual request expired")
        else:
            force = True

    except FileNotFoundError:
        pass

    if not is_flow_enabled("truck"):
        if force:
            request.unlink(missing_ok=True)
            log_event("[TRUCK] manual request cancelled: disabled")
        return

    flow = flows.get("truck")

    if flow is None or flow.state.name != "IDLE":
        return

    if not can_start_common(Workflow.TRUCK):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        started = flow.trigger(img, force=force)

        if started and force:
            request.unlink(missing_ok=True)
            log_event("[TRUCK] manual request consumed")


def maybe_trigger_bounty(img=None) -> None:
    if not is_flow_enabled("bounty"):
        return

    flow = flows.get("bounty")

    if flow is None or flow.state.name != "IDLE":
        return

    if not can_start_common(Workflow.BOUNTY):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    visible, name, score, coords, match_data = flow.is_bounty_visible(img)

    if not visible:
        return

    log_event(
        f"[BOUNTY] trigger visible "
        f"{name} score={score:.3f}"
    )

    flow.trigger()

def maybe_trigger_troops(img=None) -> None:
    if not is_flow_enabled("troops"):
        return

    flow = flows.get("troops")
    if flow is None or flow.state.name != "IDLE":
        return

    if not flow.ready or not flow._in_schedule():
        return

    if not can_start_common(Workflow.TROOPS):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is not None:
        flow.trigger(img)


def maybe_trigger_xmas() -> None:
    if not is_flow_enabled("xmas"):
        return
    flow = flows.get("xmas")
    if flow is None or not flow.ready or flow.state.name != "IDLE":
        return
    if time.time() < flow.next_allowed:
        return
    if not can_start_common(Workflow.XMAS):
        return
    flow.trigger()


def maybe_trigger_donation() -> None:
    global _last_donation_main_trigger
    if not is_flow_enabled("donation"):
        return

    flow = flows.get("donation")
    now = time.time()
    if flow is None or flow.state.name != "IDLE":
        return
    if now - _last_donation_main_trigger < DONATION_MAIN_COOLDOWN_SEC:
        return
    if now < getattr(flow, "cooldown_until", 0.0):
        return
    if not can_start_common(Workflow.DONATION):
        return

    _last_donation_main_trigger = now
    flow.trigger()


_ministry_blocker_absent_count = 0
_ministry_blocker_last_check = 0.0
MINISTRY_BLOCKER_CHECK_INTERVAL = 60


def maybe_trigger_ministry(img=None) -> None:
    global _ministry_blocker_absent_count
    global _ministry_blocker_last_check
    if not is_flow_enabled("ministry"):
        return
    flow = flows.get("ministry")
    if flow is None or flow.state.name != "IDLE":
        return
    if time.time() < getattr(flow, "cooldown_until", 0.0):
        return
    if not can_start_common(Workflow.MINISTRY):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    now = time.monotonic()

    if now - _ministry_blocker_last_check < MINISTRY_BLOCKER_CHECK_INTERVAL:
        return

    _ministry_blocker_last_check = now

    blocker_visible = officer_icon_visible(img)

    if blocker_visible:
        if _ministry_blocker_absent_count:
            log_event(
                "[MINISTRY BLOCKER] detected -> "
                "reset absence counter"
            )
        _ministry_blocker_absent_count = 0
        return

    _ministry_blocker_absent_count += 1

    log_event(
        f"[MINISTRY BLOCKER] absent "
        f"{_ministry_blocker_absent_count}/3"
    )

    if _ministry_blocker_absent_count < 3:
        return

    _ministry_blocker_absent_count = 0
    log_event("[MINISTRY BLOCKER] absence confirmed -> trigger")
    flow.trigger()


def maybe_trigger_forziere(img=None) -> None:
    if not is_flow_enabled("forziere"):
        return
    flow = flows.get("forziere")
    if flow is None or flow.state.name != "IDLE":
        return
    if not can_start_common(Workflow.FORZIERE):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    visible, _, score, _, _ = flow.is_forziere_visible(img)
    if visible:
        log_event(f"[FORZIERE-FLOW] trigger visibile score={score:.3f}")
        flow.trigger()

def maybe_trigger_hero() -> None:
    global HERO_ACTIVE_SLOT
    if not is_flow_enabled("hero"):
        return
    flow = flows.get("hero")

    if flow is None or flow.state.name != "IDLE":
        return

    now = datetime.now()

    slot = hero_slot_key(now)
    if slot is None:
        return

    # Current slot already completed.
    if _hero_already_ran_today(now):
        return

    # Deve iniziare solo quando nessun altro workflow è attivo.
    if not can_start_common(Workflow.HERO):
        return

    HERO_ACTIVE_SLOT = slot

    if flow.trigger():
        log_event(
            f"[HERO] scheduled trigger -> "
            f"{now.strftime('%Y-%m-%d %H:%M:%S')}"
        )

def maybe_trigger_complete_research(img=None) -> None:
    flow = flows.get("complete_research")

    if flow is None or flow.state.name != "IDLE":
        return

    if not can_start_common(Workflow.COMPLETE_RESEARCH):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is None:
        return

    if flow.detect_trigger(img):
        flow.trigger()


def maybe_trigger_research(img=None) -> None:
    global _last_research_main_trigger
    if not is_flow_enabled("research"):
        return

    flow = flows.get("research")

    if flow is None or flow.state.name != "IDLE":
        return

    if not can_start_common(Workflow.RESEARCH):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)

    if img is None:
        return

    # --------------------------------------------------------
    # Research parte SOLO se:
    # A) è presente la signorina
    # oppure
    # B) è presente direttamente la provetta
    # --------------------------------------------------------

    entry = flow.entry_status(img)

    if not entry["start_ok"] and not entry["lab_ok"]:
        return

    now = time.time()

    if now - _last_research_main_trigger < RESEARCH_MAIN_COOLDOWN_SEC:
        return

    _last_research_main_trigger = now

    if entry["start_ok"]:
        log_event(
            f"[RESEARCH] trigger: START/lady detected "
            f"score={entry['start_score']:.3f}"
        )
    else:
        log_event(
            f"[RESEARCH] trigger: LAB/test-tube detected "
            f"score={entry['lab_score']:.3f}"
        )

    flow.trigger()

def maybe_trigger_rally(img=None) -> None:
    if not is_flow_enabled("rally"):
        return

    flow = flows.get("rally")
    if flow is None or flow.state.name != "IDLE":
        return
    if not can_start_common(Workflow.RALLY):
        return

    if img is None:
        img = load_latest_frame(SCREENSHOT_PATH)
    if img is None:
        return

    roi, _ = crop_roi(img, RALLY_TRIGGER_ROI)
    _, score, _, _ = match_any(roi, flow.trigger_templates)
    if score >= 0.80:
        flow.trigger()

def screenshot_driven_run_active_workflow(
    stop_evt: threading.Event,
    heal_flow: HealFlow,
    img
) -> bool:
    """
    Se esiste un workflow attivo, esegue SOLO quello
    usando il frame corrente.

    Return:
        True  -> esisteva un workflow attivo
        False -> nessun workflow attivo
    """

    active = WORKFLOW_MANAGER.current()

    if active is None:
        return False

    if DEBUG:
        log_event(
            f"[FRAME {_frame_counter:06d}] "
            f"active workflow={active.name}"
        )

    if active == Workflow.GENERIC:
        timed_tick(
            "SIMPLE-EVENTS",
            simple_event_watcher_tick,
            stop_evt,
            img
        )

    elif active == Workflow.TANK:
        timed_tick("TANK", tank_tick, img)

    elif active == Workflow.TREASURE:
        timed_tick("TREASURE-FLOW", treasure_flow_tick, img)

    elif active == Workflow.HEAL:
        timed_tick("HEAL", heal_tick, heal_flow, img)

    elif active == Workflow.HQ:
        timed_tick("HQ-UPGRADE", hq_upgrade_watcher_tick, stop_evt, img)

    elif active == Workflow.DESTROYER:
        timed_tick("DESTROYER", destroyer_tick, img)

    elif active == Workflow.HERO:
        timed_tick("HERO", hero_tick, img)

    elif active == Workflow.BOUNTY:
        timed_tick("BOUNTY", bounty_tick, img)

    elif active == Workflow.VAULT:
        timed_tick("VAULT", vault_tick, img)

    elif active == Workflow.KILL_ZOMBIE:
        timed_tick("KILL-ZOMBIE", kill_zombie_tick, img)

    elif active == Workflow.TRUCK:
        timed_tick("TRUCK", truck_tick, img)

    elif active == Workflow.TROOPS:
        timed_tick("TROOPS", troops_tick, img)

    elif active == Workflow.XMAS:
        timed_tick("XMAS", xmas_tick, img)

    elif active == Workflow.DONATION:
        timed_tick("DONATION", donation_tick, img)

    elif active == Workflow.MINISTRY:
        timed_tick("MINISTRY", ministry_tick, img)

    elif active == Workflow.FORZIERE:
        timed_tick("FORZIERE", forziere_tick, img)

    elif active == Workflow.COMPLETE_RESEARCH:
        timed_tick("COMPLETE-RESEARCH", flows["complete_research"].step, img)

    elif active == Workflow.RESEARCH:
        timed_tick("RESEARCH", research_tick, img)

    elif active == Workflow.RALLY:
        timed_tick("RALLY", rally_tick, img)

    return True


# Game foreground check, cached to avoid running ADB every frame.
LASTZ_PACKAGE = "com.readygo.barrel.gp"
_GAME_CHECK_INTERVAL_SEC = 5.0
_game_check_ts = 0.0
_game_check_result = False


def lastz_game_foreground():
    global _game_check_ts, _game_check_result

    now = time.monotonic()
    if now - _game_check_ts < _GAME_CHECK_INTERVAL_SEC:
        return _game_check_result

    _game_check_ts = now

    try:
        import subprocess

        result = subprocess.run(
            ["adb", "shell", "dumpsys", "window"],
            capture_output=True,
            text=True,
            timeout=5
        )

        focus_lines = [
            line for line in result.stdout.splitlines()
            if "mCurrentFocus=" in line or "mFocusedApp=" in line
        ]

        _game_check_result = (
            result.returncode == 0
            and any(
                LASTZ_PACKAGE + "/" in line
                for line in focus_lines
            )
        )

    except (OSError, subprocess.TimeoutExpired):
        _game_check_result = False

    return _game_check_result



workers_flow = WorkersFlow(
    log_fn=log_event,
    notify_fn=send_notification,
)


def maybe_trigger_workers(img=None) -> None:
    if not is_flow_enabled("workers"):
        return

    if not can_start_common(Workflow.WORKERS):
        return

    if img is None:
        return

    workers_flow.step(img)


def workers_tick(img=None) -> None:
    if img is not None:
        workers_flow.step(img)


def run_screenshot_driven_engine(
    stop_evt: threading.Event,
    heal_flow: HealFlow
) -> None:

    log_event("[ENGINE] SCREENSHOT-DRIVEN sequential priority scheduler")

    # Independent workflows, ordered by configured priority.
    workflow_order = [
        Workflow.COMPLETE_RESEARCH,
        Workflow.TANK,
        Workflow.TREASURE,
        Workflow.HQ,
        Workflow.DESTROYER,
        Workflow.HEAL,
        Workflow.DONATION,
        Workflow.XMAS,
        Workflow.TROOPS,
        Workflow.MINISTRY,
        Workflow.FORZIERE,
        Workflow.GENERIC,
        Workflow.RESEARCH,
        Workflow.RALLY,
        Workflow.HERO,
        Workflow.BOUNTY,
        Workflow.TRUCK,
        Workflow.VAULT,
        Workflow.KILL_ZOMBIE,
        Workflow.WORKERS,
    ]

    # The cursor survives workflow acquisition and release.
    cursor = 0
    previous_active = None
    generic_after_release = False

    while not stop_evt.is_set():

        img = capture_fresh_frame()

        if not lastz_game_foreground():
            time.sleep(1.0)
            continue

        if img is None:
            time.sleep(0.5)
            continue

        active = WORKFLOW_MANAGER.current()

        # An active workflow owns the frame exclusively.
        if active is not None:
            previous_active = active
            screenshot_driven_run_active_workflow(
                stop_evt, heal_flow, img
            )
            time.sleep(SCREENSHOT_DRIVEN_DELAY_SEC)
            continue

        # Continue AFTER the workflow that just released the lock.
        if previous_active is not None:
            if previous_active in workflow_order:
                if previous_active == Workflow.GENERIC:
                    if workflow_order[cursor] == Workflow.GENERIC:
                        cursor = (cursor + 1) % len(workflow_order)
                else:
                    cursor = (
                        workflow_order.index(previous_active) + 1
                    ) % len(workflow_order)
                # GENERIC is an auxiliary pass: preserve the cursor.

            if previous_active != Workflow.GENERIC:
                log_event(
                    f"[SCHEDULER] released={previous_active.name}"
                )
            # Run GENERIC once after a completed or timed-out workflow.
            # Never schedule an extra GENERIC after GENERIC itself.
            if previous_active != Workflow.GENERIC:
                generic_after_release = True

            previous_active = None

        # Extra GENERIC pass does not advance the priority cursor.
        if generic_after_release:
            generic_after_release = False

            if can_start_common(Workflow.GENERIC):
                timed_tick(
                    "SIMPLE-EVENTS",
                    simple_event_watcher_tick,
                    stop_evt,
                    img
                )

            time.sleep(SCREENSHOT_DRIVEN_DELAY_SEC)
            continue

        # HEAL detection runs on every idle frame.
        # If it acquires the workflow lock, execute HEAL next.
        if is_flow_enabled("heal"):
            timed_tick("HEAL", heal_tick, heal_flow, img)

            if WORKFLOW_MANAGER.current() == Workflow.HEAL:
                previous_active = Workflow.HEAL
                log_event("[SCHEDULER] started=HEAL")
                time.sleep(SCREENSHOT_DRIVEN_DELAY_SEC)
                continue

        workflow = workflow_order[cursor]

        if workflow == Workflow.COMPLETE_RESEARCH:
            maybe_trigger_complete_research(img)

        elif workflow == Workflow.TANK:
            maybe_trigger_tank(img)

        elif workflow == Workflow.TREASURE:
            timed_tick(
                "TREASURE-DETECT",
                treasure_detect_tick,
                stop_evt,
                img
            )

        elif workflow == Workflow.HQ:
            timed_tick(
                "HQ-UPGRADE",
                hq_upgrade_watcher_tick,
                stop_evt,
                img
            )

        elif workflow == Workflow.DESTROYER:
            # Shared bubble detection is handled by HQ.
            pass

        elif workflow == Workflow.HEAL:
            timed_tick(
                "HEAL",
                heal_tick,
                heal_flow,
                img
            )

        elif workflow == Workflow.TROOPS:
            maybe_trigger_troops(img)

        elif workflow == Workflow.XMAS:
            maybe_trigger_xmas()

        elif workflow == Workflow.DONATION:
            maybe_trigger_donation()

        elif workflow == Workflow.MINISTRY:
            maybe_trigger_ministry(img)

        elif workflow == Workflow.FORZIERE:
            maybe_trigger_forziere(img)

        elif workflow == Workflow.GENERIC:
            if can_start_common(Workflow.GENERIC):
                timed_tick(
                    "SIMPLE-EVENTS",
                    simple_event_watcher_tick,
                    stop_evt,
                    img
                )

        elif workflow == Workflow.RESEARCH:
            maybe_trigger_research(img)

        elif workflow == Workflow.RALLY:
            maybe_trigger_rally(img)

        elif workflow == Workflow.HERO:
            maybe_trigger_hero()

        elif workflow == Workflow.VAULT:
            maybe_trigger_vault(img)

        elif workflow == Workflow.KILL_ZOMBIE:
            maybe_trigger_kill_zombie(img)

        elif workflow == Workflow.TRUCK:
            maybe_trigger_truck(img)

        elif workflow == Workflow.BOUNTY:
            maybe_trigger_bounty(img)

        elif workflow == Workflow.WORKERS:
            timed_tick('WORKERS', maybe_trigger_workers, img)

        # If a workflow acquired the lock, keep its position.
        # The next iteration will execute that workflow.
        active = WORKFLOW_MANAGER.current()

        if active is not None:
            previous_active = active
            if active != Workflow.GENERIC:
                log_event(f"[SCHEDULER] started={active.name}")
        else:
            # No trigger: move to the next independent workflow.
            cursor = (cursor + 1) % len(workflow_order)

        time.sleep(SCREENSHOT_DRIVEN_DELAY_SEC)


def main() -> None:
    print("=== Last Z Bot (sequential clean) ===")
    load_runtime_templates()

    if not check_adb_device():
        return

    # --------------------------------------------------------
    # STARTUP: elimina screenshot del run precedente
    # --------------------------------------------------------
    if os.path.exists(SCREENSHOT_PATH):
        try:
            os.remove(SCREENSHOT_PATH)
            log_event("[STARTUP] vecchio screenshot eliminato")
        except Exception as exc:
            log_event(f"[STARTUP] errore eliminazione screenshot: {exc}")

    stop_evt = threading.Event()

    if not ENABLE_SCREENSHOT_DRIVEN_ENGINE:
    
        # ========================================================
        # LEGACY ENGINE
        # ========================================================
    
        threading.Thread(
            target=screenshot_producer,
            args=(stop_evt,),
            daemon=True
        ).start()
    
        log_event("[STARTUP] LEGACY engine -> attendo primo screenshot nuovo...")
    
        while not stop_evt.is_set():
            if os.path.exists(SCREENSHOT_PATH):
                with SCREENSHOT_LOCK:
                    img = cv2.imread(
                        SCREENSHOT_PATH,
                        cv2.IMREAD_COLOR
                    )
    
                if img is not None:
                    log_event("[STARTUP] primo screenshot pronto -> avvio bot")
                    break
    
            time.sleep(0.1)
    
    else:
    
        log_event(
            "[STARTUP] SCREENSHOT-DRIVEN engine -> "
            "nessun producer asincrono"
        )

    # SOLO ORA inizializziamo i flow
    heal_flow = init_flows()

    try:
        if ENABLE_SCREENSHOT_DRIVEN_ENGINE:
            run_screenshot_driven_engine(
                stop_evt,
                heal_flow
            )
        else:
            while not stop_evt.is_set():
                timed_tick(
                    "TREASURE-DETECT",
                    treasure_detect_tick,
                    stop_evt
                )
                timed_tick(
                    "TREASURE-FLOW",
                    treasure_flow_tick
                )
    
                timed_tick(
                    "HEAL",
                    heal_tick,
                    heal_flow
                )
    
                timed_tick(
                    "HQ-UPGRADE",
                    hq_upgrade_watcher_tick,
                    stop_evt
                )
    
                if (
                    WORKFLOW_MANAGER.is_active(Workflow.GENERIC)
                    or can_start_common(Workflow.GENERIC)
                ):
                    timed_tick(
                        "SIMPLE-EVENTS",
                        simple_event_watcher_tick,
                        stop_evt
                    )

                if WORKFLOW_MANAGER.is_active(Workflow.GENERIC):
                    time.sleep(MAIN_LOOP_ACTIVE_SLEEP_SEC)
                    continue
    
                maybe_trigger_hero()
                timed_tick("HERO", hero_tick)
    
                maybe_trigger_truck()
                timed_tick("TRUCK", truck_tick)

                maybe_trigger_vault()
                timed_tick("VAULT", vault_tick)

                maybe_trigger_kill_zombie()
                timed_tick("KILL-ZOMBIE", kill_zombie_tick)

                maybe_trigger_bounty()
                timed_tick("BOUNTY", bounty_tick)
    
                maybe_trigger_donation()
                timed_tick("DONATION", donation_tick)

                maybe_trigger_xmas()
                timed_tick("XMAS", xmas_tick)

                maybe_trigger_troops()
                timed_tick("TROOPS", troops_tick)
    
                maybe_trigger_ministry()
                timed_tick("MINISTRY", ministry_tick)
    
                maybe_trigger_forziere()
                timed_tick("FORZIERE", forziere_tick)
    
                maybe_trigger_complete_research(img)
                maybe_trigger_research(img)
                timed_tick("RESEARCH", research_tick)
    
                maybe_trigger_rally()
    
                if WORKFLOW_MANAGER.is_active(Workflow.RALLY):
                    timed_tick("RALLY", rally_tick)
                    time.sleep(0.05)
                    continue
    
                time.sleep(
                    MAIN_LOOP_ACTIVE_SLEEP_SEC
                    if any_workflow_active()
                    else MAIN_LOOP_IDLE_SLEEP_SEC
                )

    except KeyboardInterrupt:
        print("\n[!] Stop richiesto.")
        stop_evt.set()

        print_perf_stats()
    
        if not ENABLE_SCREENSHOT_DRIVEN_ENGINE:
            time.sleep(1)

if __name__ == "__main__":
    import fcntl
    import sys

    lock_file = open("/tmp/lastz_treasure_watcher.lock", "w")

    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[LASTZ] ERRORE: un'altra istanza è già in esecuzione.")
        sys.exit(1)

    import signal

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        main()
    finally:
        stop_png_publisher()
        if _video_stream is not None:
            _video_stream.stop()
