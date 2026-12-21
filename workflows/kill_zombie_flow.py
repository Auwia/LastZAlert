#!/usr/bin/env python3

from project_paths import CONFIG_DIR, RUNTIME_DIR
from project_paths import TEMPLATES_DIR
from project_paths import PROJECT_ROOT
import cv2
import re
import json
import time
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

from core.workflow_manager import Workflow, WORKFLOW_MANAGER

from core.game_calendar import (
    game_day_key,
    zombie_tank_schedule_active,
)


BASE_DIR = PROJECT_ROOT
TEMPL_DIR = TEMPLATES_DIR / "kill_zombie"

SETTINGS_FILE = CONFIG_DIR / "kill_zombie_settings.json"
PROGRESS_FILE = RUNTIME_DIR / "kill_zombie_progress.txt"


THR = 0.90
THR_SEARCH = 0.85
THR_CAR_SLEEP = 0.84

ACTION_DELAY = 1.5
STATE_TIMEOUT = 35
ERROR_COOLDOWN = 300
NO_CARS_COOLDOWN = 60
PENDING_TIMEOUT = 120

ROI_CAR_SLEEP = (0.82, 1.0, 0.38, 0.65)

ROI_LEVEL = (0.64, 0.87, 0.85, 0.885)
ROI_CLAIMS = (0.24, 0.65, 0.265, 0.295)
ROI_TARGET_TITLE = (0.22, 0.65, 0.15, 0.185)


class ZombieState(Enum):
    IDLE = auto()
    TAP_WORLD = auto()
    TAP_SEARCH = auto()
    SELECT_MONSTER = auto()
    SET_LEVEL = auto()
    READ_CLAIMS = auto()
    TAP_MARCH = auto()
    FUEL_USE_ITEM = auto()
    FUEL_REFILL = auto()
    FUEL_USE = auto()
    FUEL_VERIFY = auto()
    VERIFY_MARCH = auto()
    BACK_TO_HQ = auto()


class KillZombieFlow:

    def __init__(self, log_fn=print, hq_visible=None):

        self.log = log_fn
        self.hq_visible = hq_visible

        self.state = ZombieState.IDLE
        self.next_allowed = 0
        self.ready_at = 0
        self.state_since = 0

        self.templates = {}

        for name in (
            "map",
            "search",
            "car_sleep",
            "zombie_search",
            "zombie_target",
            "zombie_march",
            "zombie_fuel_replenish",
            "zombie_use_item",
            "zombie_refill",
            "zombie_use"
        ):
            self.templates[name] = load_templates(
                str(TEMPL_DIR / f"{name}.png")
            )

        self.templates["headquarters"] = []

        for path in TEMPL_DIR.glob("headquarters*.png"):
            self.templates["headquarters"].extend(
                load_templates(str(path))
            )

        self.enabled = all(self.templates.values())

        self.log(
            f"[KILL-ZOMBIE] initialized "
            f"templates_ok={self.enabled}"
        )

    def _in_schedule(self):
        return zombie_tank_schedule_active()

    def _load_settings(self):

        cfg = json.loads(SETTINGS_FILE.read_text())

        self.monster = str(cfg["monster"]).lower()
        self.level = int(cfg["level"])
        self.limit = int(cfg["daily_limit"])
        self.retry = int(cfg["retry_seconds"])

        if not re.fullmatch(r"[a-z0-9_]+", self.monster):
            raise ValueError("invalid monster")

        if self.level < 1 or self.limit < 1 or self.retry < 1:
            raise ValueError("invalid zombie settings")

        if getattr(self, "loaded_monster", None) != self.monster:

            self.templates["monster"] = load_templates(
                str(TEMPL_DIR / f"{self.monster}.png")
            )

            self.loaded_monster = self.monster

        if not self.templates["monster"]:
            raise ValueError("monster template missing")

    def _load_progress(self):

        today = game_day_key()

        if PROGRESS_FILE.exists():

            data = json.loads(PROGRESS_FILE.read_text())

            if data["date"] == today:
                return data

        return {
            "date": today,
            "monster": self.monster,
            "level": self.level,
            "confirmed": 0,
            "pending": [],
            "limit": self.limit,
        }

    def _save_progress(self):

        tmp = PROGRESS_FILE.with_suffix(".tmp")

        tmp.write_text(
            json.dumps(self.progress, indent=4) + "\n"
        )

        tmp.replace(PROGRESS_FILE)

        self.log(
            f"[KILL-ZOMBIE] progress "
            f"{self.progress['confirmed']}/{self.limit} "
            f"pending={len(self.progress['pending'])}"
        )

    def _set_state(self, state, delay=ACTION_DELAY):

        self.state = state
        self.state_since = time.monotonic()
        self.ready_at = self.state_since + delay

        self.log(f"[KILL-ZOMBIE] state={state.name}")

    def _match(self, img, name, roi=None, threshold=THR):

        roi = roi or (0.0, 1.0, 0.0, 1.0)

        cropped, offset = crop_roi(img, roi)

        match, score, loc, hw = match_any(
            cropped,
            self.templates[name]
        )

        if not match or score < threshold:
            return None, score

        return (
            offset[0] + loc[0] + hw[1] // 2,
            offset[1] + loc[1] + hw[0] // 2
        ), score

    def _tap(self, img, name, roi=None, threshold=THR):

        pos, score = self._match(
            img, name, roi, threshold
        )

        if pos is None:
            return False

        adb_tap(*pos)

        self.log(
            f"[KILL-ZOMBIE] tap {name} "
            f"score={score:.3f} @{pos}"
        )

        return True

    def _ocr(self, img, roi):

        cropped, _ = crop_roi(img, roi)

        gray = cv2.cvtColor(
            cropped, cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray, None, fx=3, fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        try:
            return pytesseract.image_to_string(
                gray,
                config="--psm 7",
                timeout=3
            ).strip()
        except RuntimeError:
            return ""

    def _read_level(self, img):

        raw = self._ocr(img, ROI_LEVEL)

        match = re.search(r"(\d+)", raw)

        return int(match.group(1)) if match else None

    def _read_claims(self, img):

        raw = self._ocr(img, ROI_CLAIMS)

        match = re.search(
            r"(\d+)\s*/\s*(\d+)",
            raw
        )

        if not match:
            return None

        if "claim" not in raw.lower():
            return None

        count, maximum = map(int, match.groups())

        if count > maximum or maximum < 1:
            return None

        return count, maximum

    def _has_free_car(self, img):
        from PIL import Image, ImageOps
        import pytesseract
        import re

        roi, _ = crop_roi(
            img, (0.87, 0.95, 0.475, 0.50)
        )

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        image = Image.fromarray(gray)

        image = image.resize(
            (image.width * 4, image.height * 4),
            Image.Resampling.BICUBIC
        )

        image = image.point(
            lambda p: 0 if p > 180 else 255
        )

        image = ImageOps.expand(
            image, border=20, fill=255
        )

        try:
            raw = pytesseract.image_to_string(
                image,
                config="--psm 7 -c tessedit_char_whitelist=0123456789/",
                timeout=3
            ).strip()
        except RuntimeError as exc:
            self.log(f"[KILL-ZOMBIE] car OCR error: {exc}")
            return False

        value = re.sub(r"\\s+", "", raw)
        match = re.fullmatch(r"([0-3])/3", value)

        if not match:
            self.log(
                f"[KILL-ZOMBIE] car count OCR unclear: {raw!r}"
            )
            return False

        used = int(match.group(1))
        free = 3 - used

        self.log(
            f"[KILL-ZOMBIE] cars used={used}/3 free={free}"
        )

        return free > 0

    def _remaining(self):

        return max(
            0,
            self.limit
            - self.progress["confirmed"]
            - len(self.progress["pending"])
        )

    def _update_claims(self, img, count, maximum):

        old = self.progress["confirmed"]

        if count < old:
            raise ValueError(
                f"claims decreased: {old} -> {count}"
            )

        self.limit = min(self.limit, maximum)

        pending = self.progress["pending"]

        completed = count - old

        if completed > 0:
            pending = pending[min(completed, len(pending)):]

        # Remove expired pending marches.
        now = time.time()
        valid_pending = []

        for mission in pending:
            age = now - mission["timestamp"]

            if age >= PENDING_TIMEOUT:
                self.log(
                    f"[KILL-ZOMBIE] pending expired "
                    f"age={age:.0f}s -> release reservation"
                )
            else:
                valid_pending.append(mission)

        pending = valid_pending

        self.progress.update({
            "confirmed": count,
            "pending": pending,
            "monster": self.monster,
            "level": self.level,
            "limit": self.limit,
        })

        self._save_progress()

    def _exit(self, reason, cooldown):

        self.log(f"[KILL-ZOMBIE] exit: {reason}")

        self.exit_cooldown = cooldown
        self.exit_actions = 0

        self._set_state(ZombieState.BACK_TO_HQ, 0)

    def _finish(self):

        self.next_allowed = (
            time.monotonic() + self.exit_cooldown
        )

        self.state = ZombieState.IDLE

        WORKFLOW_MANAGER.release(
            Workflow.KILL_ZOMBIE
        )

        self.log("[KILL-ZOMBIE] completed -> IDLE")

    def trigger(self, img):

        if not self.enabled:
            return False

        if self.state != ZombieState.IDLE:
            return False

        if not self._in_schedule():
            return False

        if time.monotonic() < self.next_allowed:
            return False

        try:

            self._load_settings()
            self.progress = self._load_progress()

        except Exception as exc:

            self.log(f"[KILL-ZOMBIE] settings error: {exc}")

            self.next_allowed = (
                time.monotonic() + ERROR_COOLDOWN
            )

            return False

        if self.progress["confirmed"] >= self.limit:
            return False

        if self.hq_visible is None or not self.hq_visible(img):
            return False

        if not WORKFLOW_MANAGER.acquire(
            Workflow.KILL_ZOMBIE
        ):
            return False

        self.log(
            f"[KILL-ZOMBIE] trigger "
            f"monster={self.monster} level={self.level} "
            f"game_day={game_day_key()}"
        )

        self._set_state(ZombieState.TAP_WORLD, 0)

        return True

    def step(self, img):

        if self.state == ZombieState.IDLE:
            return

        if not WORKFLOW_MANAGER.is_active(
            Workflow.KILL_ZOMBIE
        ):
            self.state = ZombieState.IDLE
            return

        try:
            self._step(img)

        except Exception as exc:

            self.log(f"[KILL-ZOMBIE] error: {exc}")

            if self.state == ZombieState.BACK_TO_HQ:
                self._finish()
            else:
                self._exit("unexpected error", ERROR_COOLDOWN)

    def _step(self, img):

        now = time.monotonic()

        if now < self.ready_at:
            return

        if now - self.state_since > STATE_TIMEOUT:

            try:
                debug_dir = BASE_DIR / "debug" / "kill_zombie"
                debug_dir.mkdir(parents=True, exist_ok=True)

                timestamp = time.strftime("%Y%m%d_%H%M%S")

                screenshot = debug_dir / (
                    f"{timestamp}_{self.state.name}_timeout.png"
                )

                if cv2.imwrite(str(screenshot), img):
                    self.log(
                        f"[KILL-ZOMBIE][DEBUG] saved: {screenshot}"
                    )
                else:
                    self.log("[KILL-ZOMBIE][DEBUG] save failed")

            except Exception as exc:
                self.log(f"[KILL-ZOMBIE][DEBUG] error: {exc}")

            self.log(
                f"[KILL-ZOMBIE][TIMEOUT] "
                f"state={self.state.name}"
            )

            if self.state == ZombieState.BACK_TO_HQ:
                self._finish()
            else:
                self._exit("state timeout", ERROR_COOLDOWN)

            return

        if self.state != ZombieState.BACK_TO_HQ:

            if not self._in_schedule():
                self._exit("outside schedule", self.retry)
                return

            if self.progress["date"] != game_day_key():
                self._exit("game day changed", self.retry)
                return

        if self.state == ZombieState.TAP_WORLD:

            if self._tap(img, "map"):
                self._set_state(ZombieState.TAP_SEARCH)

            return

        if self.state == ZombieState.TAP_SEARCH:

            if self._tap(
                img,
                "search",
                (0.0, 0.22, 0.70, 0.92),
                THR_SEARCH
            ):
                self._set_state(ZombieState.SELECT_MONSTER)

            return

        if self.state == ZombieState.SELECT_MONSTER:

            if self._tap(
                img,
                "monster",
                (0.0, 1.0, 0.60, 0.75)
            ):

                self.slider_tried = False
                self.last_level = None

                self._set_state(ZombieState.SET_LEVEL)

            return

        if self.state == ZombieState.SET_LEVEL:

            current = self._read_level(img)

            if current is None:

                self.ready_at = now + 0.8
                return

            self.log(
                f"[KILL-ZOMBIE] level={current} "
                f"wanted={self.level}"
            )

            if current == self.level:

                if self._tap(
                    img,
                    "zombie_search",
                    (0.20, 0.80, 0.90, 1.0)
                ):
                    self.claim_candidate = None
                    self._set_state(ZombieState.READ_CLAIMS)

                return

            if current != self.last_level:

                self.state_since = now
                self.last_level = current

            h, w = img.shape[:2]

            if current < self.level and not self.slider_tried:

                adb_tap(int(w * 0.75), int(h * 0.898))
                self.slider_tried = True

            elif current < self.level:

                adb_tap(int(w * 0.82), int(h * 0.898))

            else:

                adb_tap(int(w * 0.177), int(h * 0.898))

            self.ready_at = now + 1.0

            return

        if self.state == ZombieState.READ_CLAIMS:

            target, _ = self._match(
                img,
                "zombie_target",
                (0.30, 0.70, 0.65, 0.80)
            )

            if target is None:
                return

            title = self._ocr(img, ROI_TARGET_TITLE)

            title_normalized = re.sub(
                r"[^a-z0-9]", "", title.lower()
            )

            monster_normalized = re.sub(
                r"[^a-z0-9]", "", self.monster
            )

            if (
                f"lv{self.level}" not in title_normalized
                or monster_normalized not in title_normalized
            ):
                self.ready_at = now + 0.8
                return

            claims = self._read_claims(img)

            if claims is None:

                self.ready_at = now + 0.8
                return

            if self.claim_candidate != claims:

                self.claim_candidate = claims
                self.ready_at = now + 0.8

                return

            count, maximum = claims

            self._update_claims(img, count, maximum)

            if count >= self.limit:

                self._exit("daily limit reached", self.retry)
                return

            if self._remaining() <= 0:

                self._exit("waiting for pending kills", self.retry)
                return

            if not self._has_free_car(img):

                self._exit("no free cars", NO_CARS_COOLDOWN)
                return

            adb_tap(*target)

            self.log("[KILL-ZOMBIE] team up: free car detected")

            self._set_state(ZombieState.TAP_MARCH)

            return

        if self.state == ZombieState.TAP_MARCH:

            if self._remaining() <= 0:

                self._exit("daily reservations full", self.retry)
                return

            march, score = self._match(
                img,
                "zombie_march",
                (0.15, 0.70, 0.65, 0.76)
            )

            if march is None:

                if self._tap(
                    img,
                    "zombie_fuel_replenish",
                    (0.15, 0.70, 0.65, 0.76)
                ):
                    self._set_state(ZombieState.FUEL_USE_ITEM)

                return

            # Reserve before tapping to survive a restart or crash.
            self.progress["pending"].append({
                "timestamp": time.time(),
            })

            self._save_progress()

            adb_tap(*march)

            self.log(
                f"[KILL-ZOMBIE] MARCH "
                f"score={score:.3f}"
            )

            self._set_state(ZombieState.VERIFY_MARCH, 2)

            return

        if self.state == ZombieState.FUEL_USE_ITEM:

            if self._tap(
                img,
                "zombie_use_item",
                (0.65, 0.95, 0.57, 0.65)
            ):
                self._set_state(ZombieState.FUEL_REFILL)

            return

        if self.state == ZombieState.FUEL_REFILL:

            if self._tap(
                img,
                "zombie_refill",
                (0.65, 0.90, 0.50, 0.58)
            ):
                self._set_state(ZombieState.FUEL_USE)

            return

        if self.state == ZombieState.FUEL_USE:

            if self._tap(
                img,
                "zombie_use",
                (0.20, 0.80, 0.56, 0.65)
            ):
                self._set_state(ZombieState.FUEL_VERIFY)

            return

        if self.state == ZombieState.FUEL_VERIFY:

            march, score = self._match(
                img,
                "zombie_march",
                (0.15, 0.70, 0.65, 0.76)
            )

            if march is not None:

                self.log(
                    f"[KILL-ZOMBIE] fuel restored "
                    f"march_score={score:.3f}"
                )

                self._set_state(ZombieState.TAP_MARCH, 0)

            return

        if self.state == ZombieState.VERIFY_MARCH:

            march, _ = self._match(
                img,
                "zombie_march",
                (0.15, 0.70, 0.65, 0.76)
            )

            if march is not None:
                return

            search, _ = self._match(
                img,
                "search",
                (0.0, 0.22, 0.70, 0.92),
                THR_SEARCH
            )

            if search is None:
                return

            self.log("[KILL-ZOMBIE] march started")

            if self._remaining() <= 0:

                self._exit("waiting for pending kills", self.retry)
                return

            if not self._has_free_car(img):

                self._exit("all available cars dispatched", self.retry)
                return

            self._set_state(ZombieState.TAP_SEARCH)

            return

        if self.state == ZombieState.BACK_TO_HQ:

            if self.hq_visible(img):

                self._finish()
                return

            if self.exit_actions >= 3:
                return

            if not self._tap(
                img,
                "headquarters",
                (0.70, 1.0, 0.89, 1.0)
            ):
                adb_keyevent(4)

            self.exit_actions += 1
            self.ready_at = now + ACTION_DELAY
