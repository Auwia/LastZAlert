#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from project_paths import TEMPLATES_DIR
from project_paths import PROJECT_ROOT
import time
from pathlib import Path

import cv2
import pytesseract

from core.bot_utils import adb_tap
from core.workflow_manager import WORKFLOW_MANAGER, Workflow


BASE_DIR = PROJECT_ROOT
TEMPL_DIR = TEMPLATES_DIR / "destroyer_upgrade"

STATE_TIMEOUT = 8.0
ACTION_DELAY = 1.5

ROI_RECTANGLE = (0.17, 0.85, 0.20, 0.91)
ROI_GIFT = (0.85, 1.0, 0.76, 0.91)
ROI_OPEN = (0.30, 0.70, 0.45, 0.80)
ROI_POPUP_TEXT = (0.12, 0.88, 0.47, 0.57)
ROI_RESULT_TEXT = (0.20, 0.80, 0.15, 0.23)
ROI_CHAT_TITLE = (0.0, 0.20, 0.025, 0.08)

THR_RECTANGLE = 0.75
THR_GIFT = 0.90
THR_OPEN = 0.90


class DestroyerUpgradeFlow:

    def __init__(self, log_fn, crop_fn, match_fn, tap_fn):
        self.log = log_fn
        self.crop = crop_fn
        self.match = match_fn
        self.tap = tap_fn

        self.state = "IDLE"
        self.state_since = 0
        self.ready_at = 0

        self.gift_clicked = False
        self.rectangle_clicked = False
        self.back_clicked = False

        self.templates = {}

        for name in ("destroyer_reward", "destroyer_gift", "open"):
            path = TEMPL_DIR / f"{name}.png"
            image = cv2.imread(str(path))

            self.templates[name] = (
                [(path.name, image)] if image is not None else []
            )

        self.enabled = all(self.templates.values())

        self.log(
            f"[DESTROYER] initialized templates_ok={self.enabled}"
        )

    def _set_state(self, state):
        self.state = state
        self.state_since = time.monotonic()
        self.ready_at = self.state_since + ACTION_DELAY

        self.log(f"[DESTROYER] state={state}")

    def _find(self, img, template, roi, threshold):
        if not self.templates[template]:
            return None

        region, coords = self.crop(img, roi)

        name, score, loc, hw = self.match(
            region, self.templates[template]
        )

        if name and score >= threshold:
            self.log(
                f"[DESTROYER] {template} score={score:.3f}"
            )
            return coords, loc, hw

        return None

    def _ocr(self, img, roi):
        region, _ = self.crop(img, roi)
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        gray = cv2.resize(
            gray, None, fx=2, fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        try:
            return pytesseract.image_to_string(
                gray, config="--psm 11", timeout=3
            ).lower()
        except RuntimeError:
            return ""

    def _open_button(self, img):
        return self._find(
            img, "open", ROI_OPEN, THR_OPEN
        )

    def _destroyer_popup(self, img):
        return "destroyer" in self._ocr(
            img, ROI_POPUP_TEXT
        )

    def _result_visible(self, img):
        text = self._ocr(img, ROI_RESULT_TEXT)

        return "destroyer" in text and "packet" in text

    def _debug_timeout(self, img):
        try:
            folder = BASE_DIR / "debug" / "destroyer_upgrade"
            folder.mkdir(parents=True, exist_ok=True)

            timestamp = time.strftime("%Y%m%d_%H%M%S")

            path = folder / (
                f"{timestamp}_{self.state}_timeout.png"
            )

            cv2.imwrite(str(path), img)
            self.log(f"[DESTROYER] debug={path}")

        except Exception as exc:
            self.log(f"[DESTROYER] debug error: {exc}")

    def start(self, img, popup_only=False):
        if not self.enabled or self.state != "IDLE":
            return False

        direct_open = (
            self._open_button(img) is not None
            and self._destroyer_popup(img)
        )

        if not direct_open:
            if popup_only:
                return False

            rectangle = self._find(
                img, "destroyer_reward",
                ROI_RECTANGLE, THR_RECTANGLE
            )

            gift = self._find(
                img, "destroyer_gift",
                ROI_GIFT, THR_GIFT
            )

            if not rectangle and not gift:
                return False

        if not WORKFLOW_MANAGER.transfer(
            Workflow.HQ, Workflow.DESTROYER
        ):
            return False

        self.gift_clicked = False
        self.rectangle_clicked = False
        self.back_clicked = False

        self._set_state("FIND_RECTANGLE")
        return True

    def _finish(self, reason):
        self.log(f"[DESTROYER] exit: {reason}")
        self.state = "IDLE"

        WORKFLOW_MANAGER.release(Workflow.DESTROYER)

    def step(self, img):
        if self.state == "IDLE" or img is None:
            return

        now = time.monotonic()

        if now < self.ready_at:
            return

        if now - self.state_since > STATE_TIMEOUT:
            self._debug_timeout(img)
            self._finish("state timeout")
            return

        if self.state == "FIND_RECTANGLE":

            # Direct popup, if already opened.
            button = self._open_button(img)

            if button and self._destroyer_popup(img):
                self.tap(*button)
                self._set_state("WAIT_REWARD")
                return

            # First priority: visible gift rectangle.
            rectangle = self._find(
                img, "destroyer_reward",
                ROI_RECTANGLE, THR_RECTANGLE
            )

            if rectangle and not self.rectangle_clicked:
                self.tap(*rectangle)
                self.rectangle_clicked = True
                self._set_state("WAIT_OPEN")
                return

            # Alternative: red packet shortcut.
            if not self.gift_clicked:
                gift = self._find(
                    img, "destroyer_gift",
                    ROI_GIFT, THR_GIFT
                )

                if gift:
                    self.tap(*gift)
                    self.gift_clicked = True
                    self._set_state("FIND_RECTANGLE")
                    return

            return

        if self.state == "WAIT_OPEN":

            button = self._open_button(img)

            if button and self._destroyer_popup(img):
                self.tap(*button)
                self._set_state("WAIT_REWARD")
                return

            if self._result_visible(img):
                self._finish("reward already consumed")

            return

        if self.state == "WAIT_REWARD":

            if self._result_visible(img):
                self.log("[DESTROYER] reward received")

                h, w = img.shape[:2]

                # Tap outside the red packet popup.
                adb_tap(int(w * 0.02), int(h * 0.55))

                self._set_state("BACK_TO_HQ")

            return

        if self.state == "BACK_TO_HQ":

            if not self.back_clicked:
                chat = self._ocr(img, ROI_CHAT_TITLE)

                if "chat" in chat and not self._result_visible(img):
                    h, w = img.shape[:2]

                    adb_tap(int(w * 0.08), int(h * 0.955))
                    self.back_clicked = True

                    self.ready_at = now + ACTION_DELAY

                return

            self._finish("completed")
