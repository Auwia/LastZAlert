#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from project_paths import TEMPLATES_DIR
from core.game_calendar import game_weekday

import cv2
import numpy as np
import pytesseract
import re
import time
from datetime import datetime
from enum import Enum

from core.workflow_manager import Workflow, WORKFLOW_MANAGER
from core.flow_control import get_research_flow_mode
from core.bot_utils import load_templates, match_any, adb_tap, adb_swipe

# ============================================================
# CONFIG
# ============================================================

DEBUG = False

SCAN_RETRY_MAX = 3
SCAN_RETRY_WAIT = 2.5

THR = 0.75
THR_CATEGORY = 0.90


THR_START = 0.75
THR_LAB = 0.75

LAB_RETRY_MAX = 5
LAB_RETRY_WAIT = 1.0

THR_RECOMMENDED = 0.56
ACTION_COOLDOWN = 1.0
STALL_TIMEOUT = 40

RESEARCH_SCROLL_MAX = 5
RESEARCH_SCROLL_WAIT = 1.5
RESEARCH_SWIPE = (700, 1508, 610, 80, 713)

# ordine = priorità
RESEARCH_PRIORITIES = [
    ("field", str(TEMPLATES_DIR / "research/field.png")),
    ("army building", str(TEMPLATES_DIR / "research/army_building.png")),
]

# rilevamento nodi
NODE_MIN_W = 120
NODE_MAX_W = 260
NODE_MIN_H = 100
NODE_MAX_H = 260

# quanto può essere "irregolare" il poligono
NODE_POLY_EPSILON = 0.045

# per considerare due nodi sulla stessa riga
NODE_ROW_TOLERANCE = 80

# evita header/footer
NODE_SCAN_Y_MIN = 180
NODE_SCAN_Y_MAX = 1820

BACK = (100, 2400)

# ============================================================
# STATE
# ============================================================

class ResearchState(Enum):
    IDLE = 0
    FIND_START = 1
    TAP_LAB = 2
    TAP_CATEGORY = 3
    SCAN_NODE = 4
    START_RESEARCH = 5
    REPLENISH = 6
    HELP = 7
    REPLENISH_CONFIRM = 9
    EXIT = 8


def find_next_research_node(img, log_fn=print):

    nodes = detect_research_nodes(img)
    nodes = sort_nodes_visual(nodes)

    if DEBUG:
        log_fn(f"[RESEARCH] geometric nodes={len(nodes)}")

    for node in nodes:

        progress = read_node_progress(img, node)

        if DEBUG:
            log_fn(
                f"[RESEARCH] node "
                f"@ {node['x']},{node['y']} "
                f"status={progress}"
            )

        if progress is None:
            continue

        if progress["max"]:
            continue

        node["progress"] = progress
        return node

    return None

def sort_nodes_visual(nodes):
    """
    Ordina:
        alto -> basso
        e nella stessa riga:
        sinistra -> destra
    """

    if not nodes:
        return []

    nodes = sorted(nodes, key=lambda n: n["y"])

    rows = []

    for node in nodes:

        inserted = False

        for row in rows:
            avg_y = sum(n["y"] for n in row) / len(row)

            if abs(node["y"] - avg_y) <= NODE_ROW_TOLERANCE:
                row.append(node)
                inserted = True
                break

        if not inserted:
            rows.append([node])

    result = []

    for row in rows:
        row.sort(key=lambda n: n["x"])
        result.extend(row)

    return result

def read_node_progress(img, node):

    cx = node["x"]
    cy = node["y"]

    h_img, w_img = img.shape[:2]

    # scala rispetto alla risoluzione reale 1080x2408
    sx = w_img / 1080.0
    sy = h_img / 2408.0

    # zona stretta dove appare MAX / 6/10 / 7/10
    half_w = int(80 * sx)

    y1 = int(cy + 65 * sy)
    y2 = int(cy + 130 * sy)

    x1 = int(cx - half_w)
    x2 = int(cx + half_w)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w_img, x2)
    y2 = min(h_img, y2)

    roi = img[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(
        gray,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC
    )

    variants = [gray]

    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    variants.append(otsu)

    _, inv = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    variants.append(inv)

    texts = []

    for variant in variants:

        txt = pytesseract.image_to_string(
            variant,
            config=(
                "--psm 7 "
                "-c tessedit_char_whitelist=MAX0123456789/"
            )
        )

        txt = txt.upper()
        txt = txt.replace(" ", "")
        txt = txt.replace("\n", "")
        txt = txt.replace("\x0c", "")

        if txt:
            texts.append(txt)

    if DEBUG:
        print(
            f"[RESEARCH][OCR] "
            f"node={cx},{cy} "
            f"roi=({x1},{y1})-({x2},{y2}) "
            f"texts={texts}"
        )

    for txt in texts:

        if "MAX" in txt:
            return {
                "text": "MAX",
                "current": None,
                "total": None,
                "max": True
            }

        m = re.search(r"(\d{1,2})/(\d{1,2})", txt)

        if m:
            current = int(m.group(1))
            total = int(m.group(2))

            # evita OCR assurdi
            if total <= 0:
                continue

            if current > total:
                continue

            return {
                "text": f"{current}/{total}",
                "current": current,
                "total": total,
                "max": current >= total
            }

    return None

def detect_research_nodes(img):
    """
    Cerca forme compatibili con i nodi della research tree.

    ritorna:
        [
            {
                "x": center_x,
                "y": center_y,
                "bbox": (x, y, w, h),
                "vertices": n
            },
            ...
        ]
    """

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # evidenzia bordi
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 140)

    # chiude piccoli buchi nei contorni
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    nodes = []

    for cnt in contours:

        peri = cv2.arcLength(cnt, True)

        approx = cv2.approxPolyDP(
            cnt,
            NODE_POLY_EPSILON * peri,
            True
        )

        vertices = len(approx)

        # il nodo è fondamentalmente esagonale,
        # ma lasciamo tolleranza ai bordi grafici
        if vertices < 5 or vertices > 9:
            continue

        x, y, w, h = cv2.boundingRect(approx)

        if w < NODE_MIN_W or w > NODE_MAX_W:
            continue

        if h < NODE_MIN_H or h > NODE_MAX_H:
            continue

        if y < NODE_SCAN_Y_MIN or y > NODE_SCAN_Y_MAX:
            continue

        ratio = w / float(h)

        if ratio < 0.65 or ratio > 1.45:
            continue

        cx = x + w // 2
        cy = y + h // 2

        nodes.append({
            "x": cx,
            "y": cy,
            "bbox": (x, y, w, h),
            "vertices": vertices,
        })

    return nodes
        
# ============================================================
# FLOW
# ============================================================

class ResearchFlow:

    def __init__(self, log_fn=print, notify_fn=None):
        self.log = log_fn
        self.notify = notify_fn
        self.state = ResearchState.IDLE

        self.last_action_ts = 0
        self.last_progress_ts = 0

        self.lab_opened = False
        self.is_wednesday_mode = False
        self.research_mode = get_research_flow_mode()
        self.log(f"[RESEARCH] workflow mode={self.research_mode}")

        self.templates = {
            "start": load_templates(str(TEMPLATES_DIR / "research/start.png")),
            "lab": load_templates(str(TEMPLATES_DIR / "research/lab_icon.png")),
            "rapid": load_templates(str(TEMPLATES_DIR / "research/rapid_grow.png")),
            "recommended": load_templates(str(TEMPLATES_DIR / "research/recommended.png")) or load_templates(str(TEMPLATES_DIR / "donation/recommended.png")) or load_templates("recommended.png"),
            "research": load_templates(str(TEMPLATES_DIR / "research/research_button.png")),
            "help": load_templates(str(TEMPLATES_DIR / "research/help_button.png")),
            "replenish": load_templates(str(TEMPLATES_DIR / "research/replenish.png")),
            "confirm": load_templates(str(TEMPLATES_DIR / "research/confirm.png")),
        }

        self.research_priorities = [
            (name, load_templates(path))
            for name, path in RESEARCH_PRIORITIES
        ]

        for name, templates in self.research_priorities:
            self.log(
                f"[RESEARCH] priority={name} "
                f"templates={len(templates)}"
            )

        self.research_index = 0
        self.current_research = None

        self.scan_retry = 0
        self.lab_retry = 0
        self.category_scrolls = 0
        self.node_scrolls = 0

        self.log("[RESEARCH-FLOW] initialized")

    # ---------------------------------------------------------

    def entry_status(self, img):
        """
        Ritorna lo stato di ingresso Research.
    
        start = icona signorina
        lab   = icona provetta
        """
    
        start_name, start_score, start_loc, start_hw = match_any(
            img,
            self.templates["start"]
        )
    
        lab_name, lab_score, lab_loc, lab_hw = match_any(
            img,
            self.templates["lab"]
        )
    
        start_ok = (
            start_name is not None
            and start_score >= THR_START
        )
    
        lab_ok = (
            lab_name is not None
            and lab_score >= THR_LAB
        )
    
        if DEBUG:
            self.log(
                f"[RESEARCH][ENTRY] "
                f"start={start_score:.3f} ok={start_ok} | "
                f"lab={lab_score:.3f} ok={lab_ok}"
            )
    
        return {
            "start_ok": start_ok,
            "start_score": start_score,
            "start_loc": start_loc,
            "start_hw": start_hw,
    
            "lab_ok": lab_ok,
            "lab_score": lab_score,
            "lab_loc": lab_loc,
            "lab_hw": lab_hw,
        }

    def _is_wednesday_window(self, now=None):
        return game_weekday(now) == 2

    def _research_scroll(self, screen):
        """Scroll down without resetting the progress watchdog."""
        counter = (
            "category_scrolls"
            if screen == "category"
            else "node_scrolls"
        )

        count = getattr(self, counter)

        if count >= RESEARCH_SCROLL_MAX:
            self.log(
                f"[RESEARCH] {screen}: "
                f"scroll limit reached ({count})"
            )
            return False

        self.log(
            f"[RESEARCH] {screen}: "
            f"scroll down {count + 1}/{RESEARCH_SCROLL_MAX}"
        )

        adb_swipe(*RESEARCH_SWIPE)
        setattr(self, counter, count + 1)

        time.sleep(RESEARCH_SCROLL_WAIT)
        return True

    def _tap_recommended_category(self, img):
        """Find the recommended thumb inside the category grid."""
        name, score, loc, hw = match_any(
            img, self.templates["recommended"]
        )

        if not name or score < 0.75:
            self.log(
                f"[RESEARCH] category thumb rejected "
                f"score={score:.3f} -> scroll"
            )
            return False

        x = loc[0] + hw[1] // 2
        y = loc[1] + hw[0] // 2

        # Ignore matches outside the category grid.
        if not (100 <= x <= 800 and 420 <= y <= 1900):
            self.log(
                f"[RESEARCH] category thumb outside grid "
                f"score={score:.3f} @ ({x},{y}) -> scroll"
            )
            return False

        self.log(
            f"[RESEARCH] recommended category "
            f"score={score:.3f} tap=({x},{y})"
        )

        adb_tap(x, y)
        return True

    def _tap_recommended(self, img, log_msg):
        name, score, loc, hw = match_any(img, self.templates["recommended"])

        if name and score >= THR_RECOMMENDED:
            # il template matcha il pollice a sinistra:
            # tap spostato verso destra sulla tile
            tap_offset_x = int(hw[1] * 0.75)
            adb_tap(loc[0] + tap_offset_x, loc[1] + hw[0] // 2)
            self.log(log_msg)
            return True

        return False

    def _do_exit(self):

        if self.lab_opened:
            adb_tap(*BACK)
            time.sleep(0.5)
            adb_tap(*BACK)

        self.lab_opened = False
        self.is_wednesday_mode = False

        if DEBUG:
            self.log("[RESEARCH] exit")

        self.state = ResearchState.IDLE
        WORKFLOW_MANAGER.release(Workflow.RESEARCH)
        self._mark()

    def _cooldown_ok(self):
        return (time.time() - self.last_action_ts) >= ACTION_COOLDOWN

    def _mark(self):
        now = time.time()
        self.last_action_ts = now
        self.last_progress_ts = now

    # ---------------------------------------------------------

    def trigger(self):

        if self.state != ResearchState.IDLE:
            return

        if not WORKFLOW_MANAGER.acquire(Workflow.RESEARCH):
            return

        self.is_wednesday_mode = True
        self.state = ResearchState.FIND_START
        self.last_progress_ts = time.time()
        self._mark()

    # ---------------------------------------------------------

    def step(self, img):
        if DEBUG:
            self.log(f"[RESEARCH] step state={self.state}")

        if self.state == ResearchState.IDLE:
            return

        if not self._cooldown_ok():
            return

        if (time.time() - self.last_progress_ts) > STALL_TIMEOUT:
            elapsed = time.time() - self.last_progress_ts

            self.log(
                f"[RESEARCH] STALL TIMEOUT "
                f"state={self.state.name} "
                f"elapsed={elapsed:.1f}s "
                f"limit={STALL_TIMEOUT}s -> release"
            )

            self._do_exit()
            return

        # -----------------------------------------------------
        # START
        # -----------------------------------------------------

        if self.state == ResearchState.FIND_START:
        
            entry = self.entry_status(img)
        
            # ========================================================
            # CASO A
            # Signorina presente
            # ========================================================
        
            if entry["start_ok"]:
        
                loc = entry["start_loc"]
                hw = entry["start_hw"]
        
                adb_tap(
                    loc[0] + hw[1] // 2,
                    loc[1] + hw[0] // 2
                )
        
                self.log(
                    f"[RESEARCH] start/lady tapped "
                    f"score={entry['start_score']:.3f}"
                )
        
                if self.notify:
                    self.notify(
                        "🔬 Ricerca completata / laboratorio libero rilevato!"
                    )
        
                self.lab_retry = 0
        
                # adesso aspettiamo che compaia la provetta
                self.state = ResearchState.TAP_LAB
                self._mark()
                return
        
        
            # ========================================================
            # CASO B
            # Signorina non presente, ma provetta già presente
            # ========================================================
        
            if entry["lab_ok"]:
        
                loc = entry["lab_loc"]
                hw = entry["lab_hw"]
        
                adb_tap(
                    loc[0] + hw[1] // 2,
                    loc[1] + hw[0] // 2
                )
        
                self.log(
                    f"[RESEARCH] lab/test-tube tapped directly "
                    f"score={entry['lab_score']:.3f}"
                )
        
                if self.notify:
                    self.notify(
                        "🔬 Laboratorio libero rilevato!"
                    )
        
                # ORA siamo davvero entrati nel Lab
                self.lab_opened = True
        
                self.research_index = 0
                self.scan_retry = 0
                self.category_scrolls = 0
                self.node_scrolls = 0
        
                time.sleep(2)
        
                self.state = ResearchState.TAP_CATEGORY
                self._mark()
                return
        
        
            # In teoria il MAIN non dovrebbe mai farci arrivare qui.
            self.log(
                "[RESEARCH] entry icons disappeared -> exit"
            )
        
            self._do_exit()
            return

        # -----------------------------------------------------

        if self.state == ResearchState.TAP_LAB:
        
            name, score, loc, hw = match_any(
                img,
                self.templates["lab"]
            )
        
            if DEBUG:
                self.log(
                    f"[RESEARCH] waiting lab/test-tube "
                    f"score={score:.3f} "
                    f"retry={self.lab_retry}/{LAB_RETRY_MAX}"
                )
        
            if name and score >= THR_LAB:
        
                adb_tap(
                    loc[0] + hw[1] // 2,
                    loc[1] + hw[0] // 2
                )
        
                self.log(
                    f"[RESEARCH] lab tapped score={score:.3f}"
                )
        
                # siamo davvero entrati nel Lab
                self.lab_opened = True
        
                self.lab_retry = 0
                self.research_index = 0
                self.scan_retry = 0
                self.category_scrolls = 0
                self.node_scrolls = 0
        
                time.sleep(2)
        
                self.state = ResearchState.TAP_CATEGORY
                self._mark()
                return
        
        
            # provetta non ancora comparsa
            self.lab_retry += 1
        
            if self.lab_retry < LAB_RETRY_MAX:
        
                self.log(
                    f"[RESEARCH] lab not visible yet -> "
                    f"retry {self.lab_retry}/{LAB_RETRY_MAX}"
                )
        
                time.sleep(LAB_RETRY_WAIT)
        
                self._mark()
                return
        
        
            self.log(
                f"[RESEARCH] lab not found after "
                f"{LAB_RETRY_MAX} attempts -> exit"
            )
        
            self.lab_retry = 0
            self._do_exit()
            return

        # -----------------------------------------------------

        if self.state == ResearchState.TAP_CATEGORY:

            # Recommended: find the thumb on the category screen.
            if self.research_mode == "recommended":

                if self._tap_recommended_category(img):
                    self.current_research = "recommended"
                    self.scan_retry = 0
                    self.node_scrolls = 0

                    self.log(
                        "[RESEARCH] recommended category tapped"
                    )

                    time.sleep(4)
                    self.state = ResearchState.SCAN_NODE
                    self._mark()
                    return

                if self._research_scroll("category"):
                    return

                self.log(
                    "[RESEARCH] recommended category not found -> exit"
                )
                self._do_exit()
                return

            # Image scan: preserve template-based priorities.
            # Check every priority on the current visible screen.
            from core.flow_control import get_research_priority

            preferred = get_research_priority()

            ordered_priorities = sorted(
                self.research_priorities,
                key=lambda item: item[0] != preferred
            )

            for research_name, templates in ordered_priorities:

                name, score, loc, hw = match_any(img, templates)

                if DEBUG:
                    self.log(
                        f"[RESEARCH] category check "
                        f"{research_name} score={score:.3f}"
                    )

                if name and score >= THR_CATEGORY:
                    adb_tap(
                        loc[0] + hw[1] // 2,
                        loc[1] + hw[0] // 2
                    )

                    self.current_research = research_name
                    self.scan_retry = 0
                    self.node_scrolls = 0

                    self.log(
                        f"[RESEARCH] category opened: {research_name}"
                    )

                    time.sleep(4)
                    self.state = ResearchState.SCAN_NODE
                    self._mark()
                    return

            if self._research_scroll("category"):
                return

            self.log(
                "[RESEARCH] no category found after scrolling -> exit"
            )
            self._do_exit()
            return

        # -----------------------------------------------------
        # SCAN TECH
        # -----------------------------------------------------

        if self.state == ResearchState.SCAN_NODE:
        
            if self.research_mode == "recommended":
                if self._tap_recommended(
                    img,
                    "[RESEARCH] recommended node tapped"
                ):
                    self.state = ResearchState.START_RESEARCH
                    self._mark()
                else:
                    if not self._research_scroll("node"):
                        self.log(
                            "[RESEARCH] recommended node not found -> exit"
                        )
                        self._do_exit()
                return
        
            node = find_next_research_node(
                img,
                self.log
            )
        
            if node:
        
                p = node["progress"]
        
                self.log(
                    f"[RESEARCH] next node "
                    f"{self.current_research}: "
                    f"{p['text']} "
                    f"@ {node['x']},{node['y']}"
                )
        
                adb_tap(
                    node["x"],
                    node["y"]
                )
        
                self.log("[RESEARCH] node tapped -> waiting popup")
                time.sleep(3.0)
        
                self.state = ResearchState.START_RESEARCH
                self._mark()
                return
        
            # No node found: scan the next visible section.
            if self._research_scroll("node"):
                return

            # Scrolling exhausted: use the existing retry/fallback.
            self.scan_retry += 1
        
            if self.scan_retry < SCAN_RETRY_MAX:
        
                self.log(
                    f"[RESEARCH] {self.current_research}: "
                    f"no node detected -> retry "
                    f"{self.scan_retry}/{SCAN_RETRY_MAX}"
                )
        
                time.sleep(SCAN_RETRY_WAIT)
        
                self._mark()
                return
        
            # dopo N tentativi: passa alla categoria successiva
            self.log(
                f"[RESEARCH] {self.current_research}: "
                f"no available node after {SCAN_RETRY_MAX} scans"
            )
        
            adb_tap(*BACK)
            time.sleep(2)
        
            self.research_index += 1
            self.current_research = None
            self.scan_retry = 0
        
            self.category_scrolls = 0
            self.node_scrolls = 0
            self.state = ResearchState.TAP_CATEGORY
            self._mark()
            return

        # -----------------------------------------------------

        if self.state == ResearchState.START_RESEARCH:

            name, score, loc, hw = match_any(img, self.templates["research"])

            if DEBUG:
                self.log(
                    f"[RESEARCH] research button "
                    f"name={name} score={score:.3f}"
                )

            if name and score >= THR:

                adb_tap(loc[0] + hw[1]//2, loc[1] + hw[0]//2)
                self.log("[RESEARCH] research started")

                if self.notify:
                    self.notify("🔬 Laboratorio libero: nuova ricerca avviata!")

                time.sleep(2)

                self.state = ResearchState.REPLENISH
                self._mark()
                return

            # No progress: keep the stall timer running.
            return

        # -----------------------------------------------------

        if self.state == ResearchState.REPLENISH:

            name_r, score_r, loc_r, hw_r = match_any(
                img, self.templates["replenish"]
            )

            if name_r and score_r >= THR:
                adb_tap(
                    loc_r[0] + hw_r[1] // 2,
                    loc_r[1] + hw_r[0] // 2
                )
                self.log(
                    f"[RESEARCH] replenish all tapped "
                    f"score={score_r:.3f}"
                )
                self.state = ResearchState.REPLENISH_CONFIRM
                self._mark()
                return

            # Replenishment is optional. Allow the popup time to appear.
            if time.time() - self.last_progress_ts < 8:
                return

            self.log("[RESEARCH] no replenish popup -> HELP")
            self.state = ResearchState.HELP
            self._mark()
            return

        # -----------------------------------------------------
        if self.state == ResearchState.REPLENISH_CONFIRM:

            name_c, score_c, loc_c, hw_c = match_any(
                img, self.templates["confirm"]
            )

            if name_c and score_c >= THR:
                adb_tap(
                    loc_c[0] + hw_c[1] // 2,
                    loc_c[1] + hw_c[0] // 2
                )
                self.log(
                    f"[RESEARCH] replenish confirmed "
                    f"score={score_c:.3f}"
                )
                # Resources are now available.
                # Retry the Research button after replenishment.
                self.state = ResearchState.START_RESEARCH
                self._mark()
                return

            # Wait for the confirmation popup; the global stall
            # watchdog handles unexpected or missing dialogs.
            return

        # -----------------------------------------------------
        if self.state == ResearchState.HELP:

            name, score, loc, hw = match_any(img, self.templates["help"])

            if name and score >= THR:
                adb_tap(loc[0] + hw[1]//2, loc[1] + hw[0]//2)
                self.log("[RESEARCH] alliance help sent")
                self.state = ResearchState.EXIT
                self._mark()
            return

        # -----------------------------------------------------

        if self.state == ResearchState.EXIT:

            if self.lab_opened:
                adb_tap(*BACK)
                time.sleep(0.5)
                adb_tap(*BACK)

            self.lab_opened = False
            self.is_wednesday_mode = False

            self.log("[RESEARCH] exit")

            self.state = ResearchState.IDLE
            WORKFLOW_MANAGER.release(Workflow.RESEARCH)
            self._mark()
