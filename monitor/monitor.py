#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.hero_settings import read_hero_upgrades, write_hero_upgrades
from config.donation_settings import (
    read_donation_settings,
    write_donation_settings,
)

from project_paths import RUNTIME_DIR
from project_paths import TEMPLATES_DIR
from core.flow_control import (
    FLOW_NAMES,
    MINISTRY_NAMES,
    get_all_flow_states,
    get_all_ministry_states,
    is_flow_enabled,
    is_ministry_enabled,
    set_flow_enabled,
    set_ministry_enabled,
    get_all_rally_monster_states,
    set_rally_monster_enabled,
    RALLY_MONSTERS_DIR,
    get_treasure_flow_mode,
    is_treasure_record_enabled,
    set_treasure_record_enabled,
    set_treasure_flow_mode,
    get_research_flow_mode,
    set_research_flow_mode,
    get_research_priority,
    set_research_priority,
)

# =========================
# CONFIG
# =========================

HOST = "0.0.0.0"
PORT = 8000

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "debug" / "screen_treasure.png"
ICON_TEMPLATE_PATH = TEMPLATES_DIR / "boot" / "boot_icon.png"
HEAL_BATCH_PATH = RUNTIME_DIR / "heal_batch.txt"

# Modalità controllo:
#   "adb"     -> Android / emulatore
#   "xdotool" -> Linux desktop X11
CONTROL_MODE = "adb"

# ---- ADB MODE ----
ADB_PATH = "adb"
ADB_SERIAL = None        # es: "emulator-5554" oppure None
ADB_BACK_KEYCODE = "4"   # KEYCODE_BACK
ADB_HOME_KEYCODE = "3"   # KEYCODE_HOME
ADB_BACK_COUNT = 3
ADB_BACK_DELAY = 0.35
ADB_CONFIRM_DELAY = 0.70

# coordinate dalla tua immagine
ADB_OK_X = 313
ADB_OK_Y = 1455

# match icona Last Z
ADB_TAP_MATCH_THRESHOLD = 0.80
ADB_SCREENSHOT_TIMEOUT = 15
ADB_ICON_SCALE_MIN = 4.45
ADB_ICON_SCALE_MAX = 4.75
ADB_ICON_SCALE_STEPS = 7

# Bottone CALIBRA: doppio tap basso-destra
ADB_CALIBRA_X_RATIO = 0.92
ADB_CALIBRA_Y_RATIO = 0.945
ADB_CALIBRA_SLEEP = 1.0

# ---- XDO MODE ----
GAME_WINDOW_NAME = ""    # opzionale; es: "BlueStacks" o nome finestra gioco
XDO_BACK_KEY = "Escape"  # cambia se nel tuo caso il "back" è un altro tasto
# XDO_OK_X = ...
# XDO_OK_Y = ...

ACTION_LOCK = threading.Lock()
CLIENT_GONE_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)

HTML = """<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LastZAlert Monitor</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #090c10;
      --panel: #11161d;
      --panel2: #171d25;
      --border: #29313c;
      --text: #e8edf2;
      --muted: #8995a3;
      --green: #38d67a;
      --red: #ef5350;
      --blue: #4ea1ff;
      --yellow: #ffd54f;
    }

    * {
      box-sizing: border-box;
    }

    html, body {
      margin: 0;
      min-height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: Arial, Helvetica, sans-serif;
    }

    body {
      min-height: 100vh;
    }

    .wrap {
      width: 100%;
      min-height: 100vh;
      display: grid;
      grid-template-columns: 290px minmax(0, 1fr);
      grid-template-rows: auto minmax(0, 1fr) auto;
    }

    .console-header {
      grid-column: 1 / -1;
      height: 58px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      padding: 0 18px;
      background: #0d1117;
      border-bottom: 1px solid var(--border);
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }

    .brand-mark {
      width: 11px;
      height: 11px;
      border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 12px rgba(56, 214, 122, .75);
      flex: 0 0 auto;
    }

    .brand-title {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 1.2px;
      white-space: nowrap;
    }

    .brand-subtitle {
      margin-top: 2px;
      color: var(--muted);
      font-size: 10px;
      letter-spacing: 1.5px;
      text-transform: uppercase;
    }

    .status {
      max-width: 55vw;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      color: var(--muted);
      font-size: 13px;
      text-align: right;
    }

    .status.ok {
      color: var(--green);
    }

    .status.err {
      color: #ff8585;
    }

    .sidebar {
      grid-column: 1;
      grid-row: 2;
      min-height: 0;
      overflow-y: auto;
      padding: 14px;
      background: var(--panel);
      border-right: 1px solid var(--border);
    }

    .section {
      margin-bottom: 16px;
    }

    .section-title {
      margin: 0 0 8px;
      color: var(--muted);
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 1.7px;
      text-transform: uppercase;
    }

    .toolbar {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 7px;
    }

    button,
    input {
      font: inherit;
    }

    button {
      min-height: 38px;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: var(--panel2);
      color: var(--text);
      cursor: pointer;
      transition:
        background .15s ease,
        border-color .15s ease,
        transform .05s ease;
    }

    button:hover {
      background: #202833;
      border-color: #3b4654;
    }

    button:active {
      transform: translateY(1px);
    }

    button:disabled {
      opacity: .55;
      cursor: wait;
    }

    button.primary {
      border-color: #2864a8;
      background: #17375c;
    }

    button.primary:hover {
      background: #204a78;
    }

    button.danger {
      border-color: #743334;
      background: #451f20;
    }

    button.danger:hover {
      background: #5b2829;
    }

    #allWorkflowsBtn {
      min-height: 48px;
      font-size: 14px;
      font-weight: 800;
      letter-spacing: .7px;
      border-color: #29975b;
      background: #17613a;
    }

    #allWorkflowsBtn:hover {
      filter: brightness(1.15);
    }

    #allWorkflowsBtn.master-off {
      border-color: #743334;
      background: #451f20;
    }

    #allWorkflowsBtn.master-partial {
      border-color: #8a6d24;
      background: #554516;
    }

    #touchControlBtn {
      grid-column: 1 / -1;
    }

    .flow-list {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .flow-switch {
      min-height: 37px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: var(--panel2);
      cursor: pointer;
      user-select: none;
    }

    .flow-switch:hover {
      background: #1d252e;
    }

    .flow-switch span {
      font-size: 12px;
      font-weight: 600;
      letter-spacing: .35px;
    }

    .flow-switch input {
      appearance: none;
      -webkit-appearance: none;
      width: 34px;
      height: 18px;
      margin: 0;
      padding: 0;
      position: relative;
      flex: 0 0 auto;
      border: 1px solid #4a5563;
      border-radius: 20px;
      background: #2a3038;
      cursor: pointer;
      transition: .18s ease;
    }

    .flow-switch input::after {
      content: "";
      position: absolute;
      top: 2px;
      left: 2px;
      width: 12px;
      height: 12px;
      border-radius: 50%;
      background: #9ba5b0;
      transition: .18s ease;
    }

    .flow-switch input:checked {
      border-color: #29975b;
      background: #17613a;
    }

    .flow-switch input:checked::after {
      left: 18px;
      background: #66ee9c;
    }

    .rally-monster-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin: 8px 0 12px 12px;
      padding-left: 10px;
      border-left: 2px solid #374151;
    }

    .rally-monster-card {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 7px;
      padding: 8px;
      background: #17212b;
      border: 2px solid #374151;
      border-radius: 9px;
      cursor: pointer;
      min-width: 0;
    }

    .rally-monster-card img {
      width: 100%;
      height: 85px;
      object-fit: contain;
    }

    .rally-monster-card input {
      width: 20px;
      height: 20px;
      accent-color: #38d67a;
    }

    .rally-monster-card.enabled {
      border-color: #38d67a;
    }

    .rally-monster-card.disabled {
      opacity: 0.4;
    }

    .ministry-group {
      margin: 2px 0 3px 14px;
      padding: 5px 0 2px 9px;
      border-left: 2px solid #303b47;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .ministry-group .flow-switch {
      min-height: 32px;
      background: #121820;
      border-color: #242d37;
    }

    .ministry-group .flow-switch span {
      color: #b8c2cc;
      font-size: 11px;
      font-weight: 500;
    }

    .heal-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 72px 48px;
      gap: 5px;
      margin-bottom: 5px;
    }

    .heal-row .flow-switch {
      min-width: 0;
    }

    #healBatchInput {
      width: 100%;
      min-width: 0;
      height: 37px;
      padding: 6px 7px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: #0e1319;
      color: var(--text);
      text-align: center;
    }

    #healBatchBtn {
      min-height: 37px;
      padding: 5px;
      font-size: 11px;
    }

    .main-panel {
      grid-column: 2;
      grid-row: 2;
      min-width: 0;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: auto;
      padding: 14px;
      background:
        radial-gradient(circle at center, #141a21 0, #0b0e12 70%);
    }

    .screen-wrap {
      position: relative;
      display: inline-block;
      max-width: 100%;
      max-height: calc(100vh - 112px);
      line-height: 0;
    }

    #screen {
      display: block;
      max-width: 100%;
      max-height: calc(100vh - 112px);
      width: auto;
      height: auto;
      object-fit: contain;
      border: 1px solid #303945;
      border-radius: 6px;
      background: #000;
      box-shadow: 0 12px 40px rgba(0, 0, 0, .45);
      -webkit-user-drag: none;
      user-select: none;
    }

    #screen.touch-enabled {
      cursor: crosshair;
      touch-action: none;
      outline: 2px solid var(--green);
      outline-offset: 2px;
    }

    .touch-marker {
      position: absolute;
      width: 22px;
      height: 22px;
      border: 3px solid var(--yellow);
      border-radius: 50%;
      transform: translate(-50%, -50%);
      pointer-events: none;
      opacity: 0;
      transition: opacity .15s ease;
      box-sizing: border-box;
      z-index: 10;
    }

    .touch-marker.show {
      opacity: 1;
    }

    .console-footer {
      grid-column: 1 / -1;
      grid-row: 3;
      min-height: 40px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 15px;
      padding: 7px 16px;
      background: #0d1117;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 11px;
    }

    .footer-left,
    .footer-right {
      display: flex;
      align-items: center;
      gap: 14px;
      min-width: 0;
    }

    .footer-item {
      white-space: nowrap;
    }

    .touch-state {
      color: #c5ced8;
    }

    .small {
      color: var(--muted);
      font-size: 11px;
    }

    .touch-exit-btn {
      display: none;
      position: fixed;
      left: 12px;
      bottom: calc(env(safe-area-inset-bottom, 0px) + 12px);
      z-index: 99999;
      background: #b42318;
      color: #fff;
      border: 2px solid #ff6b6b;
      border-radius: 10px;
      padding: 14px 18px;
      font-size: 15px;
      font-weight: 800;
      box-shadow: 0 8px 24px rgba(0,0,0,.55);
    }

    .touch-exit-btn.show {
      display: block;
    }

    @media (max-width: 800px) {
      .wrap {
        display: flex;
        min-height: 100vh;
        flex-direction: column;
      }

      .console-header {
        width: 100%;
        height: auto;
        min-height: 52px;
        padding: 9px 12px;
      }

      .brand-subtitle {
        display: none;
      }

      .status {
        max-width: 48vw;
        font-size: 11px;
      }

      .sidebar {
        width: 100%;
        overflow: visible;
        padding: 10px;
        border-right: 0;
        border-bottom: 1px solid var(--border);
      }

      .toolbar {
        grid-template-columns: repeat(3, 1fr);
      }

      #touchControlBtn {
        grid-column: auto;
      }

      .flow-list {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }

      .ministry-group {
        grid-column: 1 / -1;
        margin-left: 8px;
      }

      .main-panel {
        width: 100%;
        overflow: visible;
        padding: 8px;
      }

      .screen-wrap,
      #screen {
        max-height: calc(100dvh - 135px);
        max-width: 100%;
      }

      .console-footer {
        width: 100%;
        flex-wrap: wrap;
      }

      .footer-right {
        display: none;
      }
    }

    @media (max-width: 480px) {
      .toolbar {
        grid-template-columns: 1fr 1fr;
      }

      .flow-list {
        grid-template-columns: 1fr;
      }

      .heal-row {
        grid-template-columns: minmax(0, 1fr) 70px 46px;
      }

      .brand-title {
        font-size: 13px;
      }
    }
  </style>
</head>
<body>
  <button id="touchExitBtn" class="touch-exit-btn" onclick="forceTouchOff()">
    TOUCH OFF
  </button>

  <div class="wrap">

    <header class="console-header">
      <div class="brand">
        <div class="brand-mark"></div>
        <div>
          <div class="brand-title">LASTZALERT CONTROL CONSOLE</div>
          <div class="brand-subtitle">Android automation monitor</div>
        </div>
      </div>

      <div class="status" id="status">Connessione…</div>
    </header>

    <aside class="sidebar">

      <section class="section">
        <div class="section-title">Game control</div>

        <div class="toolbar">
          <button class="primary" id="tapIconBtn" onclick="tapLastZIcon()">▶ START</button>
          <button class="danger" id="closeBtn" onclick="closeGame()">■ CLOSE</button>

          <button id="homeBtn" onclick="androidHome()">⌂ HOME</button>
          <button id="backBtn" onclick="androidBack()">← BACK</button>

          <button id="calibraBtn" onclick="calibra()">◎ CALIBRATE</button>

          <button
            id="allWorkflowsBtn"
            class="master-workflows"
            onclick="toggleAllWorkflows()"
          >⚡ ALL WF: ON</button>

          <button id="touchControlBtn" onclick="toggleTouchControl()">📱 CONTROLLO TOUCH: OFF</button>
          <label class="flow-switch" style="grid-column:1 / -1">
            <span>TOUCH GRAB (touch fisico)</span>
            <input id="touchGrabSwitch" type="checkbox" onchange="changeTouchGrab(this.checked)">
          </label>
        </div>
      </section>

      <section class="section">
        <div class="section-title">Workflows</div>

        <div class="flow-list">

          <label class="flow-switch">
            <span>TREASURE</span>
            <input id="treasureSwitch" type="checkbox"
                   onchange="confirmFlowChange('treasure', this)">
          </label>

          <div class="flow-switch">
            <label for="treasureModeSelect">🚁 Treasure mode</label>
            <select
              id="treasureModeSelect"
              onchange="setTreasureMode(this.value)"
              style="max-width:150px;padding:7px;
                     background:#1d252e;color:white;
                     border:1px solid #555;border-radius:6px"
            >
              <option value="simplified">Simplified</option>
              <option value="original">Original</option>
            </select>
          </div>

          <label class="flow-switch">
            <span>🎥 Record Treasure Video</span>
            <input id="treasureRecordSwitch"
                   type="checkbox"
                   onchange="setTreasureRecord(this.checked)">
          </label>

          <label class="flow-switch">
            <span>HQ</span>
            <input id="hqSwitch" type="checkbox"
                   onchange="confirmFlowChange('hq', this)">
          </label>

          <label class="flow-switch">
            <span>DESTROYER</span>
            <input id="destroyerSwitch" type="checkbox"
                   onchange="confirmFlowChange('destroyer', this)">
          </label>



          <div class="heal-row">
            <label class="flow-switch">
              <span>HEAL</span>
              <input id="healSwitch" type="checkbox"
                     onchange="confirmFlowChange('heal', this)">
            </label>

            <input id="healBatchInput"
                   type="number"
                   min="1"
                   step="1"
                   placeholder="Batch">

            <button id="healBatchBtn"
                    onclick="setHealBatch()">SET</button>
          </div>

          <label class="flow-switch">
            <span>VAULT</span>
            <input id="vaultSwitch" type="checkbox"
                   onchange="confirmFlowChange('vault', this)">
          </label>

          <label class="flow-switch">
            <span>KILL ZOMBIE</span>
            <input id="killZombieSwitch" type="checkbox"
                   onchange="confirmFlowChange('kill_zombie', this)">
          </label>

          <label class="flow-switch">
            <span>TRUCK</span>
            <input id="truckSwitch" type="checkbox"
                   onchange="confirmFlowChange('truck', this)">
          </label>

          <button id="truckRunOnceBtn"
                  onclick="runTruckOnce()"
                  style="grid-column:1 / -1">
            ▶ RUN TRUCK NOW
          </button>

          <label class="flow-switch">
            <span>TROOPS</span>
            <input id="troopsSwitch" type="checkbox"
                   onchange="confirmFlowChange('troops', this)">
          </label>

          <label class="flow-switch">
            <span>XMAS</span>
            <input id="xmasSwitch" type="checkbox"
                   onchange="confirmFlowChange('xmas', this)">
          </label>

          <label class="flow-switch">
            <span>DONATION</span>
            <input id="donationSwitch" type="checkbox"
                   onchange="confirmFlowChange('donation', this)">
          </label>

          <div style="padding:8px">
            <label>
              Yellow taps
              <input id="donationYellowTaps"
                     type="number" min="0" max="20" step="1"
                     value="2" style="width:65px"
                     oninput="donationSettingsDirty = true">
            </label>

            <label>
              Interval (s)
              <input id="donationYellowInterval"
                     type="number" min="0.1" max="6" step="0.1"
                     value="2" style="width:65px"
                     oninput="donationSettingsDirty = true">
            </label>

            <button id="donationSettingsBtn"
                    onclick="saveDonationSettings()">
              Save
            </button>
          </div>


          <label class="flow-switch">
            <span>MINISTRY</span>
            <input id="ministrySwitch" type="checkbox"
                   onchange="confirmFlowChange('ministry', this)">
          </label>

          <div class="ministry-group">
            <label class="flow-switch">
              <span>CONSTRUCTION</span>
              <input id="ministryConstructionSwitch"
                     type="checkbox"
                     onchange="setMinistryEnabled('construction', this.checked)">
            </label>

            <label class="flow-switch">
              <span>AGRICULTURE</span>
              <input id="ministryAgricultureSwitch"
                     type="checkbox"
                     onchange="setMinistryEnabled('agriculture', this.checked)">
            </label>

            <label class="flow-switch">
              <span>SCIENCE</span>
              <input id="ministryScienceSwitch"
                     type="checkbox"
                     onchange="setMinistryEnabled('science', this.checked)">
            </label>
          </div>

          <label class="flow-switch">
            <span>FORZIERE</span>
            <input id="forziereSwitch" type="checkbox"
                   onchange="confirmFlowChange('forziere', this)">
          </label>

          <label class="flow-switch">
            <span>RESEARCH</span>
            <input id="researchSwitch" type="checkbox"
                   onchange="confirmFlowChange('research', this)">
          </label>
          <div class="flow-switch">
            <label for="researchModeSelect">🔬 Research mode</label>
            <select
              id="researchModeSelect"
              onchange="setResearchMode(this.value)"
              style="max-width:150px;padding:7px;
                     background:#1d252e;color:white;
                     border:1px solid #555;border-radius:6px"
            >
              <option value="recommended">👍 Recommended</option>
              <option value="image_scan">🔍 Image Scan</option>
            </select>
          </div>

          <div class="flow-switch"
               id="researchPriorityRow"
               style="display:none">
            <label for="researchPrioritySelect">
              Research first priority
            </label>

            <select
              id="researchPrioritySelect"
              onchange="setResearchPriority(this.value)"
              style="max-width:210px;padding:7px;
                     background:#1d252e;color:white;
                     border:1px solid #555;border-radius:6px"
            >
              <option value="field">
                Field → Army Building
              </option>
              <option value="army building">
                Army Building → Field
              </option>
            </select>
          </div>



          <label class="flow-switch">
            <span>RALLY</span>
            <input id="rallySwitch" type="checkbox"
                   onchange="setFlowEnabled('rally', this.checked)">
          </label>

          <div id="rallyMonsterGrid" class="rally-monster-grid"></div>

          <label class="flow-switch">
            <span>TANK</span>
            <input id="tankSwitch" type="checkbox"
                   onchange="confirmFlowChange('tank', this)">
          </label>

          <label class="flow-switch">
            <span>HERO</span>
            <input id="heroSwitch" type="checkbox"
                   onchange="setFlowEnabled('hero', this.checked)">
          </label>

          <div class="heal-row">
            <label>
              Hero upgrades:
              <input id="heroUpgradesInput"
                     type="number"
                     min="1"
                     max="20"
                     step="1"
                     value="1"
                     style="width:65px"
                     oninput="heroUpgradesDirty = true">
            </label>
            <button id="heroUpgradesBtn"
                    onclick="saveHeroUpgrades()">SET</button>
          </div>


          <label class="flow-switch">
            <span>BOUNTY</span>
            <input id="bountySwitch" type="checkbox"
                   onchange="confirmFlowChange('bounty', this)">
          </label>

          <label class="flow-switch">
            <span>GENERIC</span>
            <input id="genericSwitch" type="checkbox"
                   onchange="confirmFlowChange('generic', this)">
          </label>

        </div>
      </section>

    </aside>

    <main class="main-panel">
      <div class="screen-wrap" id="screenWrap">
        <img
          id="screen"
          src="/image?v=init"
          alt="screen_treasure.png"
          draggable="false"
        />
        <div id="touchMarker" class="touch-marker"></div>
      </div>
    </main>

    <footer class="console-footer">
      <div class="footer-left">
        <span class="touch-state" id="touchHelp">Controllo touch disattivato</span>
        <span class="footer-item">Mode: <strong id="modeLabel"></strong></span>
      </div>

      <div class="footer-right">
        <span class="footer-item">debug/screen_treasure.png</span>
        <span class="footer-item">boot/boot_icon.png</span>
        <span class="footer-item">heal_batch.txt</span>
      </div>
    </footer>

  </div>

  <script>
    const img = document.getElementById("screen");
    const statusEl = document.getElementById("status");
    const closeBtn = document.getElementById("closeBtn");
    const tapIconBtn = document.getElementById("tapIconBtn");
    const calibraBtn = document.getElementById("calibraBtn");
    const allWorkflowsBtn = document.getElementById("allWorkflowsBtn");
    const backBtn = document.getElementById("backBtn");
    const homeBtn = document.getElementById("homeBtn");
    const healBatchInput = document.getElementById("healBatchInput");
    const healBatchBtn = document.getElementById("healBatchBtn");
    const modeLabel = document.getElementById("modeLabel");
    const touchControlBtn = document.getElementById("touchControlBtn");
    const touchGrabSwitch = document.getElementById("touchGrabSwitch");
    const screenWrap = document.getElementById("screenWrap");
    const touchMarker = document.getElementById("touchMarker");
    const touchHelp = document.getElementById("touchHelp");
    const touchExitBtn = document.getElementById("touchExitBtn");
    const flowSwitches = {
      treasure: document.getElementById("treasureSwitch"),
      hq: document.getElementById("hqSwitch"),
      destroyer: document.getElementById("destroyerSwitch"),
      heal: document.getElementById("healSwitch"),
      donation: document.getElementById("donationSwitch"),
      xmas: document.getElementById("xmasSwitch"),
      troops: document.getElementById("troopsSwitch"),
      truck: document.getElementById("truckSwitch"),
      kill_zombie: document.getElementById("killZombieSwitch"),
      vault: document.getElementById("vaultSwitch"),
      ministry: document.getElementById("ministrySwitch"),
      forziere: document.getElementById("forziereSwitch"),
      generic: document.getElementById("genericSwitch"),
      research: document.getElementById("researchSwitch"),
      rally: document.getElementById("rallySwitch"),
      hero: document.getElementById("heroSwitch"),
      tank: document.getElementById("tankSwitch"),
      bounty: document.getElementById("bountySwitch")
    };

    const ministrySwitches = {
      construction: document.getElementById("ministryConstructionSwitch"),
      science: document.getElementById("ministryScienceSwitch"),
      agriculture: document.getElementById("ministryAgricultureSwitch")
    };

    const rallyMonsterGrid =
      document.getElementById("rallyMonsterGrid");

    function updateRallyMonsterVisibility() {
      rallyMonsterGrid.style.display =
        flowSwitches.rally.checked ? "grid" : "none";
    }

    function renderRallyMonsters(monsters) {
      rallyMonsterGrid.replaceChildren();

      for (const [name, enabled] of Object.entries(monsters || {})) {
        const card = document.createElement("label");
        card.className =
          "rally-monster-card " + (enabled ? "enabled" : "disabled");
        card.title = name;

        const picture = document.createElement("img");
        picture.src =
          "/rally-monster-image?name=" + encodeURIComponent(name);
        picture.alt = name;
        picture.loading = "lazy";

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.checked = enabled;
        checkbox.setAttribute("aria-label", name);

        checkbox.addEventListener("change", async () => {
          const requested = checkbox.checked;
          checkbox.disabled = true;

          try {
            const response = await fetch(
              "/action/set-rally-monster-enabled",
              {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({
                  monster: name,
                  enabled: requested
                })
              }
            );

            const result = await response.json();

            if (!response.ok || !result.ok) {
              throw new Error(result.error || "Save failed");
            }

            checkbox.checked = result.enabled;
            card.className =
              "rally-monster-card " +
              (result.enabled ? "enabled" : "disabled");

            setStatus(
              "RALLY " + name + " " +
              (result.enabled ? "ON" : "OFF"),
              "ok"
            );

          } catch (error) {
            checkbox.checked = !requested;
            setStatus("RALLY: " + error.message, "err");
          } finally {
            checkbox.disabled = false;
          }
        });

        card.append(picture, checkbox);
        rallyMonsterGrid.appendChild(card);
      }

      updateRallyMonsterVisibility();
    }

    function updateAllWorkflowsButton() {
      const switches = [
        ...Object.values(flowSwitches),
        ...Object.values(ministrySwitches)
      ].filter(Boolean);

      const enabledCount =
        switches.filter(sw => sw.checked).length;

      const allEnabled =
        switches.length > 0 &&
        enabledCount === switches.length;

      const allDisabled =
        enabledCount === 0;

      allWorkflowsBtn.classList.remove(
        "master-off",
        "master-partial"
      );

      if (allEnabled) {
        allWorkflowsBtn.textContent = "⚡ ALL WF: ON";
        allWorkflowsBtn.title =
          "Click to disable all workflows";

      } else if (allDisabled) {
        allWorkflowsBtn.textContent = "⚡ ALL WF: OFF";
        allWorkflowsBtn.classList.add("master-off");
        allWorkflowsBtn.title =
          "Click to restore previous workflow configuration";

      } else {
        allWorkflowsBtn.textContent =
          "⚡ ALL WF: " +
          enabledCount +
          "/" +
          switches.length;

        allWorkflowsBtn.classList.add(
          "master-partial"
        );

        allWorkflowsBtn.title =
          "Click to disable all workflows";
      }
    }


    async function toggleAllWorkflows() {
      const storageKey = "lastz_workflows_before_pause";

      const flows = Object.entries(flowSwitches)
        .filter(([name, sw]) => sw);

      const ministries = Object.entries(ministrySwitches)
        .filter(([name, sw]) => sw);

      const allDisabled = [...flows, ...ministries]
        .every(([name, sw]) => !sw.checked);

      const restoring = allDisabled;

      try {
        let saved = JSON.parse(
          localStorage.getItem(storageKey) || "null"
        );

        if (restoring && !saved) {
          setStatus(
            "Nessuna configurazione precedente salvata",
            "err"
          );
          return;
        }

        if (!window.confirm(
          restoring
            ? "Ripristinare i workflow precedentemente attivi?"
            : "Mettere in pausa tutti i workflow?"
        )) {
          return;
        }

        allWorkflowsBtn.disabled = true;

        if (!restoring && !saved) {
          saved = {
            flows: Object.fromEntries(
              flows.map(([name, sw]) => [name, sw.checked])
            ),
            ministries: Object.fromEntries(
              ministries.map(([name, sw]) => [name, sw.checked])
            )
          };

          localStorage.setItem(
            storageKey,
            JSON.stringify(saved)
          );
        }

        setStatus(
          restoring
            ? "Ripristino configurazione workflow..."
            : "Disattivazione di tutti i workflow..."
        );

        for (const [name, sw] of flows) {
          const target = restoring
            ? saved.flows[name] === true
            : false;

          if (sw.checked !== target) {
            await setFlowEnabled(name, target);
          }
        }

        for (const [name, sw] of ministries) {
          const target = restoring
            ? saved.ministries[name] === true
            : false;

          if (sw.checked !== target) {
            await setMinistryEnabled(name, target);
          }
        }

        const success =
          flows.every(([name, sw]) =>
            sw.checked === (
              restoring ? saved.flows[name] === true : false
            )
          ) &&
          ministries.every(([name, sw]) =>
            sw.checked === (
              restoring ? saved.ministries[name] === true : false
            )
          );

        if (success) {
          if (restoring) {
            localStorage.removeItem(storageKey);
          }

          setStatus(
            restoring
              ? "Configurazione precedente ripristinata"
              : "Tutti i workflow sono in pausa",
            "ok"
          );
        } else {
          setStatus(
            "Alcuni workflow non hanno cambiato stato",
            "err"
          );
        }

      } catch (err) {
        setStatus("Errore workflow: " + err.message, "err");

      } finally {
        allWorkflowsBtn.disabled = false;
        updateAllWorkflowsButton();
      }
    }

    let touchControlEnabled = false;
    let gestureStart = null;
    let pendingTap = null;
    let markerTimer = null;

    const SWIPE_MIN_DISTANCE_PX = 15;
    const LONG_PRESS_THRESHOLD_MS = 650;
    const DOUBLE_TAP_WINDOW_MS = 280;
    const DOUBLE_TAP_DISTANCE_PX = 30;


    function toggleTouchControl() {
      touchControlEnabled = !touchControlEnabled;

      img.classList.toggle(
        "touch-enabled",
        touchControlEnabled
      );

      touchControlBtn.textContent = touchControlEnabled
        ? "📱 CONTROLLO TOUCH: ON"
        : "📱 CONTROLLO TOUCH: OFF";

      touchHelp.textContent = touchControlEnabled
        ? "Tap · doppio tap · pressione lunga · trascina per swipe"
        : "Controllo touch disattivato";

      touchExitBtn.classList.toggle(
        "show",
        touchControlEnabled
      );

      if (!touchControlEnabled) {
        gestureStart = null;
        cancelPendingTap();
      }

      setStatus(
        touchControlEnabled
          ? "Controllo touchscreen attivato"
          : "Controllo touchscreen disattivato",
        touchControlEnabled ? "ok" : ""
      );
    }



    function forceTouchOff() {
      if (touchControlEnabled) {
        toggleTouchControl();
      }
    }

    function cancelPendingTap() {
      if (pendingTap && pendingTap.timer) {
        clearTimeout(pendingTap.timer);
      }

      pendingTap = null;
    }


    function pointDistance(a, b) {
      const dx = a.localX - b.localX;
      const dy = a.localY - b.localY;

      return Math.sqrt(
        dx * dx + dy * dy
      );
    }


    function eventToAndroidPoint(ev) {
      const rect = img.getBoundingClientRect();
      const wrapRect = screenWrap.getBoundingClientRect();

      if (
        rect.width <= 0 ||
        rect.height <= 0 ||
        img.naturalWidth <= 0 ||
        img.naturalHeight <= 0
      ) {
        throw new Error(
          "Dimensioni screenshot non disponibili"
        );
      }

      let localX = ev.clientX - rect.left;
      let localY = ev.clientY - rect.top;

      localX = Math.max(
        0,
        Math.min(rect.width - 1, localX)
      );

      localY = Math.max(
        0,
        Math.min(rect.height - 1, localY)
      );

      const androidX = Math.max(
        0,
        Math.min(
          img.naturalWidth - 1,
          Math.round(
            localX *
            img.naturalWidth /
            rect.width
          )
        )
      );

      const androidY = Math.max(
        0,
        Math.min(
          img.naturalHeight - 1,
          Math.round(
            localY *
            img.naturalHeight /
            rect.height
          )
        )
      );

      return {
        x: androidX,
        y: androidY,

        localX: localX,
        localY: localY,

        markerX: ev.clientX - wrapRect.left,
        markerY: ev.clientY - wrapRect.top
      };
    }


    function showTouchMarker(point) {
      touchMarker.style.left =
        point.markerX + "px";

      touchMarker.style.top =
        point.markerY + "px";

      touchMarker.classList.add("show");

      if (markerTimer) {
        clearTimeout(markerTimer);
      }

      markerTimer = setTimeout(() => {
        touchMarker.classList.remove("show");
      }, 450);
    }


    async function sendTouch(payload, description) {
      try {
        const r = await fetch(
          "/action/touch",
          {
            method: "POST",

            headers: {
              "Content-Type": "application/json"
            },

            body: JSON.stringify(payload)
          }
        );

        const data = await r.json();

        if (data.ok) {
          setStatus(
            description + " → " + data.detail,
            "ok"
          );
        } else {
          setStatus(
            "Errore touch: " +
            (data.error || "sconosciuto"),
            "err"
          );
        }

      } catch (e) {
        setStatus(
          "Errore comunicazione touch",
          "err"
        );
      }
    }


    function scheduleTap(point) {
      const now = performance.now();

      if (pendingTap) {
        const elapsed =
          now - pendingTap.time;

        const distance =
          pointDistance(
            point,
            pendingTap.point
          );

        if (
          elapsed <= DOUBLE_TAP_WINDOW_MS &&
          distance <= DOUBLE_TAP_DISTANCE_PX
        ) {
          clearTimeout(
            pendingTap.timer
          );

          const firstPoint =
            pendingTap.point;

          pendingTap = null;

          showTouchMarker(point);

          sendTouch(
            {
              action: "double_tap",
              x: firstPoint.x,
              y: firstPoint.y
            },
            "DOUBLE TAP " +
            firstPoint.x +
            "," +
            firstPoint.y
          );

          return;
        }

        clearTimeout(
          pendingTap.timer
        );

        const oldPoint =
          pendingTap.point;

        sendTouch(
          {
            action: "tap",
            x: oldPoint.x,
            y: oldPoint.y
          },
          "TAP " +
          oldPoint.x +
          "," +
          oldPoint.y
        );

        pendingTap = null;
      }

      const timer = setTimeout(() => {
        if (!pendingTap) {
          return;
        }

        const tapPoint =
          pendingTap.point;

        pendingTap = null;

        sendTouch(
          {
            action: "tap",
            x: tapPoint.x,
            y: tapPoint.y
          },
          "TAP " +
          tapPoint.x +
          "," +
          tapPoint.y
        );

      }, DOUBLE_TAP_WINDOW_MS);

      pendingTap = {
        point: point,
        time: now,
        timer: timer
      };
    }


    img.addEventListener(
      "pointerdown",
      (ev) => {
        if (!touchControlEnabled) {
          return;
        }

        if (
          ev.pointerType === "mouse" &&
          ev.button !== 0
        ) {
          return;
        }

        ev.preventDefault();

        try {
          img.setPointerCapture(
            ev.pointerId
          );
        } catch (e) {
        }

        let point;

        try {
          point =
            eventToAndroidPoint(ev);
        } catch (e) {
          setStatus(
            e.message,
            "err"
          );

          return;
        }

        gestureStart = {
          pointerId: ev.pointerId,
          point: point,
          clientX: ev.clientX,
          clientY: ev.clientY,
          time: performance.now()
        };

        showTouchMarker(point);
      }
    );


    img.addEventListener(
      "pointermove",
      (ev) => {
        if (
          !touchControlEnabled ||
          !gestureStart ||
          gestureStart.pointerId !== ev.pointerId
        ) {
          return;
        }

        ev.preventDefault();
      }
    );


    img.addEventListener(
      "pointerup",
      (ev) => {
        if (
          !touchControlEnabled ||
          !gestureStart ||
          gestureStart.pointerId !== ev.pointerId
        ) {
          return;
        }

        ev.preventDefault();

        let endPoint;

        try {
          endPoint =
            eventToAndroidPoint(ev);
        } catch (e) {
          gestureStart = null;

          setStatus(
            e.message,
            "err"
          );

          return;
        }

        const elapsed =
          performance.now() -
          gestureStart.time;

        const dx =
          ev.clientX -
          gestureStart.clientX;

        const dy =
          ev.clientY -
          gestureStart.clientY;

        const distance =
          Math.sqrt(
            dx * dx + dy * dy
          );

        const startPoint =
          gestureStart.point;

        gestureStart = null;

        try {
          if (
            img.hasPointerCapture(
              ev.pointerId
            )
          ) {
            img.releasePointerCapture(
              ev.pointerId
            );
          }
        } catch (e) {
        }

        showTouchMarker(endPoint);

        if (
          distance >=
          SWIPE_MIN_DISTANCE_PX
        ) {
          cancelPendingTap();

          const durationMs =
            Math.min(
              5000,
              Math.max(
                100,
                Math.round(elapsed)
              )
            );

          sendTouch(
            {
              action: "swipe",

              x1: startPoint.x,
              y1: startPoint.y,

              x2: endPoint.x,
              y2: endPoint.y,

              duration_ms: durationMs
            },
            "SWIPE " +
            startPoint.x +
            "," +
            startPoint.y +
            " → " +
            endPoint.x +
            "," +
            endPoint.y
          );

          return;
        }

        if (
          elapsed >=
          LONG_PRESS_THRESHOLD_MS
        ) {
          cancelPendingTap();

          const durationMs =
            Math.min(
              5000,
              Math.max(
                500,
                Math.round(elapsed)
              )
            );

          sendTouch(
            {
              action: "long_press",
              x: startPoint.x,
              y: startPoint.y,
              duration_ms: durationMs
            },
            "LONG PRESS " +
            startPoint.x +
            "," +
            startPoint.y +
            " " +
            durationMs +
            "ms"
          );

          return;
        }

        scheduleTap(
          endPoint
        );
      }
    );


    img.addEventListener(
      "pointercancel",
      (ev) => {
        if (
          gestureStart &&
          gestureStart.pointerId ===
          ev.pointerId
        ) {
          gestureStart = null;
        }
      }
    );


    img.addEventListener(
      "contextmenu",
      (ev) => {
        if (
          touchControlEnabled
        ) {
          ev.preventDefault();
        }
      }
    );


    img.addEventListener(
      "dragstart",
      (ev) => {
        ev.preventDefault();
      }
    );

    function setStatus(text, cls = "") {
      statusEl.textContent = text;
      statusEl.className = "status " + cls;
    }

    function refreshImage(version) {
      img.src = "/image?v=" + encodeURIComponent(version || Date.now());
    }

    async function changeTouchGrab(enabled) {
      if (!window.confirm(
          enabled ? "Bloccare il touchscreen fisico Android?" :
                    "Sbloccare il touchscreen fisico Android?")) {
        touchGrabSwitch.checked = !enabled;
        return;
      }
      touchGrabSwitch.disabled = true;
      setStatus("TOUCH GRAB: modifica in corso…");
      try {
        const response = await fetch("/action/set-touch-grab", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled })
        });
        const data = await response.json();
        if (!response.ok || !data.ok) throw new Error(data.error || "comando fallito");
        touchGrabSwitch.checked = data.enabled;
        setStatus("TOUCH GRAB " + (data.enabled ? "ON" : "OFF"), "ok");
      } catch (err) {
        touchGrabSwitch.checked = !enabled;
        setStatus("Errore TOUCH GRAB: " + err.message, "err");
      } finally {
        touchGrabSwitch.disabled = false;
      }
    }

    async function fetchConfig() {
      try {
        const r = await fetch("/config");
        const data = await r.json();
        modeLabel.textContent = data.control_mode || "-";
        touchGrabSwitch.checked = data.touch_grab_enabled === true;
        touchGrabSwitch.disabled = data.touch_grab_enabled == null;

        const recordSwitch =
          document.getElementById("treasureRecordSwitch");

        if (!recordSwitch.disabled) {
          recordSwitch.checked = data.treasure_record_enabled === true;
        }

        const treasureSelect =
          document.getElementById("treasureModeSelect");

        if (treasureSelect && data.treasure_flow_mode) {
          treasureSelect.value = data.treasure_flow_mode;
        }

        const researchSelect =
          document.getElementById("researchModeSelect");

        if (researchSelect && data.research_flow_mode) {
          researchSelect.value = data.research_flow_mode;
        }

        const prioritySelect =
          document.getElementById("researchPrioritySelect");

        if (prioritySelect && !prioritySelect.disabled
            && data.research_priority) {
          prioritySelect.value = data.research_priority;
        }

        updateResearchPriorityVisibility();

        if (data.donation_settings && !donationSettingsDirty) {
          document.getElementById("donationYellowTaps").value =
            data.donation_settings.yellow_taps;

          document.getElementById("donationYellowInterval").value =
            data.donation_settings.yellow_interval;
        }

        if (data.hero_upgrades !== undefined && !heroUpgradesDirty) {
          document.getElementById("heroUpgradesInput").value =
            data.hero_upgrades;
        }

        if (data.heal_batch !== undefined && data.heal_batch !== null) {
          healBatchInput.value = data.heal_batch;
        }
        
        if (data.flows) {
          Object.entries(flowSwitches).forEach(([flow, sw]) => {
            sw.checked = data.flows[flow] !== false;
          });
        }

        if (data.ministries) {
          Object.entries(ministrySwitches).forEach(([ministry, sw]) => {
            sw.checked = data.ministries[ministry] !== false;
          });
        }

        renderRallyMonsters(data.rally_monsters);
        updateAllWorkflowsButton();
        
      } catch (e) {
        modeLabel.textContent = "errore";
      }
    }

    async function setMinistryEnabled(ministry, enabled) {
      const sw = ministrySwitches[ministry];

      if (!sw) {
        setStatus("Ministero non valido: " + ministry, "err");
        return;
      }

      sw.disabled = true;

      try {
        const r = await fetch("/action/set-ministry-enabled", {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            ministry: ministry,
            enabled: enabled
          })
        });

        const data = await r.json();

        if (data.ok) {
          sw.checked = data.enabled;

          setStatus(
            "MINISTRY " + ministry.toUpperCase() + " " +
            (data.enabled ? "ON" : "OFF"),
            "ok"
          );
        } else {
          sw.checked = !enabled;
          setStatus(
            "Errore: " + (data.error || "sconosciuto"),
            "err"
          );
        }

      } catch (e) {
        sw.checked = !enabled;
        setStatus("Errore chiamata comando", "err");

      } finally {
        sw.disabled = false;
        updateAllWorkflowsButton();
      }
    }


    async function closeGame() {
      closeBtn.disabled = true;
      setStatus("Invio comando chiusura gioco…");

      try {
        const r = await fetch("/action/close-game", { method: "POST" });
        const data = await r.json();

        if (data.ok) {
          setStatus("Comando eseguito: " + data.detail, "ok");
        } else {
          setStatus("Errore: " + (data.error || "sconosciuto"), "err");
        }
      } catch (e) {
        setStatus("Errore chiamata comando", "err");
      } finally {
        closeBtn.disabled = false;
      }
    }

    async function tapLastZIcon() {
      tapIconBtn.disabled = true;
      setStatus("Avvio Last Z tramite ADB…");

      try {
        const r = await fetch("/action/tap-lastz-icon", { method: "POST" });
        const data = await r.json();

        if (data.ok) {
          setStatus("Avvio richiesto: " + data.detail, "ok");
        } else {
          setStatus("Errore: " + (data.error || "sconosciuto"), "err");
        }
      } catch (e) {
        setStatus("Errore chiamata comando", "err");
      } finally {
        tapIconBtn.disabled = false;
      }
    }

    async function calibra() {
      calibraBtn.disabled = true;
      setStatus("Calibrazione: doppio tap basso-destra…");

      try {
        const r = await fetch("/action/calibra", { method: "POST" });
        const data = await r.json();

        if (data.ok) {
          setStatus("CALIBRA eseguito: " + data.detail, "ok");
        } else {
          setStatus("Errore: " + (data.error || "sconosciuto"), "err");
        }
      } catch (e) {
        setStatus("Errore chiamata comando", "err");
      } finally {
        calibraBtn.disabled = false;
      }
    }

    async function androidBack() {
      backBtn.disabled = true;
      setStatus("Invio BACK Android…");
    
      try {
        const r = await fetch("/action/back", { method: "POST" });
        const data = await r.json();
    
        if (data.ok) {
          setStatus("BACK eseguito: " + data.detail, "ok");
        } else {
          setStatus("Errore: " + (data.error || "sconosciuto"), "err");
        }
      } catch (e) {
        setStatus("Errore chiamata comando", "err");
      } finally {
        backBtn.disabled = false;
      }
    }

    async function androidHome() {
      homeBtn.disabled = true;
      setStatus("Invio HOME Android…");
    
      try {
        const r = await fetch("/action/home", { method: "POST" });
        const data = await r.json();
    
        if (data.ok) {
          setStatus("HOME eseguito: " + data.detail, "ok");
        } else {
          setStatus("Errore: " + (data.error || "sconosciuto"), "err");
        }
      } catch (e) {
        setStatus("Errore chiamata comando", "err");
      } finally {
        homeBtn.disabled = false;
      }
    }

    let heroUpgradesDirty = false;

    async function saveHeroUpgrades() {

      const input = document.getElementById("heroUpgradesInput");
      const btn = document.getElementById("heroUpgradesBtn");
      const value = Number(input.value);

      if (!Number.isInteger(value) || value < 1 || value > 20) {
        setStatus("Invalid Hero upgrades (1-20)", "err");
        return;
      }

      btn.disabled = true;
      input.disabled = true;

      try {

        const r = await fetch("/action/set-hero-upgrades", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({value})
        });

        const data = await r.json();

        if (!data.ok) {
          setStatus(data.error || "Hero settings error", "err");
          return;
        }

        input.value = data.value;
        heroUpgradesDirty = false;

        setStatus("Hero upgrades saved: " + data.value, "ok");

      } catch (e) {

        setStatus("Hero settings error", "err");

      } finally {

        btn.disabled = false;
        input.disabled = false;
      }
    }

    let donationSettingsDirty = false;

    async function saveDonationSettings() {
      const taps = document.getElementById("donationYellowTaps");
      const interval = document.getElementById("donationYellowInterval");
      const btn = document.getElementById("donationSettingsBtn");

      if (taps.value === "" || interval.value === "") {
        setStatus("Invalid donation settings", "err");
        return;
      }

      btn.disabled = true;
      taps.disabled = true;
      interval.disabled = true;

      try {
        const response = await fetch("/action/set-donation-settings", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            yellow_taps: Number(taps.value),
            yellow_interval: Number(interval.value)
          })
        });

        const data = await response.json();

        if (!data.ok) {
          setStatus(data.error || "Donation settings error", "err");
          return;
        }

        taps.value = data.settings.yellow_taps;
        interval.value = data.settings.yellow_interval;
        donationSettingsDirty = false;

        setStatus("Donation settings saved", "ok");

      } catch (error) {
        setStatus("Donation settings error", "err");
      } finally {
        btn.disabled = false;
        taps.disabled = false;
        interval.disabled = false;
      }
    }

    async function setHealBatch() {
      const value = parseInt(healBatchInput.value, 10);

      if (!Number.isInteger(value) || value <= 0) {
        setStatus("Heal batch non valido", "err");
        return;
      }

      healBatchBtn.disabled = true;
      setStatus("Salvo heal batch…");

      try {
        const r = await fetch("/action/set-heal-batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ value })
        });

        const data = await r.json();

        if (data.ok) {
          healBatchInput.value = data.value;
          setStatus("Heal batch salvato: " + data.value, "ok");
        } else {
          setStatus("Errore: " + (data.error || "sconosciuto"), "err");
        }
      } catch (e) {
        setStatus("Errore chiamata comando", "err");
      } finally {
        healBatchBtn.disabled = false;
      }
    }



    function updateResearchPriorityVisibility() {
      const mode = document.getElementById("researchModeSelect");
      const row = document.getElementById("researchPriorityRow");

      if (mode && row) {
        row.style.display =
          mode.value === "image_scan" ? "flex" : "none";
      }
    }

    async function setResearchPriority(priority) {
      const select =
        document.getElementById("researchPrioritySelect");

      select.disabled = true;

      try {
        const response = await fetch(
          "/action/set-research-priority",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json"
            },
            body: JSON.stringify({priority: priority})
          }
        );

        const data = await response.json();

        if (!response.ok || !data.ok) {
          throw new Error(data.error || "Save failed");
        }

        select.value = data.priority;

        setStatus(
          "Research first priority: " + data.priority,
          "ok"
        );

      } catch (error) {
        setStatus(
          "Research priority error: " + error.message,
          "err"
        );

        select.disabled = false;
        await fetchConfig();

      } finally {
        select.disabled = false;
      }
    }

    async function runTruckOnce() {
      const button = document.getElementById("truckRunOnceBtn");

      button.disabled = true;

      try {
        const response = await fetch(
          "/action/run-truck-once",
          {method: "POST"}
        );

        const data = await response.json();

        if (!response.ok || !data.ok) {
          throw new Error(data.error || "Request failed");
        }

        setStatus(
          "TRUCK: richiesta manuale inviata",
          "ok"
        );

      } catch (error) {
        setStatus("TRUCK: " + error.message, "err");
      } finally {
        button.disabled = false;
      }
    }

    async function setResearchMode(mode) {
      const select =
        document.getElementById("researchModeSelect");

      select.disabled = true;

      try {
        const response = await fetch(
          "/action/set-research-mode",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json"
            },
            body: JSON.stringify({mode: mode})
          }
        );

        const data = await response.json();

        if (!response.ok || !data.ok) {
          throw new Error(data.error || "Unknown error");
        }

        select.value = data.mode;
        updateResearchPriorityVisibility();

        setStatus(
          "Research mode: " + data.mode.toUpperCase() +
          " (restart LastZAlert to apply)",
          "ok"
        );

      } catch (error) {
        setStatus(
          "Research mode error: " + error.message,
          "err"
        );
        await fetchConfig();
      } finally {
        select.disabled = false;
      }
    }

    async function setTreasureRecord(enabled) {
      const sw = document.getElementById("treasureRecordSwitch");
      sw.disabled = true;

      try {
        const response = await fetch("/action/set-treasure-record", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({enabled})
        });

        const data = await response.json();

        if (!response.ok || !data.ok) {
          throw new Error(data.error || "Unknown error");
        }

        sw.checked = data.enabled;
        setStatus(
          "Treasure recording: " + (data.enabled ? "ON" : "OFF"),
          "ok"
        );

      } catch (error) {
        sw.checked = !enabled;
        setStatus("Recording error: " + error.message, "err");
      } finally {
        sw.disabled = false;
      }
    }

    async function setTreasureMode(mode) {
      const select =
        document.getElementById("treasureModeSelect");

      select.disabled = true;

      try {
        const response = await fetch(
          "/action/set-treasure-mode",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json"
            },
            body: JSON.stringify({mode: mode})
          }
        );

        const data = await response.json();

        if (!response.ok || !data.ok) {
          throw new Error(data.error || "Unknown error");
        }

        select.value = data.mode;

        setStatus(
          "Treasure mode: " + data.mode.toUpperCase() +
          " (restart LastZAlert to apply)",
          "ok"
        );

      } catch (error) {
        setStatus(
          "Treasure mode error: " + error.message,
          "err"
        );

        await fetchConfig();

      } finally {
        select.disabled = false;
      }
    }

    function confirmFlowChange(flow, checkbox) {
      const enabled = checkbox.checked;
      const action = enabled ? "ATTIVARE" : "DISATTIVARE";
      if (!window.confirm("Confermi di voler " + action + " " + flow.toUpperCase() + "?")) {
        checkbox.checked = !enabled;
        updateAllWorkflowsButton();
        setStatus("Modifica annullata: " + flow.toUpperCase());
        return;
      }
      setFlowEnabled(flow, enabled);
    }

    async function setFlowEnabled(flow, enabled) {
      const sw = flowSwitches[flow];

      if (!sw) {
        setStatus("Workflow non valido: " + flow, "err");
        return;
      }

      sw.disabled = true;

      try {
        const r = await fetch("/action/set-flow-enabled", {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            flow: flow,
            enabled: enabled
          })
        });

        const data = await r.json();

        if (data.ok) {
          sw.checked = data.enabled;

          setStatus(
            flow.toUpperCase() + " " + (data.enabled ? "ON" : "OFF"),
            "ok"
          );

        } else {
          sw.checked = !enabled;

          setStatus(
            "Errore: " + (data.error || "sconosciuto"),
            "err"
          );
        }

      } catch (e) {
        sw.checked = !enabled;

        setStatus(
          "Errore modifica " + flow,
          "err"
        );

      } finally {
        sw.disabled = false;
        updateAllWorkflowsButton();

        if (flow === "rally") {
          updateRallyMonsterVisibility();
        }
      }
    }

    img.onerror = () => setStatus("Immagine non disponibile", "err");

    function startSSE() {
      const es = new EventSource("/events");

      es.onopen = () => {
        setStatus("In ascolto aggiornamenti…");
      };

      es.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data.version) {
            refreshImage(data.version);
          }
        } catch (e) {
          refreshImage(Date.now());
        }
      };

      es.onerror = () => {
        setStatus("Connessione persa, ritento…", "err");
      };
    }

    fetchConfig();
    startSSE();
  </script>
</body>
</html>
"""


def is_client_gone_error(e):
    return isinstance(e, CLIENT_GONE_ERRORS) or getattr(e, "errno", None) in (32, 104)


def safe_send(handler, status_code, content_type, body, extra_headers=None):
    try:
        handler.send_response(status_code)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")

        if extra_headers:
            for k, v in extra_headers.items():
                handler.send_header(k, v)

        handler.end_headers()

        if body:
            handler.wfile.write(body)

        return True

    except Exception as e:
        if is_client_gone_error(e):
            return False
        raise





def get_image_version():
    try:
        st = IMAGE_PATH.stat()
        return f"{st.st_mtime_ns}-{st.st_size}"
    except FileNotFoundError:
        return "missing"


def json_response(handler, status_code, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return safe_send(handler, status_code, "application/json; charset=utf-8", body)


def text_response(handler, status_code, text):
    body = text.encode("utf-8")
    return safe_send(handler, status_code, "text/plain; charset=utf-8", body)


def run_cmd(cmd, timeout=10):
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )


def adb_prefix():
    cmd = [ADB_PATH]
    if ADB_SERIAL:
        cmd += ["-s", ADB_SERIAL]
    return cmd


def adb_exec_bytes(args, timeout=ADB_SCREENSHOT_TIMEOUT):
    result = subprocess.run(
        adb_prefix() + args,
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    return result.stdout


def adb_capture_screen_cv():
    img = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)

    if img is None:
        raise RuntimeError("Screenshot del bot non disponibile")

    return img


def find_template_on_screen(screen_bgr, template_path, threshold=ADB_TAP_MATCH_THRESHOLD):
    if not template_path.exists():
        raise RuntimeError(f"Template non trovato: {template_path}")

    template_bgr = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
    if template_bgr is None:
        raise RuntimeError(f"Impossibile leggere template: {template_path}")

    screen_gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)

    sh, sw = screen_gray.shape[:2]
    best = None

    for scale in np.linspace(ADB_ICON_SCALE_MIN, ADB_ICON_SCALE_MAX, ADB_ICON_SCALE_STEPS):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(template_gray, None, fx=scale, fy=scale, interpolation=interp)
        th, tw = resized.shape[:2]

        if tw < 5 or th < 5 or tw > sw or th > sh:
            continue

        result = cv2.matchTemplate(screen_gray, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if best is None or max_val > best["score"]:
            x, y = max_loc
            best = {
                "x": x,
                "y": y,
                "w": tw,
                "h": th,
                "center_x": x + tw // 2,
                "center_y": y + th // 2,
                "score": float(max_val),
                "scale": float(scale),
            }

    if best is None or best["score"] < threshold:
        score = 0.0 if best is None else best["score"]
        scale = 0.0 if best is None else best["scale"]
        raise RuntimeError(
            f"Icona non trovata con confidenza sufficiente "
            f"(score={score:.3f}, scale={scale:.2f}, threshold={threshold:.3f})"
        )

    return best


def activate_window_if_needed():
    if not GAME_WINDOW_NAME.strip():
        return

    out = run_cmd(["xdotool", "search", "--name", GAME_WINDOW_NAME])
    window_ids = [x.strip() for x in out.stdout.splitlines() if x.strip()]
    if not window_ids:
        raise RuntimeError(f"Nessuna finestra trovata con nome: {GAME_WINDOW_NAME}")

    run_cmd(["xdotool", "windowactivate", "--sync", window_ids[0]])


def read_heal_batch():
    try:
        value = HEAL_BATCH_PATH.read_text(encoding="utf-8").strip()
        return int(value)
    except Exception:
        return None


def set_heal_batch(value):
    try:
        value = int(value)
    except Exception:
        raise RuntimeError("heal batch deve essere un numero intero")

    if value <= 0:
        raise RuntimeError("heal batch deve essere maggiore di zero")

    HEAL_BATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    HEAL_BATCH_PATH.write_text(f"{value}\n", encoding="utf-8")
    return value

def android_back():
    if CONTROL_MODE != "adb":
        raise RuntimeError("back supporta solo CONTROL_MODE='adb'")

    run_cmd(adb_prefix() + [
        "shell", "input", "keyevent", ADB_BACK_KEYCODE
    ])

    return f"adb BACK keyevent {ADB_BACK_KEYCODE}"

def android_home():
    if CONTROL_MODE != "adb":
        raise RuntimeError("home supporta solo CONTROL_MODE='adb'")

    run_cmd(adb_prefix() + [
        "shell", "input", "keyevent", ADB_HOME_KEYCODE
    ])

    return f"adb HOME keyevent {ADB_HOME_KEYCODE}"

def touch_int(payload, key, minimum=0, maximum=10000):
    value = payload.get(key)

    if isinstance(value, bool):
        raise RuntimeError(
            f"{key} non valido"
        )

    try:
        value = int(value)
    except Exception:
        raise RuntimeError(
            f"{key} deve essere un numero intero"
        )

    if value < minimum or value > maximum:
        raise RuntimeError(
            f"{key} fuori range: {value}"
        )

    return value


def execute_touch_action(payload):
    if CONTROL_MODE != "adb":
        raise RuntimeError(
            "touch supporta solo CONTROL_MODE='adb'"
        )

    action = payload.get("action")

    if action == "tap":
        x = touch_int(
            payload,
            "x"
        )

        y = touch_int(
            payload,
            "y"
        )

        run_cmd(
            adb_prefix() + [
                "shell",
                "input",
                "tap",
                str(x),
                str(y),
            ]
        )

        detail = (
            f"tap ({x},{y})"
        )

        print(
            f"[TOUCH] {detail}",
            flush=True,
        )

        return detail


    if action == "double_tap":
        x = touch_int(
            payload,
            "x"
        )

        y = touch_int(
            payload,
            "y"
        )

        cmd = (
            adb_prefix() + [
                "shell",
                "input",
                "tap",
                str(x),
                str(y),
            ]
        )

        run_cmd(cmd)

        time.sleep(
            0.10
        )

        run_cmd(cmd)

        detail = (
            f"double tap ({x},{y})"
        )

        print(
            f"[TOUCH] {detail}",
            flush=True,
        )

        return detail


    if action == "long_press":
        x = touch_int(
            payload,
            "x"
        )

        y = touch_int(
            payload,
            "y"
        )

        duration_ms = touch_int(
            payload,
            "duration_ms",
            300,
            5000,
        )

        run_cmd(
            adb_prefix() + [
                "shell",
                "input",
                "swipe",
                str(x),
                str(y),
                str(x),
                str(y),
                str(duration_ms),
            ]
        )

        detail = (
            f"long press "
            f"({x},{y}) "
            f"{duration_ms}ms"
        )

        print(
            f"[TOUCH] {detail}",
            flush=True,
        )

        return detail


    if action == "swipe":
        x1 = touch_int(
            payload,
            "x1"
        )

        y1 = touch_int(
            payload,
            "y1"
        )

        x2 = touch_int(
            payload,
            "x2"
        )

        y2 = touch_int(
            payload,
            "y2"
        )

        duration_ms = touch_int(
            payload,
            "duration_ms",
            100,
            5000,
        )

        run_cmd(
            adb_prefix() + [
                "shell",
                "input",
                "swipe",
                str(x1),
                str(y1),
                str(x2),
                str(y2),
                str(duration_ms),
            ]
        )

        detail = (
            f"swipe "
            f"({x1},{y1}) "
            f"-> "
            f"({x2},{y2}) "
            f"{duration_ms}ms"
        )

        print(
            f"[TOUCH] {detail}",
            flush=True,
        )

        return detail


    raise RuntimeError(
        f"azione touch non valida: {action}"
    )

def close_game():
    if CONTROL_MODE != "adb":
        raise RuntimeError("CLOSE supporta solo ADB")

    package = "com.readygo.barrel.gp"
    run_cmd(adb_prefix() + ["shell", "am", "force-stop", package])

    return f"App chiusa: {package}"

def tap_lastz_icon():
    """
    Launch Last Z directly using its Android package.
    Works regardless of the currently visible screen.
    """
    if CONTROL_MODE != "adb":
        raise RuntimeError("tap_lastz_icon supports only CONTROL_MODE='adb'")

    package = "com.readygo.barrel.gp"

    print(f"[LASTZ LAUNCH] Starting package={package}", flush=True)

    run_cmd(
        adb_prefix() + [
            "shell",
            "monkey",
            "-p", package,
            "-c", "android.intent.category.LAUNCHER",
            "1",
        ]
    )

    print("[LASTZ LAUNCH] Launch command completed", flush=True)

    return f"Last Z launch requested: {package}"



def calibra_bottom_right():
    if CONTROL_MODE != "adb":
        raise RuntimeError("calibra supporta solo CONTROL_MODE='adb'")

    screen = adb_capture_screen_cv()
    h, w = screen.shape[:2]

    x = int(w * ADB_CALIBRA_X_RATIO)
    y = int(h * ADB_CALIBRA_Y_RATIO)

    run_cmd(adb_prefix() + ["shell", "input", "tap", str(x), str(y)])
    time.sleep(ADB_CALIBRA_SLEEP)
    run_cmd(adb_prefix() + ["shell", "input", "tap", str(x), str(y)])

    return f"2x tap su ({x},{y}) con sleep {ADB_CALIBRA_SLEEP}s"


# --- AndroidTouchGrab: gestione touchscreen fisico via ADB ---
TOUCH_GRAB_REMOTE = "/data/local/tmp/touch_grab"
TOUCH_GRAB_CONFIG = RUNTIME_DIR / "touch_grab_enabled.txt"


def save_touch_grab_preference(enabled):
    import tempfile

    fd, temporary = tempfile.mkstemp(
        dir=TOUCH_GRAB_CONFIG.parent,
        prefix=".touch_grab_"
    )

    try:
        with os.fdopen(fd, "w") as f:
            f.write("1\n" if enabled else "0\n")

        os.replace(temporary, TOUCH_GRAB_CONFIG)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def touch_grab_adb():
    from config import ADB_DEVICE
    if not ADB_DEVICE:
        raise RuntimeError("ADB_DEVICE non configurato in .env")
    return [ADB_PATH, "-s", ADB_DEVICE]


def touch_grab_status():
    result = subprocess.run(
        touch_grab_adb() + ["shell", "pidof", "touch_grab"],
        capture_output=True, text=True, timeout=8
    )
    if result.returncode == 0:
        return bool(result.stdout.strip())
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        return False
    raise RuntimeError(result.stderr.strip() or "Impossibile leggere stato touch_grab")


def touch_grab_status_safe():
    try:
        return touch_grab_status()
    except Exception:
        return None


def set_touch_grab(enabled):
    current = touch_grab_status()
    if current == enabled:
        return current

    adb = touch_grab_adb()
    if enabled:
        # Esecuzione asincrona: il processo resta attivo e blocca /dev/input/event2.
        subprocess.Popen(
            adb + ["shell", TOUCH_GRAB_REMOTE],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    else:
        # SIGINT: AndroidTouchGrab rilascia EVIOCGRAB e termina.
        run_cmd(adb + ["shell", "pkill", "-INT", "touch_grab"])

    for _ in range(12):
        time.sleep(0.25)
        if touch_grab_status() == enabled:
            return enabled
    raise RuntimeError("TOUCH GRAB non ha raggiunto lo stato richiesto")
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            return self.serve_index()

        if self.path.startswith("/image"):
            return self.serve_image()

        if self.path.startswith("/rally-monster-image?"):
            from urllib.parse import urlsplit, parse_qs

            name = parse_qs(
                urlsplit(self.path).query
            ).get("name", [""])[0]

            if name not in get_all_rally_monster_states():
                return text_response(self, 404, "Monster not found")

            return safe_send(
                self,
                200,
                "image/png",
                (RALLY_MONSTERS_DIR / name).read_bytes()
            )

        if self.path.startswith("/events"):
            return self.serve_events()

        if self.path.startswith("/config"):
            return json_response(self, 200, {
                "control_mode": CONTROL_MODE,
                "touch_grab_enabled": touch_grab_status_safe(),
                "image_path": str(IMAGE_PATH),
                "icon_template_path": str(ICON_TEMPLATE_PATH),
                "heal_batch_path": str(HEAL_BATCH_PATH),
                "heal_batch": read_heal_batch(),
            "hero_upgrades": read_hero_upgrades(),
            "donation_settings": read_donation_settings(),
                "flows": get_all_flow_states(),
                "ministries": get_all_ministry_states(),
                "rally_monsters": get_all_rally_monster_states(),
                "treasure_flow_mode": get_treasure_flow_mode(),
                "treasure_record_enabled": is_treasure_record_enabled(),
                "research_flow_mode": get_research_flow_mode(),
                "research_priority": get_research_priority(),
            })

        return text_response(self, 404, "404 Not Found\n")

    def do_POST(self):
        if self.path == "/action/close-game":
            return self.handle_locked_action(close_game)

        if self.path == "/action/tap-lastz-icon":
            return self.handle_locked_action(tap_lastz_icon)

        if self.path == "/action/calibra":
            return self.handle_locked_action(calibra_bottom_right)

        if self.path == "/action/back":
            return self.handle_locked_action(android_back)

        if self.path == "/action/touch":
            return self.handle_touch_action()

        if self.path == "/action/set-touch-grab":
            return self.handle_set_touch_grab()

        if self.path == "/action/set-hero-upgrades":
            return self.handle_set_hero_upgrades()

        if self.path == "/action/set-donation-settings":
            return self.handle_set_donation_settings()

        if self.path == "/action/set-heal-batch":
            return self.handle_set_heal_batch()

        if self.path == "/action/set-research-priority":
            return self.handle_set_research_priority()

        if self.path == "/action/run-truck-once":
            return self.handle_run_truck_once()

        if self.path == "/action/set-research-mode":
            return self.handle_set_research_mode()

        if self.path == "/action/set-treasure-record":
            return self.handle_set_treasure_record()

        if self.path == "/action/set-treasure-mode":
            return self.handle_set_treasure_mode()

        if self.path == "/action/set-flow-enabled":
            return self.handle_set_flow_enabled()

        if self.path == "/action/set-ministry-enabled":
            return self.handle_set_ministry_enabled()

        if self.path == "/action/set-rally-monster-enabled":
            return self.handle_set_rally_monster_enabled()

        if self.path == "/action/home":
            return self.handle_locked_action(android_home)

        return json_response(self, 404, {"ok": False, "error": "not found"})

    def handle_set_rally_monster_enabled(self):
        try:
            payload = json.loads(
                self.read_request_body().decode("utf-8") or "{}"
            )

            name = payload.get("monster")
            enabled = set_rally_monster_enabled(
                name,
                payload.get("enabled")
            )

            return json_response(self, 200, {
                "ok": True,
                "monster": name,
                "enabled": enabled
            })

        except (ValueError, TypeError, json.JSONDecodeError) as error:
            return json_response(self, 400, {
                "ok": False,
                "error": str(error)
            })

        except Exception as error:
            return json_response(self, 500, {
                "ok": False,
                "error": str(error)
            })

    def handle_set_touch_grab(self):
        try:
            payload = json.loads(self.read_request_body().decode("utf-8") or "{}")
            enabled = payload.get("enabled")
            if type(enabled) is not bool:
                return json_response(self, 400, {
                    "ok": False, "error": "enabled deve essere true/false"
                })
        except Exception as exc:
            return json_response(self, 400, {"ok": False, "error": str(exc)})

        if not ACTION_LOCK.acquire(blocking=False):
            return json_response(self, 409, {
                "ok": False, "error": "azione già in corso"
            })
        try:
            actual = set_touch_grab(enabled)
            save_touch_grab_preference(enabled)
            return json_response(self, 200, {"ok": True, "enabled": actual})
        except Exception as exc:
            return json_response(self, 500, {"ok": False, "error": str(exc)})
        finally:
            ACTION_LOCK.release()

    def read_request_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > 0:
            return self.rfile.read(length)
        return b""

    def handle_set_research_priority(self):
        try:
            payload = json.loads(
                self.read_request_body().decode("utf-8")
            )

            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object")

            priority = set_research_priority(
                payload.get("priority", "")
            )

            return json_response(self, 200, {
                "ok": True,
                "priority": priority,
            })

        except Exception as exc:
            return json_response(self, 400, {
                "ok": False,
                "error": str(exc),
            })

    def handle_run_truck_once(self):
        try:
            if not get_all_flow_states().get("truck"):
                return json_response(self, 409, {
                    "ok": False,
                    "error": "TRUCK workflow is disabled",
                })

            request = RUNTIME_DIR / "truck_run_once.request"
            request.touch()

            return json_response(self, 200, {
                "ok": True,
                "queued": True,
                "expires_in": 120,
            })

        except OSError as exc:
            return json_response(self, 500, {
                "ok": False,
                "error": str(exc),
            })

    def handle_set_research_mode(self):
        try:
            payload = json.loads(
                self.read_request_body().decode("utf-8")
            )

            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object")

            mode = set_research_flow_mode(
                payload.get("mode", "")
            )

            return json_response(self, 200, {
                "ok": True,
                "mode": mode,
                "restart_required": True,
            })

        except (ValueError, UnicodeDecodeError) as exc:
            return json_response(self, 400, {
                "ok": False,
                "error": str(exc),
            })

        except OSError as exc:
            return json_response(self, 500, {
                "ok": False,
                "error": str(exc),
            })

    def handle_set_treasure_record(self):
        try:
            payload = json.loads(
                self.read_request_body().decode("utf-8")
            )

            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object")

            enabled = set_treasure_record_enabled(
                payload.get("enabled")
            )

            return json_response(self, 200, {
                "ok": True,
                "enabled": enabled,
            })

        except (ValueError, UnicodeDecodeError) as exc:
            return json_response(self, 400, {
                "ok": False,
                "error": str(exc),
            })

        except OSError as exc:
            return json_response(self, 500, {
                "ok": False,
                "error": str(exc),
            })

    def handle_set_treasure_mode(self):
        try:
            payload = json.loads(
                self.read_request_body().decode("utf-8")
            )

            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object")

            mode = set_treasure_flow_mode(
                payload.get("mode", "")
            )

            return json_response(self, 200, {
                "ok": True,
                "mode": mode,
                "restart_required": True,
            })

        except (ValueError, UnicodeDecodeError) as exc:
            return json_response(self, 400, {
                "ok": False,
                "error": str(exc),
            })

        except OSError as exc:
            return json_response(self, 500, {
                "ok": False,
                "error": str(exc),
            })

    def handle_locked_action(self, action_func):
        self.read_request_body()

        if not ACTION_LOCK.acquire(blocking=False):
            return json_response(self, 409, {
                "ok": False,
                "error": "azione già in corso",
            })

        try:
            detail = action_func()
            return json_response(self, 200, {
                "ok": True,
                "detail": detail,
            })
        except subprocess.CalledProcessError as e:
            err = (e.stderr or e.stdout or str(e)).strip()
            return json_response(self, 500, {
                "ok": False,
                "error": err or "comando fallito",
            })
        except Exception as e:
            return json_response(self, 500, {
                "ok": False,
                "error": str(e),
            })
        finally:
            ACTION_LOCK.release()

    def handle_touch_action(self):
        try:
            raw = self.read_request_body()

            payload = json.loads(
                raw.decode("utf-8") or "{}"
            )

        except Exception as e:
            return json_response(
                self,
                400,
                {
                    "ok": False,
                    "error": (
                        "payload touch non valido: "
                        + str(e)
                    ),
                },
            )

        if not ACTION_LOCK.acquire(
            blocking=False
        ):
            return json_response(
                self,
                409,
                {
                    "ok": False,
                    "error": "azione già in corso",
                },
            )

        try:
            detail = execute_touch_action(
                payload
            )

            return json_response(
                self,
                200,
                {
                    "ok": True,
                    "detail": detail,
                },
            )

        except subprocess.CalledProcessError as e:
            err = (
                e.stderr
                or e.stdout
                or str(e)
            ).strip()

            return json_response(
                self,
                500,
                {
                    "ok": False,
                    "error": (
                        err
                        or "comando ADB fallito"
                    ),
                },
            )

        except Exception as e:
            return json_response(
                self,
                500,
                {
                    "ok": False,
                    "error": str(e),
                },
            )

        finally:
            ACTION_LOCK.release()

    def handle_set_donation_settings(self):
        try:
            payload = json.loads(
                self.read_request_body().decode("utf-8")
            )

            settings = write_donation_settings(
                payload["yellow_taps"],
                payload["yellow_interval"]
            )

            return json_response(self, 200, {
                "ok": True,
                "settings": settings,
            })

        except (ValueError, TypeError, KeyError) as exc:
            return json_response(self, 400, {
                "ok": False,
                "error": str(exc),
            })

        except OSError as exc:
            return json_response(self, 500, {
                "ok": False,
                "error": str(exc),
            })

    def handle_set_hero_upgrades(self):

        try:
            raw = self.read_request_body()
            payload = json.loads(raw.decode("utf-8") or "{}")

            value = write_hero_upgrades(payload.get("value"))

            return json_response(self, 200, {
                "ok": True,
                "value": value,
            })

        except Exception as exc:

            return json_response(self, 400, {
                "ok": False,
                "error": str(exc),
            })

    def handle_set_heal_batch(self):
        try:
            raw = self.read_request_body()
            payload = json.loads(raw.decode("utf-8") or "{}")
            value = set_heal_batch(payload.get("value"))

            return json_response(self, 200, {
                "ok": True,
                "value": value,
                "file": str(HEAL_BATCH_PATH),
            })
        except Exception as e:
            return json_response(self, 500, {
                "ok": False,
                "error": str(e),
            })

    def handle_set_flow_enabled(self):
        try:
            raw = self.read_request_body()

            payload = json.loads(
                raw.decode("utf-8") or "{}"
            )

            flow = payload.get("flow")
            enabled = payload.get("enabled")

            if flow not in FLOW_NAMES:
                raise RuntimeError(
                    f"flow non valido: {flow}"
                )

            if not isinstance(enabled, bool):
                raise RuntimeError(
                    "enabled deve essere true/false"
                )

            value = set_flow_enabled(
                flow,
                enabled,
            )

            return json_response(
                self,
                200,
                {
                    "ok": True,
                    "flow": flow,
                    "enabled": value,
                },
            )

        except Exception as e:
            return json_response(
                self,
                500,
                {
                    "ok": False,
                    "error": str(e),
                },
            )

    def handle_set_ministry_enabled(self):
        try:
            raw = self.read_request_body()

            payload = json.loads(
                raw.decode("utf-8") or "{}"
            )

            ministry = payload.get("ministry")
            enabled = payload.get("enabled")

            if ministry not in MINISTRY_NAMES:
                raise RuntimeError(
                    f"ministero non valido: {ministry}"
                )

            if not isinstance(enabled, bool):
                raise RuntimeError(
                    "enabled deve essere true/false"
                )

            value = set_ministry_enabled(
                ministry,
                enabled,
            )

            return json_response(
                self,
                200,
                {
                    "ok": True,
                    "ministry": ministry,
                    "enabled": value,
                },
            )

        except Exception as e:
            return json_response(
                self,
                500,
                {
                    "ok": False,
                    "error": str(e),
                },
            )

    def serve_index(self):
        return safe_send(
            self,
            200,
            "text/html; charset=utf-8",
            HTML.encode("utf-8"),
        )

    def serve_image(self):
        try:
            data = IMAGE_PATH.read_bytes()
        except FileNotFoundError:
            return safe_send(
                self, 503, "text/plain; charset=utf-8",
                b"Waiting for first Android screenshot"
            )
        except OSError as e:
            return safe_send(
                self, 500, "text/plain; charset=utf-8",
                str(e).encode("utf-8")
            )

        return safe_send(
            self,
            200,
            "image/png",
            data,
            {
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    def serve_events(self):
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            last_version = None

            while True:
                version = get_image_version()

                if version != last_version:
                    payload = json.dumps({"version": version})
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    last_version = version

                time.sleep(0.5)

        except Exception as e:
            if is_client_gone_error(e):
                return
            return



def main():
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((HOST, PORT), Handler)

    print(f"Server attivo su http://{HOST}:{PORT}")
    print(f"Immagine monitorata: {IMAGE_PATH}")
    print(f"Template icona: {ICON_TEMPLATE_PATH}")
    print(f"Heal batch file: {HEAL_BATCH_PATH}")
    print(f"CONTROL_MODE = {CONTROL_MODE}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nChiusura server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
