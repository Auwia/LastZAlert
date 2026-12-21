#!/usr/bin/env bash

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Prevent concurrent launcher instances.
mkdir -p "$PROJECT_DIR/runtime"
exec 9>"$PROJECT_DIR/runtime/.launcher.lock"
if ! flock -n 9; then
    echo "[ERROR] LastZAlert launcher already running."
    exit 1
fi


# Persistent application logging.
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

exec {LOG_FD}> >(
    trap '' INT TERM HUP
    exec python3 -u "$PROJECT_DIR/core/log_manager.py" "$PROJECT_DIR/logs" 9>&-
)

LOG_PID=$!

exec 1>&"$LOG_FD" 2>&1
exec {LOG_FD}>&-

finish_logging() {
    trap '' INT TERM HUP

    exec 1>/dev/null 2>&1

    for _ in {1..30}; do
        kill -0 "$LOG_PID" 2>/dev/null || break
        sleep 0.1
    done

    if kill -0 "$LOG_PID" 2>/dev/null; then
        kill -KILL "$LOG_PID" 2>/dev/null || true
    fi

    wait "$LOG_PID" 2>/dev/null || true
}

trap finish_logging EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

echo "[LOG] Persistent logging enabled"
echo "[LOG] Rotation: daily or 20 MB; retention: 30 days"

# Recover project dependencies after Python upgrades
if ! ./venv/bin/python -c "import requests" >/dev/null 2>&1; then
    echo "[SETUP] Python dependencies missing. Installing..."
    if [ -f requirements.txt ]; then
        ./venv/bin/python -m pip install -r requirements.txt || exit 1
    else
        ./venv/bin/python -m pip install requests || exit 1
    fi
fi


# Recover pip if missing from the virtual environment
if ! ./venv/bin/python -m pip --version >/dev/null 2>&1; then
    echo "[SETUP] pip missing. Recovering..."
    ./venv/bin/python -m ensurepip --upgrade || {
        echo "[ERROR] Cannot recover pip. Install python3-venv."
        exit 1
    }
fi

# Ensure OpenCV is available
if ! ./venv/bin/python -c "import cv2" >/dev/null 2>&1; then
    echo "[SETUP] OpenCV missing. Installing..."
    ./venv/bin/python -m pip install opencv-python-headless || exit 1
fi


ADB_DEVICE="${ADB_DEVICE:-}"

if [ -z "$ADB_DEVICE" ] && [ -f ".env" ]; then
    ADB_DEVICE="$("$PROJECT_DIR/venv/bin/python" -c 'from config import ADB_DEVICE; print(ADB_DEVICE)' 2>/dev/null)"
fi

if [ -z "$ADB_DEVICE" ]; then
    echo "[ERROR] ADB_DEVICE is not configured."
    echo
    echo "Configure it in .env, for example:"
    echo "  ADB_DEVICE=192.168.0.95:5555"
    exit 1
fi
# Restrict all inherited ADB commands to the configured device.
export ADB_DEVICE
export ANDROID_SERIAL="$ADB_DEVICE"

TOUCH_GRAB_REMOTE="/data/local/tmp/touch_grab"

MONITOR_PID=""
TOUCH_GRAB_PID=""
TOUCH_GRAB_MANAGED=0
TOUCH_GRAB_CONFIG="$PROJECT_DIR/runtime/touch_grab_enabled.txt"
BOT_PID=""
CLEANED_UP=0

stop_process() {
    local pid="$1"
    local name="$2"

    [ -n "$pid" ] || return 0

    if kill -0 "$pid" 2>/dev/null; then
        echo "[STOP] $name"
        kill -TERM "$pid" 2>/dev/null || true

        for _ in {1..20}; do
            if ! kill -0 "$pid" 2>/dev/null; then
                break
            fi
            sleep 0.1
        done

        if kill -0 "$pid" 2>/dev/null; then
            echo "[STOP] Force stopping $name"
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi

    wait "$pid" 2>/dev/null || true
}

cleanup() {
    if [ "$CLEANED_UP" -eq 1 ]; then
        return
    fi
    CLEANED_UP=1

    trap '' INT TERM HUP

    echo
    echo "=== Stopping LastZAlert services ==="

    stop_process "$BOT_PID" "Bot"
    stop_process "$MONITOR_PID" "Monitor"

    if [ "$TOUCH_GRAB_MANAGED" -eq 1 ]; then
        echo "[STOP] Releasing Android input device..."
        timeout 5s adb -s "$ADB_DEVICE" shell \
            "pkill -INT touch_grab 2>/dev/null || pkill touch_grab 2>/dev/null || true" \
            >/dev/null 2>&1 || true
    fi

    stop_process "$TOUCH_GRAB_PID" "AndroidTouchGrab"

    echo "=== All services stopped ==="
}

trap 'cleanup; finish_logging' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

if [ ! -x "venv/bin/python" ]; then
    echo "[ERROR] Python virtual environment not found."
    echo "Run:"
    echo "  ./setup_env.sh"
    exit 1
fi

if ! command -v adb >/dev/null 2>&1; then
    echo "[ERROR] adb not found."
    exit 1
fi

echo "=== LastZAlert launcher ==="
echo

echo "[ADB] Connecting to $ADB_DEVICE..."
adb connect "$ADB_DEVICE" >/dev/null 2>&1 || true

if ! adb -s "$ADB_DEVICE" get-state 2>/dev/null | grep -q "^device$"; then
    echo "[ERROR] Android device $ADB_DEVICE is not available."
    exit 1
fi

echo "[ADB] Device connected."

echo "[DISPLAY] Setting minimum brightness..."
adb -s "$ADB_DEVICE" shell settings put system screen_brightness_mode 0
adb -s "$ADB_DEVICE" shell settings put system screen_brightness 0


# Ensure LZ4 Python dependency is available
LZ4_PYTHON_READY=1

if ! "$PROJECT_DIR/venv/bin/python" -c "import lz4.frame" >/dev/null 2>&1; then
    echo "[LZ4] Installing Python dependency..."
    if ! "$PROJECT_DIR/venv/bin/python" -m pip install lz4==4.4.5; then
        echo "[LZ4] Python dependency unavailable. RAW fallback."
        LZ4_PYTHON_READY=0
    fi
fi

# Ensure Android LZ4 executable is available
LZ4_REMOTE="/data/local/tmp/lz4"
LZ4_LOCAL="$PROJECT_DIR/android_tools/arm64/lz4"

if [ "$LZ4_PYTHON_READY" -eq 1 ]; then
    if adb -s "$ADB_DEVICE" shell "$LZ4_REMOTE --version" >/dev/null 2>&1; then
        echo "[LZ4] Android executable ready."
    else
        ANDROID_ABI="$(adb -s "$ADB_DEVICE" shell getprop ro.product.cpu.abi | tr -d '\r' || true)"

        if [ "$ANDROID_ABI" = "arm64-v8a" ] && [ -f "$LZ4_LOCAL" ]; then
            echo "[LZ4] Installing Android executable..."

            if adb -s "$ADB_DEVICE" push "$LZ4_LOCAL" "$LZ4_REMOTE" &&
               adb -s "$ADB_DEVICE" shell chmod 755 "$LZ4_REMOTE" &&
               adb -s "$ADB_DEVICE" shell "$LZ4_REMOTE --version"; then
                echo "[LZ4] Installation completed."
            else
                echo "[LZ4] Installation failed. RAW fallback."
            fi
        else
            echo "[LZ4] Unsupported architecture or missing binary. RAW fallback."
        fi
    fi
fi

echo
echo "[MONITOR] Checking port 8000..."

if ss -ltn '( sport = :8000 )' | grep -q LISTEN; then
    for pid in $(ss -ltnp '( sport = :8000 )' | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u); do
        if [ "$(readlink -f "/proc/$pid/cwd" 2>/dev/null)" = "$PROJECT_DIR/monitor" ] &&
           grep -azFxq 'monitor.py' "/proc/$pid/cmdline" 2>/dev/null; then
            echo "[MONITOR] Removing previous monitor PID=$pid"
            stop_process "$pid" "Previous monitor"
        fi
    done

    if ss -ltn '( sport = :8000 )' | grep -q LISTEN; then
        echo "[ERROR] Port 8000 is already in use."
        exit 1
    fi
fi

TOUCH_GRAB_MANAGED=1

echo "[TOUCH] Cleaning previous AndroidTouchGrab instance..."

adb -s "$ADB_DEVICE" shell     "pkill -INT touch_grab 2>/dev/null || pkill touch_grab 2>/dev/null || true"     >/dev/null 2>&1 || true

sleep 1

TOUCH_GRAB_ENABLED=1

if [ -f "$TOUCH_GRAB_CONFIG" ]; then
    TOUCH_GRAB_ENABLED="$(cat "$TOUCH_GRAB_CONFIG")"
fi

if [ "$TOUCH_GRAB_ENABLED" = "0" ]; then

    echo "[TOUCH] Disabled by saved configuration."

else

    echo "[TOUCH] Starting AndroidTouchGrab..."

    adb -s "$ADB_DEVICE" shell "$TOUCH_GRAB_REMOTE" 9>&- &
    TOUCH_GRAB_PID=$!

    sleep 1

    if ! kill -0 "$TOUCH_GRAB_PID" 2>/dev/null; then
        echo "[ERROR] AndroidTouchGrab failed to start."
        exit 1
    fi

    echo "[TOUCH] AndroidTouchGrab running."

fi

echo
echo "[MONITOR] Starting web monitor..."

(
    cd "$PROJECT_DIR/monitor"
    exec "$PROJECT_DIR/venv/bin/python" monitor.py
) 9>&- &
MONITOR_PID=$!

sleep 1

if ! kill -0 "$MONITOR_PID" 2>/dev/null; then
    echo "[ERROR] Monitor failed to start."
    exit 1
fi

echo "[MONITOR] Monitor running."

echo
echo "[BOT] Starting LastZAlert..."
echo "Press Ctrl+C to stop everything."
echo

"$PROJECT_DIR/venv/bin/python" "$PROJECT_DIR/lastz_treasure_watcher.py" 9>&- &
BOT_PID=$!

echo "[BOT] Running PID=$BOT_PID"

# Stop all services when the bot exits.
while true; do
    if ! kill -0 "$MONITOR_PID" 2>/dev/null; then
        echo "[ERROR] Monitor stopped."
        exit 1
    fi

    # Detect a terminated child, including an unreaped zombie.
    if ! ps -p "$BOT_PID" -o stat= 2>/dev/null | grep -qv '^[[:space:]]*Z'; then
        BOT_EXIT_CODE=0
        wait "$BOT_PID" || BOT_EXIT_CODE=$?
        BOT_PID=""

        echo "[BOT] Stopped (exit code: $BOT_EXIT_CODE)"
        exit "$BOT_EXIT_CODE"
    fi

    sleep 2
done
