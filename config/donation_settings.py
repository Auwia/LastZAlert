from project_paths import CONFIG_DIR
from project_paths import PROJECT_ROOT
import json
import math
import os
import tempfile
from pathlib import Path

SETTINGS_PATH = CONFIG_DIR / "donation_settings.json"

DEFAULT_SETTINGS = {
    "yellow_taps": 2,
    "yellow_interval": 2.0,
}

FIRST_DELAY = 1.0
TAP_DURATION = 0.05
HOLD_DURATION = 7.0


def validate_donation_settings(taps, interval):
    if type(taps) is not int or not 0 <= taps <= 20:
        raise ValueError("Yellow taps must be an integer between 0 and 20")

    if type(interval) not in (int, float):
        raise ValueError("Invalid yellow interval")

    interval = float(interval)

    if not math.isfinite(interval) or not 0.1 <= interval <= 6:
        raise ValueError("Yellow interval must be between 0.1 and 6 seconds")

    if taps:
        duration = FIRST_DELAY + taps * TAP_DURATION + (taps - 1) * interval

        if duration >= HOLD_DURATION - 0.05:
            raise ValueError("Yellow taps do not fit inside the 7 second hold")

    return {
        "yellow_taps": taps,
        "yellow_interval": interval,
    }


def read_donation_settings():
    try:
        data = json.loads(SETTINGS_PATH.read_text())
        return validate_donation_settings(
            data["yellow_taps"],
            data["yellow_interval"]
        )
    except FileNotFoundError:
        return DEFAULT_SETTINGS.copy()
    except (OSError, ValueError, KeyError, TypeError):
        return {"yellow_taps": 0, "yellow_interval": 2.0}


def write_donation_settings(taps, interval):
    data = validate_donation_settings(taps, interval)

    fd, temporary = tempfile.mkstemp(
        dir=SETTINGS_PATH.parent,
        prefix=".donation_settings_"
    )

    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=4)
            f.write("\n")
        os.replace(temporary, SETTINGS_PATH)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    return data
