from project_paths import CONFIG_DIR
from project_paths import PROJECT_ROOT
import json
import tempfile
from pathlib import Path

HERO_SETTINGS_PATH = CONFIG_DIR / "hero_settings.json"

DEFAULT_HERO_UPGRADES = 1
MAX_HERO_UPGRADES = 20


def _validate(value):

    if type(value) is not int:
        raise ValueError("Hero upgrades must be an integer")

    if not 1 <= value <= MAX_HERO_UPGRADES:
        raise ValueError("Hero upgrades must be between 1 and 20")

    return value


def read_hero_upgrades():

    try:
        data = json.loads(HERO_SETTINGS_PATH.read_text())
        return _validate(data["upgrades"])

    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_HERO_UPGRADES


def write_hero_upgrades(value):

    value = _validate(value)

    with tempfile.NamedTemporaryFile(
        dir=HERO_SETTINGS_PATH.parent,
        mode="w",
        encoding="utf-8",
        delete=False
    ) as tmp:

        json.dump({"upgrades": value}, tmp)
        tmp.write("\n")
        path = Path(tmp.name)

    path.replace(HERO_SETTINGS_PATH)

    return value
