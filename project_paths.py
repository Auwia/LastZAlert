"""Centralized LastZAlert project paths."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

WORKFLOWS_DIR = PROJECT_ROOT / "workflows"
CORE_DIR = PROJECT_ROOT / "core"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
CONFIG_DIR = PROJECT_ROOT / "config"
RUNTIME_DIR = PROJECT_ROOT / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"
MONITOR_DIR = PROJECT_ROOT / "monitor"

DEBUG_DIR = PROJECT_ROOT / "debug"
LOGS_DIR = PROJECT_ROOT / "logs"
ANDROID_TOOLS_DIR = PROJECT_ROOT / "android_tools"

ENV_FILE = PROJECT_ROOT / ".env"


def template_path(path):
    """Resolve template paths against the templates directory."""
    path = Path(path)

    if path.is_absolute():
        return str(path)

    return str(TEMPLATES_DIR / path)
