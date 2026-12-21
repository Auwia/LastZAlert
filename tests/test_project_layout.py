"""Offline regression tests for LastZAlert."""

import importlib
import unittest

import cv2

from project_paths import (
    PROJECT_ROOT,
    TEMPLATES_DIR,
    CONFIG_DIR,
    RUNTIME_DIR,
    template_path,
)

from core.bot_utils import load_templates
from core.flow_control import (
    get_flow_enabled_path,
    get_ministry_enabled_path,
    RESEARCH_PRIORITY_PATH,
    RALLY_MONSTERS_CONFIG,
)


class ProjectLayoutTests(unittest.TestCase):

    def test_project_directories(self):
        for directory in (
            TEMPLATES_DIR,
            CONFIG_DIR,
            RUNTIME_DIR,
        ):
            self.assertTrue(directory.is_dir(), directory)

    def test_no_legacy_template_directories(self):
        for directory in TEMPLATES_DIR.iterdir():
            if directory.is_dir():
                self.assertFalse(
                    (PROJECT_ROOT / directory.name).exists(),
                    f"Legacy directory: {directory.name}"
                )

    def test_package_imports(self):
        for package in ("core", "config", "workflows"):
            for file in sorted(
                (PROJECT_ROOT / package).glob("*.py")
            ):
                if file.name != "__init__.py":
                    module = f"{package}.{file.stem}"
                    with self.subTest(module=module):
                        importlib.import_module(module)

    def test_template_loading(self):
        paths = (
            "research/replenish.png",
            "destroyer_upgrade/open.png",
            "hq_upgrade",
            "kill_zombie/zombie_march.png",
            "truck/truck_go.png",
            "rally/monsters",
            "vault/vault_attack.png",
            "hospital",
            "treasure_flow/helicopter",
        )

        for path in paths:
            with self.subTest(path=path):
                self.assertTrue(load_templates(path), path)

    def test_template_resolution(self):
        expected = TEMPLATES_DIR / "research/replenish.png"

        self.assertEqual(
            template_path("research/replenish.png"),
            str(expected)
        )

        self.assertEqual(
            template_path(expected),
            str(expected)
        )

    def test_template_images(self):
        files = list(TEMPLATES_DIR.rglob("*.png"))

        self.assertTrue(files)

        for file in files:
            with self.subTest(file=str(file)):
                self.assertIsNotNone(
                    cv2.imread(str(file)),
                    f"Invalid template: {file}"
                )

    def test_runtime_paths(self):
        self.assertEqual(
            get_flow_enabled_path("hq").parent,
            RUNTIME_DIR
        )

        self.assertEqual(
            get_ministry_enabled_path("science").parent,
            RUNTIME_DIR
        )

    def test_configuration_paths(self):
        self.assertEqual(
            RESEARCH_PRIORITY_PATH.parent,
            CONFIG_DIR
        )

        self.assertEqual(
            RALLY_MONSTERS_CONFIG.parent,
            CONFIG_DIR
        )


if __name__ == "__main__":
    unittest.main()
