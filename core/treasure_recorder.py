from project_paths import PROJECT_ROOT
import os
import time
import threading
import subprocess
from pathlib import Path
from datetime import datetime

from core.flow_control import is_treasure_record_enabled


RECORD_START_SECONDS = 30
RECORD_EXTRA_SECONDS = 5
RECORD_BITRATE = "4M"
RECORD_MAX_SECONDS = 180
RECORD_MAX_FILES = 20
RECORD_SHOW_TOUCHES = True

RECORD_DIR = (
    PROJECT_ROOT
    / "debug" / "treasure" / "recordings"
)

_RECORD_LOCK = threading.Lock()


class TreasureRecorder:

    def __init__(self, log_fn=print):
        self.log = log_fn
        self.thread = None
        self.stop_event = threading.Event()

    def start(self):
        if not is_treasure_record_enabled():
            return

        if self.thread and self.thread.is_alive():
            return

        if not _RECORD_LOCK.acquire(blocking=False):
            return

        try:
            self.stop_event = threading.Event()
            self.thread = threading.Thread(
                target=self._record,
                daemon=True,
                name="treasure-recorder",
            )
            self.thread.start()
        except Exception as exc:
            _RECORD_LOCK.release()
            self.log(f"[TREASURE-REC] start error: {exc}")

    def stop(self):
        self.stop_event.set()

    def _record(self):
        adb = ["adb"]
        serial = os.environ.get("ANDROID_SERIAL")

        if serial:
            adb += ["-s", serial]

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        remote = f"/sdcard/lastz_treasure_{stamp}.mp4"
        pidfile = f"/data/local/tmp/lastz_rec_{stamp}.pid"
        local = RECORD_DIR / f"treasure_{stamp}.mp4"
        partial = local.with_suffix(".part.mp4")

        proc = None
        old_touches = None

        def command(*args, timeout=10):
            return subprocess.run(
                adb + list(args),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            ).stdout.strip()

        def stop_remote():
            command(
                "shell",
                f'if [ -f {pidfile} ]; then '
                f'kill -INT $(cat {pidfile}); fi'
            )

        try:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)

            if RECORD_SHOW_TOUCHES:
                old_touches = command(
                    "shell", "settings", "get",
                    "system", "show_touches"
                )

                command(
                    "shell", "settings", "put",
                    "system", "show_touches", "1"
                )

            proc = subprocess.Popen(
                adb + [
                    "shell",
                    f"echo $$ > {pidfile}; "
                    f"exec screenrecord "
                    f"--bit-rate {RECORD_BITRATE} "
                    f"--time-limit {RECORD_MAX_SECONDS} "
                    f"{remote}"
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            self.log(f"[TREASURE-REC] recording started: {remote}")

            while proc.poll() is None:
                if self.stop_event.wait(0.25):
                    time.sleep(RECORD_EXTRA_SECONDS)
                    break

                if not is_treasure_record_enabled():
                    break

            if proc.poll() is None:
                stop_remote()
                proc.wait(timeout=15)

            if old_touches is not None:
                if old_touches == "null":
                    command(
                        "shell", "settings", "delete",
                        "system", "show_touches"
                    )
                else:
                    command(
                        "shell", "settings", "put",
                        "system", "show_touches", old_touches
                    )
                old_touches = None

            command("pull", remote, str(partial), timeout=180)

            if partial.stat().st_size == 0:
                raise RuntimeError("Empty recording")

            partial.replace(local)
            command("shell", "rm", "-f", remote)

            self.log(
                f"[TREASURE-REC] saved: {local} "
                f"size={local.stat().st_size / 1048576:.1f} MB"
            )

            videos = sorted(
                RECORD_DIR.glob("treasure_*.mp4"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )

            for video in videos[RECORD_MAX_FILES:]:
                video.unlink()

        except Exception as exc:
            self.log(f"[TREASURE-REC] error: {exc}")

        finally:
            if proc and proc.poll() is None:
                try:
                    stop_remote()
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()

            try:
                if old_touches is not None:
                    if old_touches == "null":
                        command(
                            "shell", "settings", "delete",
                            "system", "show_touches"
                        )
                    else:
                        command(
                            "shell", "settings", "put",
                            "system", "show_touches", old_touches
                        )

                command("shell", "rm", "-f", pidfile)

            except Exception as exc:
                self.log(f"[TREASURE-REC] cleanup error: {exc}")

            _RECORD_LOCK.release()
