"""Continuous Android H.264 capture using scrcpy and PyAV."""

import os
import socket
import subprocess
import threading
import time
import secrets
import struct

import av


class VideoStream:

    def __init__(
        self,
        serial=None,
        log_fn=print,
        bitrate=3000000,
        max_fps=15,
        encoder="c2.mtk.avc.encoder",
    ):
        self.serial = serial or os.environ.get("ANDROID_SERIAL")

        if not self.serial:
            raise ValueError("Android device serial is required")

        self.adb = ["adb", "-s", self.serial]
        self.log = log_fn

        self.bitrate = bitrate
        self.max_fps = max_fps
        self.encoder = encoder

        self.server_path = "/usr/share/scrcpy/scrcpy-server"
        self.remote_path = "/data/local/tmp/lastz-stream-server.jar"

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

        self.frame = None
        self.frame_ts = 0.0
        self.frame_id = 0

        self.connected = False
        self.sock = None
        self.control_sock = None
        self.gesture_lock = threading.Lock()

    def start(self):
        if self.thread and self.thread.is_alive():
            return

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self._run,
            name="lastz-video-stream",
            daemon=True,
        )
        self.thread.start()

    def stop(self):
        self.stop_event.set()

        with self.lock:
            sock = self.sock

        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        if self.thread:
            self.thread.join(timeout=15)

        return not self.thread or not self.thread.is_alive()

    def latest(self, max_age=0.5, after_id=None):
        with self.lock:
            if not self.connected or self.frame is None:
                return None

            age = time.monotonic() - self.frame_ts

            if age > max_age:
                return None

            if after_id is not None and self.frame_id <= after_id:
                return None

            return self.frame.copy(), self.frame_id, age

    def status(self):
        with self.lock:
            age = (
                time.monotonic() - self.frame_ts
                if self.frame_ts else None
            )

            return {
                "connected": self.connected,
                "frame_id": self.frame_id,
                "age": age,
            }

    def hold_with_taps(
        self, blue, yellow, taps, interval, width, height
    ):
        from config.donation_settings import (
            validate_donation_settings,
            FIRST_DELAY,
            TAP_DURATION,
            HOLD_DURATION,
        )

        validate_donation_settings(taps, interval)

        with self.gesture_lock:
            with self.lock:
                control = self.control_sock

                if (
                    not self.connected
                    or control is None
                    or self.frame is None
                    or self.stop_event.is_set()
                    or self.frame.shape[:2] != (height, width)
                ):
                    return False

            for x, y in (blue, yellow):
                if not (0 <= x < width and 0 <= y < height):
                    return False

            if blue == yellow:
                return False

            def send(action, pointer, position):
                x, y = position

                packet = struct.pack(
                    ">BBQiiHHHII",
                    2, action, pointer,
                    x, y,
                    width, height,
                    65535 if action == 0 else 0,
                    0, 0
                )

                control.sendall(packet)

            blue_down = False
            yellow_down = False
            completed = 0

            try:
                started = time.monotonic()
                deadline = started + HOLD_DURATION

                blue_down = True
                send(0, 0, blue)

                self.log(
                    f"[DONATION-TOUCH] BLUE DOWN @ {blue}"
                )

                time.sleep(FIRST_DELAY)

                for i in range(taps):
                    if (
                        self.stop_event.is_set()
                        or time.monotonic() + TAP_DURATION >= deadline
                    ):
                        break

                    yellow_down = True
                    send(0, 1, yellow)
                    time.sleep(TAP_DURATION)
                    send(1, 1, yellow)
                    yellow_down = False

                    completed += 1

                    self.log(
                        f"[DONATION-TOUCH] YELLOW "
                        f"{completed}/{taps} @ {yellow}"
                    )

                    if i + 1 < taps:
                        time.sleep(interval)

                self.stop_event.wait(
                    max(0, deadline - time.monotonic())
                )

                send(1, 0, blue)
                blue_down = False

                self.log(
                    f"[DONATION-TOUCH] BLUE UP "
                    f"duration={time.monotonic() - started:.2f}s "
                    f"yellow_sent={completed}/{taps}"
                )

                return True

            finally:
                if yellow_down:
                    try:
                        send(1, 1, yellow)
                    except OSError:
                        pass

                if blue_down:
                    try:
                        send(1, 0, blue)
                    except OSError:
                        pass

    def _invalidate(self):
        with self.lock:
            self.connected = False
            self.frame = None
            self.frame_ts = 0.0

    def _run(self):
        while not self.stop_event.is_set():
            try:
                self._session()

            except Exception as exc:
                if not self.stop_event.is_set():
                    self.log(f"[VIDEO] stream error: {exc}")

            finally:
                self._invalidate()

            if not self.stop_event.is_set():
                self.log("[VIDEO] reconnecting in 2 seconds")
                self.stop_event.wait(2)

    def _session(self):
        server = None
        sock = None
        control = None
        port = None

        scid = f"{secrets.randbelow(0x7fffffff) + 1:08x}"
        socket_name = f"scrcpy_{scid}"

        try:
            subprocess.run(
                self.adb + [
                    "push",
                    self.server_path,
                    self.remote_path,
                ],
                check=True,
                timeout=10,
                stdout=subprocess.DEVNULL,
            )

            result = subprocess.run(
                self.adb + [
                    "forward",
                    "tcp:0",
                    f"localabstract:{socket_name}",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )

            port = int(result.stdout.strip())

            server = subprocess.Popen(
                self.adb + [
                    "shell",
                    f"CLASSPATH={self.remote_path}",
                    "app_process",
                    "/",
                    "com.genymobile.scrcpy.Server",
                    "3.3.4",
                    f"scid={scid}",
                    "log_level=debug",
                    "tunnel_forward=true",
                    "audio=false",
                    "control=true",
                    "clipboard_autosync=false",
                    "video_codec=h264",
                    f"video_encoder={self.encoder}",
                    f"video_bit_rate={self.bitrate}",
                    f"max_fps={self.max_fps}",
                    "send_device_meta=false",
                    "send_frame_meta=false",
                    "send_dummy_byte=true",
                    "send_codec_meta=false",
                ]
            )

            deadline = time.monotonic() + 15
            attempts = 0

            while not self.stop_event.is_set():
                if server.poll() is not None:
                    raise RuntimeError(
                        f"scrcpy-server exited: {server.returncode}"
                    )

                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Handshake timeout after {attempts} attempts"
                    )

                attempts += 1

                try:
                    sock = socket.create_connection(
                        ("127.0.0.1", port),
                        timeout=2,
                    )

                    sock.settimeout(2)

                    with self.lock:
                        self.sock = sock

                    dummy = sock.recv(1)

                    if dummy != b"\x00":
                        raise ConnectionError(
                            f"Handshake received: {dummy.hex() or 'EOF'}"
                        )

                    self.log(
                        f"[VIDEO] handshake OK "
                        f"after {attempts} attempt(s)"
                    )
                    break

                except OSError as exc:
                    if sock is not None:
                        sock.close()
                        sock = None

                    with self.lock:
                        self.sock = None

                    if attempts == 1:
                        self.log("[VIDEO] waiting for Android server")

                    self.stop_event.wait(0.2)

            if self.stop_event.is_set():
                return

            control = socket.create_connection(
                ("127.0.0.1", port),
                timeout=5
            )

            control.settimeout(2)

            with self.lock:
                self.control_sock = control

            self.log("[VIDEO] multitouch control connected")

            sock.settimeout(10)

            decoder = av.CodecContext.create("h264", "r")
            decoder.thread_count = 1

            self.log(f"[VIDEO] connected on port {port}")

            first_frame = True

            while not self.stop_event.is_set():
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    continue

                if not data:
                    raise ConnectionError("Video socket closed")

                for packet in decoder.parse(data):
                    for frame in decoder.decode(packet):

                        img = frame.to_ndarray(format="bgr24")

                        with self.lock:
                            self.frame = img
                            self.frame_ts = time.monotonic()
                            self.frame_id += 1
                            self.connected = True

                        if first_frame:
                            self.log(
                                f"[VIDEO] first frame "
                                f"{img.shape[1]}x{img.shape[0]}"
                            )
                            first_frame = False

        finally:
            self._invalidate()

            with self.lock:
                self.sock = None
                self.control_sock = None

            if control:
                control.close()

            if sock:
                sock.close()

            if server:
                server.terminate()

                try:
                    server.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()

            if port is not None:
                try:
                    subprocess.run(
                        self.adb + [
                            "forward",
                            "--remove",
                            f"tcp:{port}",
                        ],
                        timeout=5,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    pass

            self.log("[VIDEO] session closed")
