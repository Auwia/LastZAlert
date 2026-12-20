import argparse
import gzip
import os
import re
import shutil
import sys
import time

from datetime import datetime
from pathlib import Path


OWN_ARCHIVE = re.compile(
    r"lastzalert_\d{4}-\d{2}-\d{2}_\d{6}_\d{6}\.log(?:\.gz)?"
)


def warn(message):
    try:
        print(f"[LOG] {message}", file=sys.stderr, flush=True)
    except OSError:
        pass


class LogWriter:

    def __init__(self, directory, max_bytes, retention_days):
        self.directory = directory
        self.archive = directory / "archive"
        self.path = directory / "lastzalert.log"
        self.max_bytes = max_bytes
        self.retention_days = retention_days

        self.archive.mkdir(parents=True, exist_ok=True)

        self.open()
        self.maintain()

    def open(self):
        self.file = self.path.open("ab", buffering=0)

        stat = os.fstat(self.file.fileno())

        self.size = stat.st_size
        self.day = datetime.fromtimestamp(stat.st_mtime).date()

    def compress(self, path):
        target = path.with_suffix(".log.gz")
        tmp = target.with_suffix(".gz.tmp")

        try:
            with path.open("rb") as source, gzip.open(
                tmp, "wb", compresslevel=1
            ) as out:
                shutil.copyfileobj(source, out)

            tmp.replace(target)
            path.unlink()

        except OSError as exc:
            warn(f"compression failed: {exc}; original preserved")

    def maintain(self):
        cutoff = time.time() - self.retention_days * 86400

        try:
            for path in self.archive.iterdir():

                if not OWN_ARCHIVE.fullmatch(path.name):
                    continue

                if path.suffix == ".log":
                    self.compress(path)

                elif path.stat().st_mtime < cutoff:
                    path.unlink()

        except OSError as exc:
            warn(f"archive maintenance failed: {exc}")

    def write(self, line):
        now = datetime.now()

        if self.size and (
            self.day != now.date()
            or self.size + len(line) > self.max_bytes
        ):
            dest = self.archive / (
                f"lastzalert_{self.day}_{now:%H%M%S_%f}.log"
            )

            self.file.close()
            self.path.replace(dest)

            self.open()
            self.maintain()

        self.file.write(line)
        self.size += len(line)
        self.day = now.date()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("directory", type=Path)

    parser.add_argument(
        "--max-bytes",
        type=int,
        default=20 * 1024 * 1024
    )

    parser.add_argument(
        "--retention-days",
        type=int,
        default=30
    )

    args = parser.parse_args()

    if args.max_bytes <= 0 or args.retention_days <= 0:
        parser.error("rotation and retention must be positive")

    os.umask(0o077)

    writer = None
    retry_at = 0.0
    console = True

    for line in sys.stdin.buffer:

        if console:
            try:
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            except OSError:
                console = False

        try:
            if writer is None and time.monotonic() >= retry_at:
                writer = LogWriter(
                    args.directory,
                    args.max_bytes,
                    args.retention_days
                )

            if writer is not None:
                writer.write(line)

        except OSError as exc:
            warn(f"file logging unavailable: {exc}; retry in 5s")

            if writer is not None:
                writer.file.close()

            writer = None
            retry_at = time.monotonic() + 5

    if writer is not None:
        writer.file.close()


if __name__ == "__main__":
    main()
