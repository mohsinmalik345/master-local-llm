"""Run a command while holding an exclusive lab lock, so two benchmarks never share the GPU.

Concurrent jobs corrupt measurements (they compete for bandwidth and VRAM) and can cause OOM.

Usage:
    python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/bandwidth_bench.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmlab.paths import lab_home  # noqa: E402

LOCK = lab_home() / ".gpu.lock"
STALE_AFTER_S = 45 * 60  # shortcut: a lock older than this is assumed abandoned; raise it for very long jobs


def acquire():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    waited = 0
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {' '.join(sys.argv[1:])}".encode())
            os.close(fd)
            return
        except FileExistsError:
            try:
                if time.time() - LOCK.stat().st_mtime > STALE_AFTER_S:
                    LOCK.unlink(missing_ok=True)
                    continue
                if waited % 60 == 0:
                    print(f"[gpu_lock] waiting for: {LOCK.read_text(errors='replace')[:120]}", file=sys.stderr)
            except FileNotFoundError:
                continue
            time.sleep(2)
            waited += 2


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    acquire()
    try:
        sys.exit(subprocess.call(sys.argv[1:]))
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
