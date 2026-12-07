"""Exclusive GPU lock and process hygiene for serialized M5 Max benchmarking."""
from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

LOCK_PATH = Path(os.environ.get("QWEN4_GPU_LOCK", str(Path(__file__).resolve().parent.parent / ".gpu.lock")))


@contextlib.contextmanager
def gpu_lock(holder: str = "unknown", timeout: float = 1800.0):
    """Acquire exclusive file lock so only one 35B model runs on the 48GB M5 Max at once."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o666)
    start = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - start > timeout:
                    raise TimeoutError(f"Timed out waiting for GPU lock after {timeout}s ({holder})")
                time.sleep(0.5)
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()} {holder} {time.time():.1f}\n".encode())
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def kill_port(port: int) -> None:
    """Terminate any process listening on the given TCP port."""
    try:
        out = subprocess.check_output(["lsof", "-ti", f"TCP:{port}", "-sTCP:LISTEN"], stderr=subprocess.DEVNULL)
        for line in out.decode().splitlines():
            pid = int(line.strip())
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(1.0)
        out2 = subprocess.check_output(["lsof", "-ti", f"TCP:{port}", "-sTCP:LISTEN"], stderr=subprocess.DEVNULL)
        for line in out2.decode().splitlines():
            pid = int(line.strip())
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    except subprocess.CalledProcessError:
        pass
