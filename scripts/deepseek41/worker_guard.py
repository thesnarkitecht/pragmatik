"""Identify a serving worker so its launcher can release it after an SSH disconnect."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def lease(port):
    directory = Path.home() / "Library/Caches/pragmatik"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"deepseek-worker-{int(port)}.lock"


def claim(port, run_id):
    file = lease(port).open("a+")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        raise RuntimeError(f"A DeepSeek worker already occupies serving port {port} on this Mac") from None
    file.seek(0)
    file.truncate()
    json.dump([os.getpid(), run_id], file)
    file.flush()
    return file


def stop(port, run_id):
    path = lease(port)
    if not path.exists():
        return
    with path.open() as file:
        try:
            fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pid, owner = json.load(file)
        if owner != run_id:
            return
        proc = subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True)
        words = proc.stdout.split()
        if proc.returncode or "--run-id" not in words or words[words.index("--run-id")+1:][:1] != [run_id]:
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    stop(int(sys.argv[1]), sys.argv[2])
