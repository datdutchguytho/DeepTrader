"""Start, watch and stop background jobs (downloads and experiments) from the dashboard.

A job is a normal command-line run (``python -m stockml.run ...``) started as a
separate process, so it keeps running when you switch pages or close the browser.
Its output goes to a log file, unbuffered, so the dashboard can show it live.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

# The repository folder (this file is src/stockml/jobs.py).
ROOT = Path(__file__).resolve().parents[2]


def launch(args: list[str], log_path: Path) -> int:
    """Run ``python <args>`` in the background, writing all output to ``log_path``. Returns the PID."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",  # print() reaches the log immediately
        # find stockml even if it was not pip-installed into this Python
        "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])),
    }
    # macOS: an inherited MallocStackLogging variable makes every child print "can't turn off
    # malloc stack logging because it was not enabled" (harmless noise, e.g. when started from an IDE).
    for name in ("MallocStackLogging", "MallocStackLoggingNoCompact", "MallocStackLoggingDirectory"):
        env.pop(name, None)
    # Mac GPU: run the few PyTorch operations MPS lacks on the CPU instead of failing.
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    log_path = Path(log_path).resolve()
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            [sys.executable, *args], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
            start_new_session=True,  # its own process group, so "stop" also stops its workers
        )
    return process.pid


def is_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)  # signal 0 = "does this process exist?"
    except (ProcessLookupError, PermissionError, OSError):
        return False
    try:  # a finished child that was never waited for is a "zombie": treat it as dead
        finished, _ = os.waitpid(pid, os.WNOHANG)
        return finished == 0
    except ChildProcessError:
        return True  # not our child (e.g. started from a terminal) and still running


def stop(pid: int | None) -> None:
    """Stop a job and the worker processes it started."""
    if not is_alive(pid):
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGTERM)


def stop_process(pid: int | None) -> None:
    """Stop one process (not its group): e.g. the worker training one model."""
    if is_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def tail(path: Path, lines: int = 40) -> str:
    """The last lines of a log file (empty string if it does not exist yet)."""
    if not path.exists():
        return ""
    text = path.read_text(errors="replace").replace("\r", "\n")
    return "\n".join(text.splitlines()[-lines:])
