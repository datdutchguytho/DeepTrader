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
WINDOWS = sys.platform == "win32"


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
    # Windows: printing "→" or "≈" into a log file would fail in the local code page (cp1252)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    log_path = Path(log_path).resolve()
    if WINDOWS:   # its own process group, no console window; "stop" ends the whole tree
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    else:         # its own session / process group, so "stop" also stops its workers
        group = {"start_new_session": True}
    with open(log_path, "w", encoding="utf-8") as log:
        command = [sys.executable, *args]
        if WINDOWS:
            # Also leave the terminal's job object (Windows Terminal, VS Code), so closing the
            # terminal that runs the dashboard does not end the run; not every job allows it.
            try:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
                                           creationflags=group["creationflags"] | subprocess.CREATE_BREAKAWAY_FROM_JOB)
                return process.pid
            except OSError:
                pass
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT, **group)
    return process.pid


def is_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if WINDOWS:
        return _windows_alive(int(pid))
    try:
        os.kill(pid, 0)  # signal 0 = "does this process exist?"
    except (ProcessLookupError, PermissionError, OSError):
        return False
    try:  # a finished child that was never waited for is a "zombie": treat it as dead
        finished, _ = os.waitpid(pid, os.WNOHANG)
        return finished == 0
    except ChildProcessError:
        return True  # not our child (e.g. started from a terminal) and still running


def _windows_alive(pid: int) -> bool:
    """Windows has no signal 0 (os.kill(pid, 0) would send Ctrl+C!): ask the process for its exit code."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5             # access denied: exists, owned by someone else
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259                        # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _windows_kill(pid: int, tree: bool) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/F", *(["/T"] if tree else [])],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def stop(pid: int | None) -> None:
    """Stop a job and the worker processes it started."""
    if not is_alive(pid):
        return
    if WINDOWS:
        _windows_kill(int(pid), tree=True)
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGTERM)


def stop_process(pid: int | None) -> None:
    """Stop one process (not its group): e.g. the worker training one model."""
    if not is_alive(pid):
        return
    if WINDOWS:
        _windows_kill(int(pid), tree=True)   # a worker's own children (data loaders) go with it
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def tail(path: Path, lines: int = 40) -> str:
    """The last lines of a log file (empty string if it does not exist yet)."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return "\n".join(text.splitlines()[-lines:])


def replace_file(tmp: Path, target: Path, attempts: int = 20) -> None:
    """``tmp.replace(target)``, retried: on Windows it fails while the dashboard has ``target`` open."""
    import time
    for attempt in range(attempts):
        try:
            Path(tmp).replace(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)
