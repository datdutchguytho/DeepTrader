"""Keep the computer from falling asleep while a long run is going (``stockml.run --keep-awake``).

* macOS: ``caffeinate -i -s -w <pid>`` (stops by itself when the run ends). The lid must stay
  open: closing it puts a MacBook to sleep unless an external display is attached.
* Windows: ``SetThreadExecutionState`` for this process; Windows restores the normal sleep
  settings when the process ends.
* Linux: ``systemd-inhibit`` if present.

The screen may still switch off; only sleep is prevented.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys


def keep_awake() -> str:
    """Start preventing sleep for as long as this process runs. Returns what was done (for the log)."""
    pid = os.getpid()
    try:
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(pid)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return "keeping the Mac awake (caffeinate) until this run ends; keep the lid open"
        if sys.platform == "win32":
            import ctypes
            es_continuous, es_system_required = 0x80000000, 0x00000001
            if ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required):
                return "keeping Windows awake until this run ends"
            return "could not keep Windows awake"
        if shutil.which("systemd-inhibit"):
            subprocess.Popen(["systemd-inhibit", "--what=sleep:idle", "--who=stockml", "--why=training",
                              "tail", f"--pid={pid}", "-f", os.devnull], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return "keeping the computer awake (systemd-inhibit) until this run ends"
    except OSError as error:
        return f"could not keep the computer awake: {error}"
    return "no way to keep this computer awake found; check its sleep settings"
