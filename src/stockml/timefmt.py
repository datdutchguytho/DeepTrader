"""Readable durations (no heavy imports, so the dashboard can use it)."""

from __future__ import annotations

def format_duration(seconds) -> str:
    """42 s · 6 min 21 s · 2 h 05 min · 1 d 3 h ("" for a missing value)."""
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return ""
    if seconds != seconds:  # NaN
        return ""
    s = int(round(max(seconds, 0)))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    if s < 86400:
        return f"{s // 3600} h {s // 60 % 60:02d} min"
    return f"{s // 86400} d {s // 3600 % 24} h"
