"""Zero-shot foundation models used as pretrained baselines.

These models are not trained on your data. For every test day they read each
stock's recent price history and forecast tomorrow's close; the forecast
return is used as the stock's score. See docs/models/pretrained.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stockml.data.dataset import MarketData


def wide_prices(data: MarketData, field: str) -> pd.DataFrame:
    """(date x ticker) table of one price field, aligned with ``data.dates``."""
    table = data.prices.pivot(index="date", columns="ticker", values=field)
    return table.reindex(index=data.dates, columns=data.tickers)


def days_to_score(data: MarketData, split: str, max_days: int | None) -> np.ndarray:
    """Zero-shot models are slow; optionally score only the last ``max_days`` days."""
    days = data.splits[split]
    return days if max_days is None else days[-max_days:]


def pick_device(device: str) -> str:
    """'auto' -> the Mac GPU (mps), an NVIDIA GPU (cuda) or the CPU, whichever exists."""
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Progress:
    """Writes "day i of n" into the run's status, so the dashboard shows a zero-shot model working.

    These models do not train: after loading the weights they forecast every scored day,
    which is where all the time goes. ``valid`` is the first half of the bar, ``test`` the second.
    """

    SHARE = {"valid": (0.0, 0.5), "test": (0.5, 0.5), "live": (0.0, 1.0)}

    def __init__(self, logger, split: str, total: int):
        import time
        self.logger, self.split, self.total = logger, split, max(int(total), 1)
        self.start, self.offset_share = time.time(), self.SHARE.get(split, (0.0, 1.0))
        self.clock = time.time

    def __call__(self, done: int) -> None:
        if self.logger is None:
            return
        offset, share = self.offset_share
        spent = self.clock() - self.start
        left = spent / done * (self.total - done) if done else None
        extra = {"progress": offset + share * done / self.total,
                 "batch": f"{self.split} day {done}", "batches": self.total}
        if left is not None:
            # time left: this split, plus the test split if this is the validation one
            extra["seconds_left_max"] = left + (spent / done * self.total if self.split == "valid" else 0.0)
        self.logger.status("training", **extra)
