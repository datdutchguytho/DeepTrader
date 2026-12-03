"""Walk-forward testing: retrain on a growing window, test on the period after it.

With ``data.walk_forward_folds = K`` every model is trained K times. The last fold is the
ordinary split (train / valid / test); the K-1 earlier folds move the test window back by
one test period each::

    fold 1: [train ..........][valid][test 1]
    fold 2: [train ....................][valid][test 2]
    fold K: [train ..............................][valid][test K]   <- the ordinary split

Each fold is tested only on days after everything it was trained and validated on, so the
K test windows together form one long out-of-sample test. Market features are standardised
again for each fold, with its own training days only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from stockml.data.dataset import MarketData, _standardise_market_features, usable_days

MIN_TRAIN_DAYS = 120


@dataclass
class Fold:
    number: int                     # 1 = oldest; the last fold is the ordinary split
    splits: dict[str, np.ndarray]

    def describe(self, data: MarketData) -> dict:
        test = data.dates[self.splits["test"]]
        return {"fold": self.number, "train_days": len(self.splits["train"]),
                "train_start": str(data.dates[self.splits["train"][0]].date()),
                "test_start": str(test[0].date()), "test_end": str(test[-1].date()), "test_days": len(test)}


def make_folds(data: MarketData, n_folds: int, embargo: int = 1) -> tuple[list[Fold], list[str]]:
    """The folds (oldest first, the ordinary split last) and notes about dropped folds."""
    ordinary = Fold(n_folds, {k: data.splits[k] for k in ("train", "valid", "test")})
    if n_folds <= 1:
        return [ordinary], []
    usable = usable_days(data)
    position = {day: i for i, day in enumerate(usable)}
    test_start = position[data.splits["test"][0]]
    test_len, valid_len = len(data.splits["test"]), len(data.splits["valid"])
    folds, notes = [ordinary], []
    for back in range(1, n_folds):
        start = test_start - back * test_len
        valid_start = start - embargo - valid_len
        train_end = valid_start - embargo
        if train_end < MIN_TRAIN_DAYS:
            notes.append(f"only {len(folds)} of {n_folds} folds fit: an earlier fold would have fewer than "
                         f"{MIN_TRAIN_DAYS} training days")
            break
        folds.insert(0, Fold(0, {"train": usable[:train_end],
                                 "valid": usable[valid_start: start - embargo],
                                 "test": usable[start: start + test_len]}))
    for number, fold in enumerate(folds, start=1):
        fold.number = number
    return folds, notes


def fold_view(data: MarketData, fold: Fold) -> MarketData:
    """The data as seen by one fold: its splits, market features scaled on its training days."""
    view = replace(data, splits={**fold.splits})
    _standardise_market_features(view)
    return view


def combine(data: MarketData, folds: list[Fold], scores: list[np.ndarray]) -> tuple[MarketData, np.ndarray]:
    """One view whose ``walk_forward`` split holds every fold's test days, with the scores."""
    days = np.concatenate([f.splits["test"] for f in folds])
    view = replace(data, splits={**data.splits, "walk_forward": days})
    return view, np.concatenate(scores, axis=0)


def fold_table(data: MarketData, folds: list[Fold], summaries: list[dict]) -> list[dict]:
    rows = []
    for fold, summary in zip(folds, summaries):
        rows.append({**fold.describe(data),
                     **{k: summary.get(k) for k in ("rank_ic", "rank_ic_tstat", "ic", "hit_rate",
                                                     "long_short_net_sharpe", "long_short_net_annual_return")}})
    return rows


def predictions(data: MarketData, folds: list[Fold], scores: list[np.ndarray]) -> pd.DataFrame:
    frames = []
    for fold, s in zip(folds, scores):
        days = fold.splits["test"]
        frames.append(pd.DataFrame({
            "date": np.repeat(data.dates[days], data.n_stocks), "ticker": np.tile(data.tickers, len(days)),
            "score": s.reshape(-1), "label": data.label_raw[days].reshape(-1),
            "present": data.mask[days].reshape(-1), "fold": fold.number}))
    frame = pd.concat(frames, ignore_index=True)
    return frame[frame.pop("present")].reset_index(drop=True)
