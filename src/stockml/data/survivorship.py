"""Survivorship bias: does the data include the companies that disappeared?

A list of stocks chosen today (or a data source that drops delisted companies, like Stooq
or Yahoo) only holds the winners: firms that went bankrupt or were taken over are missing,
so every portfolio of those stocks looks better than it could have been. Two defences:

* **Measure it.** ``report`` counts the stocks whose prices end before the data does. None
  at all means only survivors: absolute returns are inflated, and the honest yardsticks are
  *equal weight of the same stocks* (which has the same bias, so beating it is real) and a
  benchmark index (which includes the losers).
* **Handle delistings.** When a held stock stops trading, the backtest sells it at its last
  price plus a *delisting return* (``delisting_return``, default -30%: Shumway (1997) found
  about -30% for NYSE/AMEX stocks delisted for performance reasons, worse on Nasdaq;
  takeovers are closer to 0). Without this, a dead stock would sit in the portfolio at its
  last price forever.
"""

from __future__ import annotations

import pandas as pd

GRACE_DAYS = 5          # prices ending this close to the end of the data are not a delisting


def ended(close: pd.DataFrame, grace: int = GRACE_DAYS) -> pd.Series:
    """Last trading day of every stock whose prices end before the data does."""
    last = close.apply(lambda s: s.last_valid_index())
    if len(close.index) <= grace:
        return last.iloc[:0]
    cutoff = close.index[-1 - grace]
    return last[last.notna() & (last < cutoff)].sort_values()


def report(close: pd.DataFrame) -> dict:
    """How many stocks disappear from the data, and what that means."""
    gone = ended(close)
    first = close.apply(lambda s: s.first_valid_index())
    late = int((first > close.index[min(5, len(close.index) - 1)]).sum())
    n = int(close.shape[1])
    if len(gone):
        verdict = (f"{len(gone)} of {n} stocks stop trading before the end of the data (delisted, merged or "
                   "missing), so the data includes some companies that disappeared. Their last trade gets "
                   "the delisting return in backtests.")
    else:
        verdict = (f"All {n} stocks trade until the end of the data: only survivors. Firms that went bust or "
                   "were taken over are missing, so absolute returns are inflated. Judge a portfolio by how it "
                   "does against equal weight of the same stocks (same bias) and against an index.")
    return {"stocks": n, "ended": int(len(gone)), "listed_later": late, "only_survivors": not len(gone),
            "ended_on": {t: str(d.date()) for t, d in gone.items()}, "verdict": verdict}
