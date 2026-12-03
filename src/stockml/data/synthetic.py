"""A synthetic stock market with a *known* answer.

Real markets give you no ground truth, so it is hard to tell whether a model
failed because there is nothing to find or because the model is broken. This
generator plants three effects whose strength you control:

1. **Factor structure** - every stock moves with the market and its sector
   (this is co-movement on the *same* day, which is NOT predictable).
2. **Lead-lag** - a few "leader" stocks move first; the other stocks in their
   sector follow one day later. This is exactly the kind of cross-stock signal
   an attention layer across stocks should discover.
3. **Short-term reversal** - each stock partly gives back yesterday's own
   idiosyncratic move.

If a model cannot find these effects here, it will not find subtler ones in
real data. The true leader -> follower map is returned so the dashboard can
compare it with the learned attention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stockml.config import SyntheticConfig


def make_synthetic_market(cfg: SyntheticConfig) -> tuple[pd.DataFrame, dict]:
    """Return (long OHLCV frame, ground-truth metadata)."""
    rng = np.random.default_rng(cfg.seed)
    n, t = cfg.n_stocks, cfg.n_days
    tickers = [f"SYN{i:02d}" for i in range(n)]
    sector = np.arange(n) % cfg.n_sectors

    # Market factor with volatility regimes (calm / stressed) so the data has
    # volatility clustering like real returns.
    regime_vol = np.where(rng.random(t) < 0.9, 0.008, 0.02)
    regime_vol = pd.Series(regime_vol).rolling(20, min_periods=1).mean().to_numpy()
    market = 0.0003 + regime_vol * rng.standard_normal(t)

    sector_factor = 0.006 * rng.standard_normal((t, cfg.n_sectors))
    beta = rng.uniform(0.7, 1.3, n)
    idio = 0.012 * rng.standard_normal((t, n))

    # The first stock of each sector (up to n_leaders) is that sector's leader.
    leaders = {}
    for s in range(min(cfg.n_leaders, cfg.n_sectors)):
        members = np.where(sector == s)[0]
        if len(members) < 2:
            continue
        leaders[int(members[0])] = [int(m) for m in members[1:]]

    returns = beta * market[:, None] + sector_factor[:, sector] + idio
    for leader, followers in leaders.items():
        # Followers react today to the leader's idiosyncratic move of yesterday.
        returns[1:, followers] += cfg.lead_strength * idio[:-1, [leader]]
    returns[1:] -= cfg.reversal_strength * idio[:-1]

    close = 100 * np.exp(np.cumsum(returns, axis=0))
    prev_close = np.vstack([close[:1], close[:-1]])
    open_ = prev_close * np.exp(0.003 * rng.standard_normal((t, n)))
    spread = np.abs(0.006 * rng.standard_normal((t, n)))
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    volume = np.exp(14 + 20 * np.abs(returns) + 0.3 * rng.standard_normal((t, n)))

    dates = pd.bdate_range("2015-01-01", periods=t)
    frames = []
    for i, ticker in enumerate(tickers):
        frame = pd.DataFrame({
            "date": dates, "ticker": ticker,
            "open": open_[:, i], "high": high[:, i], "low": low[:, i],
            "close": close[:, i], "volume": volume[:, i],
        })
        # Two stocks "list" later, so the pipeline has to handle missing data.
        if i in (n - 1, n - 2):
            frame = frame.iloc[200:]
        frames.append(frame)

    truth = {
        "leaders": {tickers[k]: [tickers[f] for f in v] for k, v in leaders.items()},
        "sector": {tickers[i]: int(sector[i]) for i in range(n)},
        "lead_strength": cfg.lead_strength,
        "reversal_strength": cfg.reversal_strength,
    }
    return pd.concat(frames, ignore_index=True), truth
