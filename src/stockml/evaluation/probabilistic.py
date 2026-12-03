"""How good is a forecast *distribution*? (Scores for ``Distribution`` forecasts.)

A ranking model is judged by its rank IC. A distribution model makes a richer claim
("tomorrow's return is around +0.05%, give or take 2%, with fat tails"), so it is
judged with scores for whole distributions:

* **NLL** (negative log-likelihood): how surprised the model was by what happened,
  averaged. Lower is better. This is what the models are trained on.
* **CRPS** (continuous ranked probability score): the average distance between the
  forecast distribution and the outcome, in return units. Lower is better; for a
  forecast without spread it equals the absolute error. Less sensitive to the
  occasional extreme day than NLL. (Gneiting & Raftery 2007.)
* **Coverage**: a 90% interval should contain about 90% of outcomes. Fewer means the
  model is over-confident (too narrow), more means it is too cautious.
* **PIT histogram**: the forecast probability of an outcome at or below what happened
  ("probability integral transform"). For a calibrated model these values are spread
  evenly between 0 and 1: a U shape means too narrow, a hump means too wide, a slope
  means a biased centre.
* **VaR exceedances**: how often the return fell below the predicted 5% (or 1%) worst
  case. Should be about 5% (1%) of days; this is how banks test their risk models.
* **Volatility rank IC**: does the model know *which* stocks will move most? The daily
  rank correlation between the predicted spread and the size of the actual move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats

from stockml.models.base import Distribution

COVERAGE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]


def _is_normal(df: np.ndarray) -> np.ndarray:
    return ~np.isfinite(df) | (df > 1e4)


def log_likelihood(y, loc, scale, df) -> np.ndarray:
    normal = _is_normal(df)
    out = np.empty_like(y, dtype=float)
    out[normal] = stats.norm.logpdf(y[normal], loc[normal], scale[normal])
    t = ~normal
    out[t] = stats.t.logpdf(y[t], df[t], loc[t], scale[t])
    return out


def cdf(y, loc, scale, df) -> np.ndarray:
    normal = _is_normal(df)
    out = np.empty_like(y, dtype=float)
    out[normal] = stats.norm.cdf(y[normal], loc[normal], scale[normal])
    t = ~normal
    out[t] = stats.t.cdf(y[t], df[t], loc[t], scale[t])
    return out


def crps(y, loc, scale, df) -> np.ndarray:
    """Closed-form CRPS of a (Student-t or normal) forecast for outcome y."""
    z = (y - loc) / scale
    out = np.empty_like(z, dtype=float)
    normal = _is_normal(df)
    zn = z[normal]
    out[normal] = zn * (2 * stats.norm.cdf(zn) - 1) + 2 * stats.norm.pdf(zn) - 1 / np.sqrt(np.pi)
    t = ~normal
    nu = np.maximum(df[t], 1.0 + 1e-6)  # the CRPS needs a finite mean: df > 1
    zt = z[t]
    out[t] = (zt * (2 * stats.t.cdf(zt, nu) - 1)
              + 2 * stats.t.pdf(zt, nu) * (nu + zt ** 2) / (nu - 1)
              - 2 * np.sqrt(nu) * special.beta(0.5, nu - 0.5) / ((nu - 1) * special.beta(0.5, nu / 2) ** 2))
    return out * scale


def evaluate_distribution(dist: Distribution, y: np.ndarray, mask: np.ndarray,
                          dates: pd.DatetimeIndex) -> dict:
    """Scores, calibration tables and daily series for one split.

    ``y`` are the realised next-day returns (days, N); ``mask`` marks the stocks that exist.
    """
    df_full = np.broadcast_to(np.asarray(dist.df, dtype=float), y.shape)
    valid = mask & np.isfinite(dist.loc) & np.isfinite(dist.scale) & (dist.scale > 0)
    yy, loc, scale, df = y[valid], dist.loc[valid], dist.scale[valid], df_full[valid]

    nll = -log_likelihood(yy, loc, scale, df)
    score = crps(yy, loc, scale, df)
    pit = cdf(yy, loc, scale, df)
    std = Distribution(loc, scale, df).std

    coverage = pd.DataFrame({
        "nominal": COVERAGE_LEVELS,
        "observed": [float(np.mean(np.abs(pit - 0.5) <= level / 2)) for level in COVERAGE_LEVELS],
    })
    counts, _ = np.histogram(pit, bins=20, range=(0, 1))
    pit_hist = pd.DataFrame({"bin": (np.arange(20) + 0.5) / 20, "density": counts / max(len(pit), 1) * 20})

    # daily series (for charts over time)
    day_index = np.nonzero(valid)[0]
    frame = pd.DataFrame({
        "day": day_index, "nll": nll, "crps": score, "pred_std": std,
        "abs_error": np.abs(yy - loc), "below_var5": pit < 0.05, "below_var1": pit < 0.01,
        "sq_return": (yy - loc) ** 2,
    })
    daily = frame.groupby("day").agg(
        nll=("nll", "mean"), crps=("crps", "mean"), pred_std=("pred_std", "mean"),
        realised_std=("sq_return", lambda v: float(np.sqrt(v.mean()))),
        var5_exceed=("below_var5", "mean"), var1_exceed=("below_var1", "mean"),
    )
    daily.index = dates[daily.index]
    daily.index.name = "date"

    # volatility rank IC: per day, rank correlation of predicted std and |actual - centre|
    vol_ic = []
    for _, group in frame.groupby("day"):
        if len(group) >= 5:
            vol_ic.append(stats.spearmanr(group["pred_std"], group["abs_error"]).statistic)
    vol_ic = np.array([v for v in vol_ic if np.isfinite(v)])

    summary = {
        "nll": float(nll.mean()),
        "crps_bps": float(score.mean() * 1e4),
        "coverage_50": float(coverage.loc[coverage.nominal == 0.5, "observed"].iloc[0]),
        "coverage_90": float(coverage.loc[coverage.nominal == 0.9, "observed"].iloc[0]),
        "var5_exceed": float(np.mean(pit < 0.05)),
        "var1_exceed": float(np.mean(pit < 0.01)),
        "vol_rank_ic": float(vol_ic.mean()) if len(vol_ic) else float("nan"),
        "vol_rank_ic_tstat": float(vol_ic.mean() / vol_ic.std() * np.sqrt(len(vol_ic)))
        if len(vol_ic) > 2 and vol_ic.std() > 0 else float("nan"),
        "pred_std_mean": float(std.mean()),
        "realised_std": float(np.sqrt(np.mean((yy - loc) ** 2))),
        "median_df": float(np.median(df)) if np.isfinite(df).any() else float("inf"),
    }
    return {"summary": summary, "coverage": coverage, "pit": pit_hist, "daily": daily.reset_index()}


def distribution_frame(dist: Distribution, data, split: str) -> pd.DataFrame:
    """Long table (date, ticker, loc, scale, df, label) of the forecasts that can be scored."""
    days = data.splits[split]
    n = data.n_stocks
    frame = pd.DataFrame({
        "date": np.repeat(data.dates[days], n),
        "ticker": np.tile(data.tickers, len(days)),
        "loc": dist.loc.reshape(-1).astype(np.float32),
        "scale": dist.scale.reshape(-1).astype(np.float32),
        "df": np.broadcast_to(np.asarray(dist.df, dtype=float), dist.loc.shape).reshape(-1).astype(np.float32),
        "label": data.label_raw[days].reshape(-1),
        "valid": data.mask[days].reshape(-1),
    })
    keep = frame["valid"] & np.isfinite(frame["loc"]) & np.isfinite(frame["scale"])
    return frame[keep].drop(columns="valid").reset_index(drop=True)
