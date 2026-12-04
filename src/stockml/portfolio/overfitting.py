"""How much of a good result is luck? Deflated Sharpe ratio and trial counting.

Try enough strategies and one of them will look good by chance. Bailey & López de Prado
(2014) correct for that:

* **Probabilistic Sharpe ratio** PSR(SR*): the probability that the true Sharpe ratio is
  above SR*, given the measured one, the number of days and the skew and fat tails of the
  returns (both make a measured Sharpe less reliable)::

      PSR = Φ( (SR - SR*) sqrt(T - 1) / sqrt(1 - γ3 SR + (γ4 - 1)/4 SR²) )

  (SR per day, γ3 skewness, γ4 kurtosis, 3 for a normal distribution).

* **Deflated Sharpe ratio** DSR = PSR(SR*) with SR* the best Sharpe you would expect from
  N strategies that all have no skill::

      SR* = sqrt(V) ((1 - γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)))

  V is the variance of the Sharpe ratios of the trials over the same days (1/T when there are
  too few), γ = 0.5772 (Euler–Mascheroni).

Every backtest records its portfolios in ``portfolios/_trials.jsonl``. Running the same
settings again is not a new trial; deleting a backtest does not remove its trials — what
was tried still counts. N is the number of distinct trials on the same period (split).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329
TRIALS_FILE = "_trials.jsonl"
MIN_SPREAD_TRIALS = 5
NOT_SETTINGS = {"name", "benchmarks", "each_model", "extra"}      # don't change a portfolio's result


def sharpe_moments(returns) -> dict[str, float]:
    """Daily Sharpe ratio, skewness, kurtosis (normal = 3) and number of days."""
    r = pd.Series(returns, dtype=float).dropna()
    sd = r.std()
    return {"sr": float(r.mean() / sd) if sd > 0 else 0.0, "skew": float(stats.skew(r)) if len(r) > 2 else 0.0,
            "kurt": float(stats.kurtosis(r, fisher=False)) if len(r) > 3 else 3.0, "days": int(len(r))}


def probabilistic_sharpe(sr: float, days: int, skew: float = 0.0, kurt: float = 3.0, threshold: float = 0.0) -> float:
    """Probability that the true daily Sharpe ratio is above ``threshold``."""
    if days < 2:
        return float("nan")
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    return float(stats.norm.cdf((sr - threshold) * np.sqrt(days - 1) / np.sqrt(max(denom, 1e-12))))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Best daily Sharpe ratio expected from ``n_trials`` strategies without skill."""
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    n = float(n_trials)
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
                                          + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e))))


def deflated_sharpe(returns, trial_srs, n_trials: int | None = None) -> dict[str, float]:
    """PSR against 0 and against the luck threshold of all trials (daily Sharpe ratios).

    ``trial_srs``: Sharpe ratios of trials over the *same days* (their spread is V);
    ``n_trials``: how many were tried in all on this period (default: ``len(trial_srs)``).
    With fewer than ``MIN_SPREAD_TRIALS`` same-day trials (a backtest's own blend, top and equal
    weight are too alike to measure a spread) 1/T is used: the variance of a measured Sharpe
    ratio when there is no skill.
    """
    m = sharpe_moments(returns)
    trial_srs = np.asarray([s for s in trial_srs if np.isfinite(s)], dtype=float)
    n = max(int(n_trials) if n_trials is not None else len(trial_srs), 1)
    var = float(trial_srs.var(ddof=1)) if len(trial_srs) >= MIN_SPREAD_TRIALS else 1.0 / max(m["days"], 2)
    threshold = expected_max_sharpe(n, var)
    return {"psr": probabilistic_sharpe(m["sr"], m["days"], m["skew"], m["kurt"]),
            "dsr": probabilistic_sharpe(m["sr"], m["days"], m["skew"], m["kurt"], threshold),
            "trials": int(n), "luck_sharpe": float(threshold * np.sqrt(252)),
            "skew": m["skew"], "kurt": m["kurt"]}


def deflate(returns, dates, tried: pd.DataFrame) -> dict[str, float]:
    """Deflated Sharpe of one portfolio against the trial log of its period."""
    dates = pd.to_datetime(pd.Series(dates))
    same = tried[(tried["start"] == str(dates.min().date())) & (tried["end"] == str(dates.max().date()))]
    return deflated_sharpe(returns, same["sr"].to_numpy(), n_trials=len(tried))


# ----------------------------------------------------------------- trial log --

COMPARISON_SETTINGS = {"split", "last_days", "rebalance_every", "budget", "cost_bps", "fee_per_trade",
                       "home_currency", "stock_currency", "fx_cost_bps"}


def _settings_hash(config: dict, portfolio: str) -> str:
    """Only the settings that change this portfolio's result: same key = same trial."""
    kept = {k: v for k, v in sorted(config.items()) if k not in NOT_SETTINGS}
    if portfolio == "equal_weight":
        kept = {k: v for k, v in kept.items() if k in COMPARISON_SETTINGS}
    elif portfolio == "top":
        kept = {k: v for k, v in kept.items() if k in COMPARISON_SETTINGS | {"models", "top_frac", "confidence",
                                                                             "auto_select", "min_t"}}
    elif portfolio != "optimised":                     # a model alone: the blend doesn't matter
        kept = {k: v for k, v in kept.items() if k not in ("models", "auto_select", "min_t")}
    return hashlib.sha1(json.dumps([portfolio, kept], sort_keys=True, default=str).encode()).hexdigest()[:12]


def record_trials(exp_dir: Path, config: dict, daily: pd.DataFrame, portfolios: list[str]) -> None:
    """Add each traded portfolio of a finished backtest to the experiment's trial log."""
    path = Path(exp_dir) / "portfolios" / TRIALS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(daily["date"])
    with path.open("a", encoding="utf-8") as f:
        for name in portfolios:
            m = sharpe_moments(daily[f"{name}_net"])
            f.write(json.dumps({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "backtest": config.get("name"), "portfolio": name,
                "split": config.get("split"), "start": str(dates.min().date()), "end": str(dates.max().date()),
                "key": _settings_hash(config, name), "sr": m["sr"], "days": m["days"]}) + "\n")


def _backfill(exp_dir: Path) -> None:
    """Add finished backtests made before the trial log existed (or missing from it)."""
    root = Path(exp_dir) / "portfolios"
    path = root / TRIALS_FILE
    logged = set()
    if path.exists():
        logged = {json.loads(line)["backtest"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    for folder in sorted(root.iterdir()) if root.exists() else []:
        if folder.name in logged or not (folder / "summary.json").exists() or not (folder / "daily.parquet").exists():
            continue
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            daily = pd.read_parquet(folder / "daily.parquet")
            traded = [n for n in summary.get("strategies", {}) if n not in summary.get("benchmarks", [])
                      and f"{n}_net" in daily]
            record_trials(exp_dir, {**config, "name": folder.name}, daily, traded)
        except (OSError, ValueError, KeyError):
            continue


def trials(exp_dir: Path, split: str | None = None) -> pd.DataFrame:
    """Distinct trials (latest of each settings key), optionally on one period."""
    _backfill(exp_dir)
    path = Path(exp_dir) / "portfolios" / TRIALS_FILE
    columns = ["time", "backtest", "portfolio", "split", "start", "end", "key", "sr", "days"]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
    if split is not None:
        table = table[table["split"] == split]
    return table.drop_duplicates(["key", "start", "end"], keep="last").reset_index(drop=True)


def deflate_backtest(exp_dir: Path, config: dict, daily: pd.DataFrame, portfolios: list[str]) -> dict[str, dict]:
    """Deflated Sharpe of each portfolio, counting every trial on the same period."""
    tried = trials(exp_dir, config.get("split"))
    return {name: deflate(daily[f"{name}_net"], daily["date"], tried) for name in portfolios}


def expected_best_tstat(n_models: int) -> float:
    """The best IC t-statistic you'd expect from ``n_models`` models with no skill at all."""
    return expected_max_sharpe(n_models, 1.0)
