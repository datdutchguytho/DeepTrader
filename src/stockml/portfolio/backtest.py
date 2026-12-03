"""Replay a period day by day with the optimised portfolio and simple comparisons.

Each day:
  * on a rebalance day, every portfolio moves to its new target weights and pays
    ``cost_bps`` on everything it trades (selling 2% of A and buying 2% of B = 4% traded);
  * the portfolio earns ``sum(weight x next-day return)``;
  * weights drift with prices until the next rebalance (a stock that rose now weighs more).

Comparisons built from the same signal, with the same rebalancing and costs, show what
the optimiser adds:
  * long_only : ``top`` (equal weights in the top ``top_frac`` of stocks) and
                ``equal_weight`` (all stocks equally: the "market");
  * long_short: ``top_bottom`` (long the top, short the bottom ``top_frac``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.portfolio import signals
from stockml.portfolio.config import PortfolioConfig
from stockml.portfolio.optimizer import optimise
from stockml.portfolio.risk import FactorVAERisk, RiskModel, pca_risk

TRADING_DAYS = 252


class Book:
    """The holdings of one portfolio, as weights (fractions of its value) per ticker."""

    def __init__(self):
        self.weights = pd.Series(dtype=float)

    def rebalance(self, target: pd.Series) -> float:
        """Move to ``target``; return the turnover (sum of absolute weight changes)."""
        tickers = self.weights.index.union(target.index)
        change = target.reindex(tickers, fill_value=0.0) - self.weights.reindex(tickers, fill_value=0.0)
        self.weights = target[target != 0]
        return float(change.abs().sum())

    def earn(self, next_returns: pd.Series) -> float:
        """Return of the day; then let the weights drift with the prices."""
        r = next_returns.reindex(self.weights.index).fillna(0.0)
        gross = float((self.weights * r).sum())
        self.weights = self.weights * (1 + r) / (1 + gross)
        return gross


def performance(daily: pd.Series) -> dict[str, float]:
    wealth = (1 + daily).cumprod()
    vol = daily.std() * np.sqrt(TRADING_DAYS)
    return {
        "annual_return": float(daily.mean() * TRADING_DAYS),
        "annual_volatility": float(vol),
        "sharpe": float(daily.mean() * TRADING_DAYS / vol) if vol > 0 else float("nan"),
        "max_drawdown": float((wealth / wealth.cummax() - 1).min()),
        "total_return": float(wealth.iloc[-1] - 1) if len(wealth) else float("nan"),
    }


def relative(portfolio: pd.Series, benchmark: pd.Series) -> dict[str, float]:
    """How a portfolio compares with a benchmark (daily returns, same days).

    * excess return: portfolio minus benchmark, per year;
    * beta: how much the portfolio moves when the benchmark moves 1% (regression slope);
    * alpha: return per year not explained by beta x benchmark (Jensen's alpha, no risk-free rate);
    * tracking error: volatility of the difference; information ratio = excess / tracking error;
    * up / down capture: average portfolio return on the benchmark's up (down) days, as a
      share of the benchmark's: > 100% up and < 100% down is what you want.
    """
    both = pd.concat([portfolio, benchmark], axis=1).dropna()
    p, b = both.iloc[:, 0], both.iloc[:, 1]
    var = b.var()
    beta = float(p.cov(b) / var) if var > 0 else float("nan")
    diff = p - b
    te = diff.std() * np.sqrt(TRADING_DAYS)
    up, down = b > 0, b < 0
    return {
        "excess_return": float(diff.mean() * TRADING_DAYS),
        "beta": beta,
        "alpha": float((p.mean() - beta * b.mean()) * TRADING_DAYS),
        "correlation": float(p.corr(b)),
        "tracking_error": float(te),
        "information_ratio": float(diff.mean() * TRADING_DAYS / te) if te > 0 else float("nan"),
        "up_capture": float(p[up].mean() / b[up].mean()) if up.any() else float("nan"),
        "down_capture": float(p[down].mean() / b[down].mean()) if down.any() else float("nan"),
        "days_beating": float((diff > 0).mean()),
    }


def add_benchmarks(daily: pd.DataFrame, tickers: list[str]) -> list[str]:
    """Add each benchmark's return (``<TICKER>_net`` = ``_gross``, no trading) to ``daily``."""
    from stockml.data.benchmarks import next_day_returns

    added = []
    for ticker in tickers:
        name = ticker.upper()
        r = next_day_returns(name, pd.DatetimeIndex(daily["date"]))
        missing = float(r.isna().mean())
        if missing > 0.05:
            raise ValueError(f"Benchmark {name} has no prices for {missing:.0%} of the backtest days "
                             f"({daily['date'].min().date()} -> {daily['date'].max().date()}). Update it on "
                             "the Data page.")
        r = r.fillna(0.0).to_numpy()
        daily[f"{name}_gross"] = daily[f"{name}_net"] = r
        daily[f"{name}_turnover"] = daily[f"{name}_cost"] = 0.0
        added.append(name)
    return added


def simple_target(signal: pd.Series, style: str, top_frac: float, which: str) -> pd.Series:
    """Weights of the comparison portfolios."""
    signal = signal.dropna()
    n = max(1, int(round(len(signal) * top_frac)))
    ranked = signal.sort_values(ascending=False)
    if which == "equal_weight":
        return pd.Series(1.0 / len(signal), index=signal.index)
    top = pd.Series(1.0 / n, index=ranked.index[:n])
    if style == "long_only":
        return top
    return pd.concat([top, pd.Series(-1.0 / n, index=ranked.index[-n:])])


def run_portfolio(exp_dir: Path, cfg: PortfolioConfig) -> Path:
    exp_dir = Path(exp_dir)
    out = exp_dir / "portfolios" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    write_progress(out, "preparing", 0, 1)
    if not cfg.models:
        raise ValueError("Choose at least one model.")

    # --- expected returns ----------------------------------------------------------
    print(f"Blending {', '.join(cfg.models)} ...", flush=True)
    signal = signals.blended_signal(exp_dir, cfg.models, cfg.split, cfg.confidence, cfg.smoothing_halflife)
    if cfg.last_days > 0:
        signal = signal.iloc[-cfg.last_days:]   # smoothing above still used the days before
        print(f"Backtesting the last {len(signal)} trading days: {signal.index[0].date()} -> "
              f"{signal.index[-1].date()}", flush=True)
    next_returns = signals.labels(exp_dir, cfg.models[0], cfg.split).reindex(index=signal.index)

    valid_signal = signals.blended_signal(exp_dir, cfg.models, "valid", cfg.confidence, cfg.smoothing_halflife)
    ic_valid = signals.rank_ic(valid_signal, signals.labels(exp_dir, cfg.models[0], "valid"))
    # The weights are held for `rebalance_every` days, but a daily signal fades: use the
    # average IC over the holding period (measured on the validation period), not day 1's.
    ic_hold = ic_valid
    if cfg.rebalance_every > 1 and cfg.ic is None:
        from stockml.portfolio.advisor import ic_by_horizon, prices_wide
        decay = ic_by_horizon(exp_dir, cfg.models, cfg.rebalance_every, prices_wide(exp_dir))
        ic_hold = float(decay.mean())
        print(f"IC per day over a {cfg.rebalance_every}-day holding period: {ic_hold:+.4f} "
              f"(day 1: {decay[0]:+.4f}, last day: {decay[-1]:+.4f})", flush=True)
    ic_used = float(np.clip(cfg.ic if cfg.ic is not None else ic_hold, 0.0, 0.2))
    print(f"Validation rank IC of the blend: {ic_valid:+.4f}; using IC = {ic_used:.4f}"
          + ("  (no evidence of skill: the optimiser will only minimise risk)" if ic_used == 0 else ""), flush=True)

    realized = signals.realized_volatility(exp_dir)
    vol = realized.reindex(index=signal.index, columns=signal.columns)
    if cfg.vol_source != "realized":
        forecast = signals.model_volatility(exp_dir, cfg.vol_source, cfg.split)
        vol = forecast.reindex(index=signal.index, columns=signal.columns).combine_first(vol)
    alpha = ic_used * vol * signal

    # --- risk model ------------------------------------------------------------------
    prices = pd.read_parquet(exp_dir / "prices.parquet")
    past_returns = prices.pivot(index="date", columns="ticker", values="close").sort_index().pct_change(fill_method=None)
    factorvae = FactorVAERisk(exp_dir, cfg.split) if cfg.risk_model == "factorvae" else None

    def risk_for(date, tickers: list[str]) -> RiskModel:
        if factorvae is not None:
            return factorvae(date, tickers)
        return pca_risk(past_returns, date, tickers, vol.loc[date, tickers], cfg.n_factors, cfg.risk_window)

    # --- day by day ------------------------------------------------------------------
    cost_rate = cfg.cost_bps / 1e4
    names = ["optimised", *(["top", "equal_weight"] if cfg.style == "long_only" else ["top_bottom"])]
    books = {name: Book() for name in names}
    rows, holdings = [], []
    dates = signal.index
    rebalance_days = set(range(0, len(dates), cfg.rebalance_every))
    ex_ante_vol, started = np.nan, time.time()

    for i, date in enumerate(dates):
        row = {"date": date}
        if i in rebalance_days:
            usable = alpha.loc[date].dropna().index.intersection(vol.loc[date].dropna().index)
            tickers = list(usable)
            if cfg.style == "long_only" and cfg.max_weight * len(tickers) < 1:
                raise ValueError(f"max_weight {cfg.max_weight} is too small for {len(tickers)} stocks: "
                                 f"they cannot add up to 100%. Use at least {1 / len(tickers):.3f}.")
            risk = risk_for(date, tickers)
            current = books["optimised"].weights.reindex(tickers).fillna(0.0).to_numpy()
            weights = optimise(alpha.loc[date, tickers].to_numpy(), risk, current, cfg.style, cfg.max_weight,
                               cfg.risk_aversion, cost_rate, cfg.rebalance_every, cfg.gross_exposure)
            target = pd.Series(weights, index=tickers)
            ex_ante_vol = np.sqrt(risk.variance(weights))
            holdings += [{"date": date, "ticker": t, "weight": w} for t, w in target[target != 0].items()]

            for name, book in books.items():
                new = target if name == "optimised" else simple_target(signal.loc[date, tickers], cfg.style,
                                                                        cfg.top_frac, name)
                turnover = book.rebalance(new)
                row[f"{name}_turnover"] = turnover
                row[f"{name}_cost"] = turnover * cost_rate

            done = len([d for d in rebalance_days if d <= i])
            write_progress(out, "running", done, len(rebalance_days), time.time() - started)
            if done % 10 == 0 or done == len(rebalance_days):
                print(f"  rebalance {done}/{len(rebalance_days)} ({date.date()}): {int((target != 0).sum())} "
                      f"positions, predicted volatility {ex_ante_vol * np.sqrt(TRADING_DAYS):.1%} a year", flush=True)

        for name, book in books.items():
            gross = book.earn(next_returns.loc[date])
            row[f"{name}_gross"] = gross
            row[f"{name}_net"] = gross - row.get(f"{name}_cost", 0.0)
        optimised = books["optimised"].weights
        row["positions"] = int((optimised.abs() > 1e-4).sum())
        row["top10_share"] = float(optimised.abs().nlargest(10).sum() / max(optimised.abs().sum(), 1e-12))
        row["long"] = float(optimised[optimised > 0].sum())
        row["short"] = float(-optimised[optimised < 0].sum())
        row["ex_ante_vol"] = ex_ante_vol
        rows.append(row)

    daily = pd.DataFrame(rows).fillna({f"{n}_{c}": 0.0 for n in names for c in ("turnover", "cost")})
    benchmarks = add_benchmarks(daily, cfg.benchmarks)
    daily.to_parquet(out / "daily.parquet")
    pd.DataFrame(holdings).to_parquet(out / "weights.parquet")

    summary = {"ic_validation": ic_valid, "ic_holding_period": ic_hold, "ic_used": ic_used, "strategies": {}}
    for name in names:
        stats = performance(daily[f"{name}_net"])
        stats["gross_annual_return"] = float(daily[f"{name}_gross"].mean() * TRADING_DAYS)
        stats["turnover_per_year"] = float(daily[f"{name}_turnover"].sum() / len(daily) * TRADING_DAYS)
        stats["cost_per_year"] = float(daily[f"{name}_cost"].sum() / len(daily) * TRADING_DAYS)
        summary["strategies"][name] = stats
    for name in benchmarks:
        summary["strategies"][name] = {**performance(daily[f"{name}_net"]), "gross_annual_return":
                                        float(daily[f"{name}_net"].mean() * TRADING_DAYS),
                                        "turnover_per_year": 0.0, "cost_per_year": 0.0}
    summary["benchmarks"] = benchmarks
    summary["relative"] = [{"portfolio": name, "benchmark": bench, **relative(daily[f"{name}_net"],
                                                                             daily[f"{bench}_net"])}
                           for bench in benchmarks for name in names]
    summary["period"] = {"start": str(dates[0].date()), "end": str(dates[-1].date()), "days": len(dates)}
    summary["optimised"] = {
        "average_positions": float(daily["positions"].mean()),
        "predicted_volatility": float(daily["ex_ante_vol"].mean() * np.sqrt(TRADING_DAYS)),
        "realised_volatility": summary["strategies"]["optimised"]["annual_volatility"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_progress(out, "done", 1, 1, time.time() - started)
    s = summary["strategies"]["optimised"]
    print(f"Done: optimised net Sharpe {s['sharpe']:.2f}, return {s['annual_return']:.1%} a year, "
          f"turnover {s['turnover_per_year']:.1f}x a year", flush=True)
    return out


def write_progress(out: Path, state: str, done: int, total: int, elapsed: float = 0.0) -> None:
    tmp = out / "progress.tmp"
    tmp.write_text(json.dumps({"state": state, "done": done, "total": total, "elapsed": elapsed,
                               "updated": time.time()}))
    tmp.replace(out / "progress.json")
