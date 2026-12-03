"""Replay a period: the Optimiser's decision on every rebalance day, in money.

Start with ``budget`` in cash. On every rebalance day (every ``rebalance_every`` trading
days) the backtest asks the Optimiser exactly what it would advise on that day, given the
current holdings and cash: the same expected returns, risk model, risk limit (volatility or
CVaR), proportional costs, fixed fee per trade, whole shares and cash. It then trades at
that day's close and pays the costs. Between rebalance days nothing is traded: the holdings
simply move with the prices.

The value of the account each day gives the daily returns, before and after costs.

Comparisons, built from the same signal and charged the same proportional costs and fixed
fees (a fee for each stock bought or sold, not for small top-ups back to equal weights):
  * ``top``         : equal weights in the top ``top_frac`` of the signal;
  * ``equal_weight``: all stocks with a forecast, equally weighted (the "market");
  * benchmarks      : index funds such as SPY, bought and held (no costs).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.portfolio.advisor import Context, Trader, simulate
from stockml.portfolio.config import PortfolioConfig

TRADING_DAYS = 252


class Book:
    """The holdings of one portfolio, as weights (fractions of its value) per ticker."""

    def __init__(self):
        self.weights = pd.Series(dtype=float)

    def rebalance(self, target: pd.Series) -> tuple[float, int]:
        """Move to ``target``; return the turnover (sum of absolute weight changes) and the
        number of stocks bought or sold completely (each pays the fixed fee)."""
        tickers = self.weights.index.union(target.index)
        change = target.reindex(tickers, fill_value=0.0) - self.weights.reindex(tickers, fill_value=0.0)
        before, after = set(self.weights.index[self.weights != 0]), set(target.index[target != 0])
        self.weights = target[target != 0]
        return float(change.abs().sum()), len(before ^ after)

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


def simple_target(signal: pd.Series, top_frac: float, which: str) -> pd.Series:
    """Weights of the comparison portfolios."""
    signal = signal.dropna()
    if which == "equal_weight":
        return pd.Series(1.0 / len(signal), index=signal.index)
    n = max(1, int(round(len(signal) * top_frac)))
    return pd.Series(1.0 / n, index=signal.sort_values(ascending=False).index[:n])


def run_portfolio(exp_dir: Path, cfg: PortfolioConfig) -> Path:
    exp_dir = Path(exp_dir)
    out = exp_dir / "portfolios" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    write_progress(out, "preparing", 0, 1)
    if not cfg.models:
        raise ValueError("Choose at least one model.")

    s = cfg.advisor_settings()
    print(f"Preparing {', '.join(cfg.models)} ({s.method}) ...", flush=True)
    context = Context(exp_dir, s, splits=(cfg.split,))
    print(f"IC of the blend on the validation period: next day {context.ic_next_day:+.4f}, summed over a "
          f"{cfg.rebalance_every}-day holding period {context.cumulative_ic:.4f}", flush=True)
    dates = context.signal.index
    if cfg.last_days > 0:
        dates = dates[-cfg.last_days:]
    print(f"Backtest {dates[0].date()} -> {dates[-1].date()} ({len(dates)} trading days), "
          f"start {cfg.budget:,.0f}", flush=True)

    close = context.close.ffill()              # a missing day keeps the last price
    next_close = close.shift(-1).fillna(close)
    next_returns = next_close / close - 1
    cost_rate = cfg.cost_bps / 1e4

    shares, cash = pd.Series(dtype=float), float(cfg.budget)
    names = ["optimised", "top", "equal_weight"]
    books = {name: Book() for name in names[1:]}
    money = {name: float(cfg.budget) for name in names[1:]}      # to charge the comparisons fixed fees
    rows, holdings = [], []
    rebalance_days = list(range(0, len(dates), cfg.rebalance_every))
    ex_ante_vol, started = np.nan, time.time()

    for i, date in enumerate(dates):
        price, price_next = close.loc[date], next_close.loc[date]
        value = float((shares * price.reindex(shares.index)).sum()) + cash
        row = {"date": date, "optimised_turnover": 0.0, "optimised_cost": 0.0, "optimised_trades": 0, "fees": 0.0}
        if i % cfg.rebalance_every == 0:
            market = context.market(date, held=list(shares.index))
            in_market = shares.reindex(market.tickers).fillna(0.0)
            outside = shares.drop(market.tickers, errors="ignore")   # no forecast that day: keep as is
            scenarios = simulate(market, s.horizon_days, s.scenarios, s.seed + i) \
                if s.method == "probabilistic" else None
            trader = Trader(market, s, in_market.to_numpy(), cash, scenarios)
            choice = trader.choice("rebalance", trader.cost_aware())
            traded = float((np.abs(choice.shares - in_market.to_numpy()) * market.price).sum())
            row.update(optimised_turnover=traded / value, optimised_cost=choice.cost / value,
                       optimised_trades=choice.trades, fees=choice.cost)
            cash = choice.cash
            new = pd.Series(choice.shares, index=market.tickers)
            shares = pd.concat([outside, new[new > 0]])
            ex_ante_vol = float(np.sqrt(market.risk.variance(choice.weights)))
            after = float((shares * price.reindex(shares.index)).sum()) + cash
            holdings += [{"date": date, "ticker": t, "shares": q, "weight": q * price[t] / after}
                         for t, q in shares.items()]

            for name, book in books.items():
                turnover, changed = book.rebalance(simple_target(market.signal, cfg.top_frac, name)
                                                   if name == "top" else
                                                   simple_target(context.signal.loc[date], cfg.top_frac, name))
                row[f"{name}_turnover"] = turnover
                row[f"{name}_cost"] = turnover * cost_rate + changed * cfg.fee_per_trade / money[name]
                row[f"{name}_trades"] = changed

            done = rebalance_days.index(i) + 1
            write_progress(out, "running", done, len(rebalance_days), time.time() - started)
            if done % 10 == 0 or done == len(rebalance_days) or cfg.rebalance_every >= 5:
                print(f"  {date.date()}: value {value:,.0f}, {choice.trades} trades (costs {choice.cost:,.2f}), "
                      f"{len(shares)} positions, cash {cash / value:.0%}", flush=True)

        # the optimised account, in money
        value_next = float((shares * price_next.reindex(shares.index)).sum()) + cash
        fees = row["fees"]
        row["optimised_net"] = value_next / value - 1
        row["optimised_gross"] = (value_next + fees) / value - 1
        row["value"] = value_next
        row["cash_share"] = cash / value_next if value_next > 0 else np.nan
        for name, book in books.items():
            gross = book.earn(next_returns.loc[date])
            row[f"{name}_gross"] = gross
            row[f"{name}_net"] = gross - row.get(f"{name}_cost", 0.0)
            money[name] *= 1 + row[f"{name}_net"]
        weights = shares * price_next.reindex(shares.index) / value_next if value_next > 0 else shares * 0
        row["positions"] = int((shares > 0).sum())
        row["top10_share"] = float(weights.nlargest(10).sum() / max(weights.sum(), 1e-12)) if len(weights) else 0.0
        row["long"], row["short"] = float(weights.sum()), 0.0
        row["ex_ante_vol"] = ex_ante_vol
        rows.append(row)

    daily = pd.DataFrame(rows).fillna({f"{n}_{c}": 0.0 for n in names for c in ("turnover", "cost", "trades")})
    benchmarks = add_benchmarks(daily, cfg.benchmarks)
    daily.to_parquet(out / "daily.parquet")
    pd.DataFrame(holdings).to_parquet(out / "weights.parquet")

    years = len(daily) / TRADING_DAYS
    summary = {"ic_validation": context.ic_next_day, "ic_holding_period": context.cumulative_ic,
               "ic_used": context.cumulative_ic, "strategies": {}}
    for name in names:
        stats = performance(daily[f"{name}_net"])
        stats["gross_annual_return"] = float(daily[f"{name}_gross"].mean() * TRADING_DAYS)
        stats["turnover_per_year"] = float(daily[f"{name}_turnover"].sum() / years)
        stats["cost_per_year"] = float(daily[f"{name}_cost"].sum() / years)
        stats["trades_per_year"] = float(daily[f"{name}_trades"].sum() / years)
        summary["strategies"][name] = stats
    for name in benchmarks:
        summary["strategies"][name] = {**performance(daily[f"{name}_net"]), "gross_annual_return":
                                        float(daily[f"{name}_net"].mean() * TRADING_DAYS),
                                        "turnover_per_year": 0.0, "cost_per_year": 0.0, "trades_per_year": 0.0}
    summary["benchmarks"] = benchmarks
    summary["relative"] = [{"portfolio": name, "benchmark": bench, **relative(daily[f"{name}_net"],
                                                                             daily[f"{bench}_net"])}
                           for bench in benchmarks for name in names]
    summary["period"] = {"start": str(dates[0].date()), "end": str(dates[-1].date()), "days": len(dates)}
    summary["optimised"] = {
        "average_positions": float(daily["positions"].mean()),
        "predicted_volatility": float(daily["ex_ante_vol"].mean() * np.sqrt(TRADING_DAYS)),
        "realised_volatility": summary["strategies"]["optimised"]["annual_volatility"],
        "start_value": float(cfg.budget), "end_value": float(daily["value"].iloc[-1]),
        "fees_paid": float(daily["fees"].sum()),
        "average_cash": float(daily["cash_share"].mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_progress(out, "done", 1, 1, time.time() - started)
    o = summary["optimised"]
    print(f"Done: {o['start_value']:,.0f} -> {o['end_value']:,.0f}; net Sharpe "
          f"{summary['strategies']['optimised']['sharpe']:.2f}; costs paid {o['fees_paid']:,.0f}", flush=True)
    return out


def write_progress(out: Path, state: str, done: int, total: int, elapsed: float = 0.0) -> None:
    tmp = out / "progress.tmp"
    tmp.write_text(json.dumps({"state": state, "done": done, "total": total, "elapsed": elapsed,
                               "updated": time.time()}))
    tmp.replace(out / "progress.json")
