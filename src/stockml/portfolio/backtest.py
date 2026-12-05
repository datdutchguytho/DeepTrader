"""Replay a period: the Optimiser's decision on every rebalance day, in money.

Start with ``budget`` in cash. On every rebalance day (every ``rebalance_every`` trading
days) the backtest asks the Optimiser exactly what it would advise on that day, given the
current holdings and cash: the same expected returns, risk model, risk limit (volatility or
CVaR), proportional costs, fixed fee per trade, whole shares and cash. It then trades at
that day's close and pays the costs. Cash earns interest if the broker pays it
(``cash_interest``: none, fixed or the ECB deposit rate). Between rebalance days nothing is traded: the holdings
simply move with the prices.

The value of the account each day gives the daily returns, before and after costs.

Comparisons, built from the same signal and charged the same proportional costs and fixed
fees (a fee for each stock bought or sold, not for small top-ups back to equal weights):
  * ``top``         : equal weights in the top ``top_frac`` of the signal;
  * ``equal_weight``: all stocks with a forecast, equally weighted (the "market");
  * with ``each_model``: every model on its own, through the same Optimiser and costs;
  * benchmarks      : index funds such as SPY, bought and held (no costs).
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.portfolio.advisor import Context, Trader, outlook, simulate
from stockml.portfolio.rates import cash_rates
from stockml.portfolio.selection import select_models
from stockml.portfolio.config import PortfolioConfig, estimated_seconds
from stockml.jobs import replace_file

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


ALWAYS_COMPARE = "SPY"   # every backtest is compared with the S&P 500 when its prices are saved


def has_benchmark(ticker: str) -> bool:
    from stockml.data.benchmarks import _path

    return _path(ticker).exists()


def benchmark_in_money(daily: pd.DataFrame, ticker: str, start_value: float, home: str = "",
                       stock: str = "USD") -> pd.Series | None:
    """Value of ``start_value`` put in the benchmark on the first day, day by day (in your currency,
    like the portfolio), or None if its prices are not saved or do not cover the period. Uses the
    backtest's own column when it has one, so older backtests without it get it too."""
    column = f"{ticker.upper()}_net"
    if column in daily:
        returns = daily[column]
    else:
        if not has_benchmark(ticker):
            return None
        copy = daily[["date"]].copy()
        try:
            add_benchmarks(copy, [ticker], home, stock)
        except (ValueError, OSError):
            return None
        returns = copy[column]
    return pd.Series(start_value * np.cumprod(1 + returns.to_numpy(dtype=float)), index=pd.DatetimeIndex(daily["date"]))


def add_benchmarks(daily: pd.DataFrame, tickers: list[str], home: str = "", stock: str = "USD") -> list[str]:
    """Add each benchmark's return (``<TICKER>_net`` = ``_gross``, no trading) to ``daily``.

    With ``home`` (your currency), a benchmark listed in ``stock`` currency is converted with
    the exchange rate; one listed in ``home`` currency (e.g. IWDA.AS for EUR) is kept as it is.
    """
    from stockml.data import fx
    from stockml.data.benchmarks import next_day_returns

    dates = pd.DatetimeIndex(daily["date"])
    fx_next = None
    if home and home.upper() != stock.upper():
        rate = fx.on_days(fx.rate(stock, home), dates.append(dates[-1:] + pd.offsets.BDay(1)))
        fx_next = (rate.shift(-1) / rate - 1).iloc[:-1].to_numpy()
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
        listed = fx.currency_of(name, default=stock.upper())
        if fx_next is not None and listed == stock.upper():
            r = fx.convert_returns(r, np.nan_to_num(fx_next))
        elif fx_next is not None and listed != home.upper():
            print(f"  note: {name} is listed in {listed}; not converted", flush=True)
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


class Progress:
    """Writes progress.json for the page's progress bar and its time left.

    The time per decision is measured on the decisions computed so far (a model whose portfolio
    equals the blend is skipped, not computed, so it does not count); until a few are done the
    rough estimate from the settings stands in.
    """

    def __init__(self, out: Path, total: int, estimate: float = float("nan")):
        self.out, self.total, self.done, self.started = out, max(total, 1), 0, time.time()
        self.computed, self.estimate = 0, estimate

    def step(self, label: str = "") -> None:
        self.done += 1
        self.computed += 1
        elapsed = time.time() - self.started
        write_progress(self.out, "running", self.done, self.total, elapsed, label,
                       per_step=elapsed / self.computed if self.computed >= MEASURED_AFTER else None,
                       estimate=self.estimate)


MEASURED_AFTER = 3   # decisions before the measured pace replaces the estimate


def seconds_left(progress: dict, now: float | None = None) -> float | None:
    """Time left of a running backtest from its progress.json (None if unknown).

    Measured pace x decisions left, minus the time since the last update (a decision can take
    minutes); before the pace is measured, the estimate from the settings minus the time spent."""
    now = time.time() if now is None else now
    since = max(now - progress.get("updated", now), 0.0)
    left = max(progress.get("total", 0) - progress.get("done", 0), 0)
    if progress.get("per_step"):
        return max(progress["per_step"] * left - since, 0.0)
    estimate = progress.get("estimate")
    if estimate is None or estimate != estimate:
        return None
    return max(estimate - progress.get("elapsed", 0.0) - since, 0.0)


def replay(context: Context, s, dates: pd.DatetimeIndex, cfg: PortfolioConfig, rates: pd.Series,
           progress: Progress, label: str, verbose: bool = True,
           forecasts: list | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """The Optimiser's decision on every rebalance day, in money (see the module docstring).

    Cash earns ``rates`` (per year): interest accrues every calendar day and is paid on the
    first trading day of the next month, as most brokers do.

    With ``forecasts`` (a list), every decision also records what the advice predicted for the
    period until the next decision (the Trade Advisor's outlook: chance of profit, quantiles)
    and what then happened, to check the predictions (calibration).
    """
    close = context.close.ffill()                  # a missing day keeps the last price
    next_close = close.shift(-1).fillna(close)
    shares, cash, accrued = pd.Series(dtype=float), float(cfg.budget), 0.0
    rows, holdings, ex_ante_vol = [], [], np.nan
    earned: dict[str, float] = {}                  # money made (or lost) on each stock, start to end
    days_to_next = pd.Series(dates[1:].append(dates[-1:] + pd.Timedelta(days=1)) - dates, index=dates).dt.days
    pending = None                                 # the last decision's forecast, waiting for the outcome
    from stockml.data.survivorship import ended
    gone = ended(context.close.drop(columns=context.outside, errors="ignore"))

    for i, date in enumerate(dates):
        price, price_next = close.loc[date], next_close.loc[date]
        if i > 0 and date.month != dates[i - 1].month:        # interest paid out monthly
            cash, accrued = cash + accrued, 0.0
        value = float((shares * price.reindex(shares.index)).sum()) + cash + accrued
        row = {"date": date, "turnover": 0.0, "cost": 0.0, "trades": 0, "fees": 0.0, "delisted": 0.0}
        dead = [t for t in shares.index if t in gone.index and gone[t] < date]
        if dead:                                   # stopped trading: paid out at the delisting return
            payout = float((shares[dead] * price[dead]).sum())
            cash += payout * (1 + cfg.delisting_return)
            shares = shares.drop(dead)
            row["delisted"] = payout
            if verbose:
                print(f"  [{label}] {date.date()}: {', '.join(dead)} stopped trading; paid out "
                      f"{payout * (1 + cfg.delisting_return):,.0f} ({cfg.delisting_return:+.0%})", flush=True)
        if i % cfg.rebalance_every == 0:
            settings = replace(s, cash_rate=float(rates.loc[date]))
            market = context.market(date, held=list(shares.index), cash_rate=float(rates.loc[date]))
            in_market = shares.reindex(market.tickers).fillna(0.0)
            outside = shares.drop(market.tickers, errors="ignore")   # no forecast that day: keep as is
            scenarios = simulate(market, s.horizon_days, s.scenarios, s.seed + i) \
                if s.method == "probabilistic" else None
            trader = Trader(market, settings, in_market.to_numpy(), cash, scenarios)
            choice = trader.choice("rebalance", trader.cost_aware())
            traded = float((np.abs(choice.shares - in_market.to_numpy()) * market.price).sum())
            row.update(turnover=traded / value, cost=choice.cost / value, trades=choice.trades, fees=choice.cost)
            cash = choice.cash
            new = pd.Series(choice.shares, index=market.tickers)
            shares = pd.concat([outside, new[new > 0]])
            ex_ante_vol = float(np.sqrt(market.risk.variance(choice.weights)))
            if forecasts is not None:
                hold = min(cfg.rebalance_every, len(dates) - i)
                pnl = outlook(market, {"c": choice}, value, days=hold, hold_days=hold,
                              n=min(int(s.scenarios), 1000), seed=s.seed + 7919 + i,
                              cash_rate=float(rates.loc[date]))["pnl"]["c"][:, -1] / value
                pending = {"date": date, "days": hold, "value": value, "outcomes": np.sort(pnl)}
            after = float((shares * price.reindex(shares.index)).sum()) + cash
            holdings += [{"date": date, "ticker": t, "shares": q, "weight": q * price[t] / after}
                         for t, q in shares.items()]
            progress.step(label)
            if verbose and (progress.done % 10 == 0 or cfg.rebalance_every >= 5):
                print(f"  [{label}] {date.date()}: value {value:,.0f}, {choice.trades} trades (costs "
                      f"{choice.cost:,.2f}), {len(shares)} positions, cash {cash / value:.0%}", flush=True)

        interest = max(cash, 0.0) * float(rates.loc[date]) / 365 * int(days_to_next.loc[date])
        accrued += interest
        value_next = float((shares * price_next.reindex(shares.index)).sum()) + cash + accrued
        gains = (shares * (price_next.reindex(shares.index) - price.reindex(shares.index))).fillna(0.0)
        for ticker, gain in gains.items():
            earned[ticker] = earned.get(ticker, 0.0) + float(gain)
        biggest = gains.abs().idxmax() if len(gains) else None
        row["best_stock"] = biggest or ""            # the stock that moved the portfolio most that day
        row["best_stock_gain"] = float(gains[biggest]) / value if biggest is not None and value > 0 else 0.0
        row["net"] = value_next / value - 1
        row["gross"] = (value_next + row["fees"]) / value - 1
        row["value"], row["interest"] = value_next, interest
        row["cash_share"] = (cash + accrued) / value_next if value_next > 0 else np.nan
        weights = shares * price_next.reindex(shares.index) / value_next if value_next > 0 else shares * 0
        row["positions"] = int((shares > 0).sum())
        row["top10_share"] = float(weights.nlargest(10).sum() / max(weights.sum(), 1e-12)) if len(weights) else 0.0
        row["long"], row["short"] = float(weights.sum()), 0.0
        row["ex_ante_vol"] = ex_ante_vol
        rows.append(row)
        if pending is not None and ((i + 1) % cfg.rebalance_every == 0 or i == len(dates) - 1):
            forecasts.append(_scored(pending, value_next / pending["value"] - 1))
            pending = None
    frame = pd.DataFrame(rows)
    frame.attrs["earned"] = earned
    return frame, holdings


def _scored(forecast: dict, realised: float) -> dict:
    """One decision's forecast next to what happened (returns, share of the money)."""
    outcomes = forecast["outcomes"]
    p = float((outcomes > 0).mean())
    return {"date": forecast["date"], "days": forecast["days"], "p_profit": p,
            "expected": float(outcomes.mean()), "q05": float(np.quantile(outcomes, 0.05)),
            "q50": float(np.quantile(outcomes, 0.5)), "q95": float(np.quantile(outcomes, 0.95)),
            "realised": float(realised), "profit": bool(realised > 0),
            # PIT: where the outcome fell among the predicted ones (uniform if the forecast is right)
            "pit": float((np.searchsorted(outcomes, realised, "left") + np.searchsorted(outcomes, realised, "right"))
                         / (2 * len(outcomes))),
            "brier": float((p - (realised > 0)) ** 2)}


def calibration_summary(calibration: pd.DataFrame) -> dict[str, dict]:
    """How well the predicted chances and ranges matched what happened, per portfolio.

    * predicted vs actual share of profitable periods (should be close);
    * Brier score of the chance of profit vs always saying the actual share (skill > 0 = useful);
    * share of outcomes inside the predicted 5-95% range (should be ~90%) and below 5% (~5%).
    """
    out = {}
    for name, part in calibration.groupby("portfolio", sort=False) if len(calibration) else []:
        base = part["profit"].mean()
        climate = float(((base - part["profit"]) ** 2).mean())
        out[name] = {"decisions": int(len(part)), "predicted_profit": float(part["p_profit"].mean()),
                     "actual_profit": float(base), "brier": float(part["brier"].mean()),
                     "brier_skill": float(1 - part["brier"].mean() / climate) if climate > 0 else float("nan"),
                     "inside_90": float(((part["realised"] >= part["q05"]) & (part["realised"] <= part["q95"])).mean()),
                     "below_5": float((part["realised"] < part["q05"]).mean())}
    return out


PER_PORTFOLIO = ("net", "gross", "turnover", "cost", "trades", "value", "fees", "interest", "positions",
                 "cash_share", "ex_ante_vol", "top10_share", "delisted", "best_stock", "best_stock_gain")


def _extras(part: pd.DataFrame, cfg: PortfolioConfig) -> dict[str, float]:
    """Money and risk figures of one replayed portfolio (the blend or a model alone)."""
    return {"start_value": float(cfg.budget), "end_value": float(part["value"].iloc[-1]),
            "fees_paid": float(part["fees"].sum()), "interest_earned": float(part["interest"].sum()),
            "average_cash": float(part["cash_share"].mean()),
            "average_positions": float(part["positions"].mean()),
            "predicted_volatility": float(part["ex_ante_vol"].mean() * np.sqrt(TRADING_DAYS)),
            "realised_volatility": float(part["net"].std() * np.sqrt(TRADING_DAYS)),
            **luck(part["net"].to_numpy(), part.attrs.get("earned", {}))}


def luck(net: np.ndarray, earned: dict[str, float] | None = None) -> dict:
    """How much of the result rests on a few days or a few stocks.

    The return with the best day (and the best 5 days) taken out, and the stocks that made and
    lost the most money. A result that disappears without one day, or that comes from one stock,
    is a lucky hit rather than a repeatable edge."""
    net = np.asarray(net, dtype=float)
    growth = float(np.prod(1 + net))
    best = np.sort(net)[::-1]
    out = {"total_return": growth - 1,
           "without_best_day": growth / (1 + best[0]) - 1 if len(best) else float("nan"),
           "without_best_5_days": growth / float(np.prod(1 + best[:5])) - 1 if len(best) else float("nan"),
           "best_day": int(np.argmax(net)) if len(net) else -1}
    if earned:
        ranked = sorted(earned.items(), key=lambda kv: kv[1])
        out["top_winners"] = {k: v for k, v in ranked[::-1][:5] if v > 0}
        out["top_losers"] = {k: v for k, v in ranked[:5] if v < 0}
    return out


def run_portfolio(exp_dir: Path, cfg: PortfolioConfig) -> Path:
    exp_dir = Path(exp_dir)
    out = exp_dir / "portfolios" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    write_progress(out, "preparing", 0, 1)
    if not cfg.models:
        raise ValueError("Choose at least one model.")

    s = cfg.advisor_settings()
    pool, selection = list(cfg.models), None
    if cfg.auto_select:
        selection = select_models(exp_dir, pool, horizon=cfg.rebalance_every, min_t=cfg.min_t)
        if not selection["selected"]:
            raise ValueError("No model shows positive skill on the validation period.")
        selection["table"].to_parquet(out / "selection.parquet")
        s = replace(s, models=selection["selected"])
        print(f"Chosen on the validation period: {', '.join(s.models)} (from {', '.join(pool)})", flush=True)
        for _, r in selection["table"].iterrows():
            print(f"  {r['model']:<18} IC {r['ic']:+.4f}  t {r['t_stat']:5.1f}  {r['decision']}", flush=True)
    print(f"Preparing {', '.join(s.models)} ({s.method}) ...", flush=True)
    context = Context(exp_dir, s, splits=(cfg.split,))
    print(f"IC of the blend on the validation period: next day {context.ic_next_day:+.4f}, summed over a "
          f"{cfg.rebalance_every}-day holding period {context.cumulative_ic:.4f}", flush=True)
    dates = context.signal.index
    if cfg.last_days > 0:
        dates = dates[-cfg.last_days:]
    print(f"Backtest {dates[0].date()} -> {dates[-1].date()} ({len(dates)} trading days), "
          f"start {cfg.budget:,.0f}", flush=True)
    rates = cash_rates(dates, cfg.cash_interest, cfg.cash_rate)
    if rates.max() > 0:
        print(f"Interest on cash: {cfg.cash_interest}, {rates.min():.2%} to {rates.max():.2%} per year", flush=True)

    singles = pool if cfg.each_model and len(pool) > 1 else []
    n_decisions = len(range(0, len(dates), cfg.rebalance_every))
    progress = Progress(out, n_decisions * (1 + len(singles)), estimate=estimated_seconds(cfg, len(dates)))

    # 1. the blend: the portfolio this backtest is about
    forecasts = {"optimised": []}
    blend, holdings = replay(context, s, dates, cfg, rates, progress, "blend", forecasts=forecasts["optimised"])
    daily = blend.rename(columns={c: f"optimised_{c}" for c in ("net", "gross", "turnover", "cost", "trades", "delisted")})
    names = ["optimised"]

    # 2. every model on its own, same settings: what does each add?
    # Each one is saved like the blend: returns, costs, value, positions, cash, predicted risk
    # (columns ``<model>_<what>``) and its holdings (``portfolio`` column of weights.parquet).
    ic_single, extras = {}, {"optimised": _extras(blend, cfg)}
    skipped: dict[str, str] = {}             # models alone that could not be tested over these dates
    holdings = [{**h, "portfolio": "optimised"} for h in holdings]
    for model in singles:
        if list(s.models) == [model]:            # the blend is this model: same result
            part, part_holdings = blend, holdings
            forecasts[model] = forecasts["optimised"]
            ic_single[model] = {"next_day": context.ic_next_day, "holding_period": context.cumulative_ic}
            progress.done += n_decisions
        else:
            alone = replace(s, models=[model])
            ctx = Context(exp_dir, alone, splits=(cfg.split,))
            covered = ctx.signal.dropna(how="all").index
            if not dates.isin(covered).all():   # e.g. Chronos/Kronos forecast only the last max_days
                first = covered.min() if len(covered) else None
                print(f"  {model} alone: skipped, it has forecasts only "
                      + (f"from {first.date()}" if first is not None else "for none of these days")
                      + f" and the backtest starts {dates[0].date()}. Forecast the whole {cfg.split} period "
                        "(e.g. a larger max_days) to compare it.", flush=True)
                skipped[model] = f"forecasts from {first.date()}" if first is not None else "no forecasts"
                progress.done += n_decisions
                continue
            ic_single[model] = {"next_day": ctx.ic_next_day, "holding_period": ctx.cumulative_ic}
            forecasts[model] = []
            part, part_holdings = replay(ctx, alone, dates, cfg, rates, progress, model, verbose=False,
                                         forecasts=forecasts[model])
        for c in PER_PORTFOLIO:
            daily[f"{model}_{c}"] = part[c].to_numpy()
        holdings += [{**h, "portfolio": model} for h in part_holdings]
        extras[model] = _extras(part, cfg)
        names.append(model)
        print(f"  {model} alone: {cfg.budget:,.0f} -> {part['value'].iloc[-1]:,.0f}", flush=True)

    # 3. simple comparisons with the blended signal: top 10% and all stocks, equally weighted
    close = context.close.ffill()
    next_returns = close.shift(-1).fillna(close) / close - 1
    from stockml.data.survivorship import ended
    for ticker, last in ended(context.close.drop(columns=context.outside, errors="ignore")).items():
        next_returns.loc[last, ticker] = cfg.delisting_return     # the comparisons lose it the same way
    cost_rate = (cfg.cost_bps + (cfg.fx_cost_bps if cfg.advisor_settings().converts else 0.0)) / 1e4
    books = {name: Book() for name in ("top", "equal_weight")}
    money = {name: float(cfg.budget) for name in books}      # to charge the comparisons fixed fees
    columns = {f"{n}_{c}": np.zeros(len(dates)) for n in books for c in ("turnover", "cost", "trades", "gross", "net")}
    for i, date in enumerate(dates):
        for name, book in books.items():
            if i % cfg.rebalance_every == 0:
                signal = context.signal.loc[date].dropna()
                turnover, changed = book.rebalance(simple_target(signal, cfg.top_frac, name))
                columns[f"{name}_turnover"][i] = turnover
                columns[f"{name}_cost"][i] = turnover * cost_rate + changed * cfg.fee_per_trade / money[name]
                columns[f"{name}_trades"][i] = changed
            gross = book.earn(next_returns.loc[date])
            columns[f"{name}_gross"][i] = gross
            columns[f"{name}_net"][i] = gross - columns[f"{name}_cost"][i]
            money[name] *= 1 + columns[f"{name}_net"][i]
    for k, v in columns.items():
        daily[k] = v
    names += list(books)

    benchmarks = add_benchmarks(daily, cfg.benchmarks, cfg.home_currency, cfg.stock_currency)
    if ALWAYS_COMPARE not in benchmarks and has_benchmark(ALWAYS_COMPARE):   # always next to the S&P 500
        try:
            benchmarks += add_benchmarks(daily, [ALWAYS_COMPARE], cfg.home_currency, cfg.stock_currency)
        except (ValueError, OSError) as e:
            print(f"  note: not compared with {ALWAYS_COMPARE}: {e}", flush=True)
    daily.to_parquet(out / "daily.parquet")
    calibration = pd.DataFrame([{**f, "portfolio": name} for name, rows in forecasts.items() for f in rows])
    calibration.to_parquet(out / "calibration.parquet")
    pd.DataFrame(holdings).to_parquet(out / "weights.parquet")

    years = len(daily) / TRADING_DAYS
    summary = {"ic_validation": context.ic_next_day, "ic_holding_period": context.cumulative_ic,
               "ic_used": context.cumulative_ic, "ic_single": ic_single,
               "models_alone": [m for m in singles if m not in skipped], "skipped_alone": skipped,
               "blend": list(s.models), "auto_selected": selection is not None,
               "blend_weights": context.blend_weights,
               "strategies": {}, "extras": extras}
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
        "interest_earned": float(daily["interest"].sum()),
        "average_cash": float(daily["cash_share"].mean()),
        "cash_rate": {"mode": cfg.cash_interest, "min": float(rates.min()), "max": float(rates.max())},
    }
    from stockml.portfolio import overfitting
    traded = [n for n in names if f"{n}_net" in daily]
    overfitting.record_trials(exp_dir, cfg.to_dict(), daily, traded)
    summary["calibration"] = calibration_summary(calibration)
    from stockml.data.survivorship import report
    summary["survivorship"] = {**report(context.close.drop(columns=context.outside, errors="ignore")),
                               "delisting_return": cfg.delisting_return,
                               "paid_out": {n: float(daily[f"{n}_delisted"].sum()) for n in traded
                                            if f"{n}_delisted" in daily}}
    summary["deflated"] = overfitting.deflate_backtest(exp_dir, cfg.to_dict(), daily, traded)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_progress(out, "done", progress.total, progress.total, time.time() - progress.started)
    o = summary["optimised"]
    print(f"Done: {o['start_value']:,.0f} -> {o['end_value']:,.0f}; net Sharpe "
          f"{summary['strategies']['optimised']['sharpe']:.2f}; costs paid {o['fees_paid']:,.0f}; "
          f"interest {o['interest_earned']:,.0f}", flush=True)
    return out


def write_progress(out: Path, state: str, done: int, total: int, elapsed: float = 0.0, label: str = "",
                   per_step: float | None = None, estimate: float | None = None) -> None:
    tmp = out / "progress.tmp"
    record = {"state": state, "done": done, "total": total, "elapsed": elapsed, "label": label,
              "updated": time.time()}
    if per_step is not None:
        record["per_step"] = per_step
    if estimate is not None and estimate == estimate:
        record["estimate"] = estimate
    tmp.write_text(json.dumps(record), encoding="utf-8")
    replace_file(tmp, out / "progress.json")
