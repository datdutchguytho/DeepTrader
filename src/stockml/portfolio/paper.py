"""Paper trading: follow the Trade Advisor's advice with pretend money, day after day.

A backtest replays the past with today's knowledge of how the experiment was set up; a
paper portfolio is the honest next step. It starts from cash on the day you create it and
from then on only ever acts on the newest forecast, exactly as you would: on every decision
day it asks the Trade Advisor what to do with its current holdings and cash, records the
trades at that day's close (costs and fees included), and on every new day of data it marks
the holdings to market. Nothing is ever recomputed afterwards, so the log is a true
out-of-sample record.

Each portfolio lives in ``data/paper/<name>/``:

* ``settings.json``: the experiment, the Trade Advisor settings and the starting money;
* ``state.json``: cash, shares and the last decision;
* ``ledger.jsonl``: every trade; ``decisions.jsonl``: every decision with its forecast
  (chance of profit, 5/50/95% outcomes until the next decision);
* ``values.jsonl``: the value on every day.

Run ``python -m stockml.daily --paper <name>`` after each trading day (by hand or from a
scheduler, see docs/portfolio.md); the Paper Trading page shows the record.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.portfolio.advisor import AdvisorSettings, Context, advise, outlook

PAPER_DIR = Path("data/paper")


def folder(name: str) -> Path:
    return PAPER_DIR / name


def _read(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def create(name: str, exp_dir: Path, settings: AdvisorSettings, money: float, follow_newest: bool = True) -> Path:
    """Start a paper portfolio with ``money`` in cash. ``follow_newest``: when a newer experiment
    with the same models exists (e.g. retrained by the daily job), use it for new decisions."""
    out = folder(name)
    if (out / "settings.json").exists():
        raise FileExistsError(f"A paper portfolio named {name!r} already exists.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({
        "experiment": str(Path(exp_dir)), "settings": asdict(replace(settings, budget=0.0)), "money": float(money),
        "follow_newest": follow_newest, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2, default=str), encoding="utf-8")
    (out / "state.json").write_text(json.dumps({"cash": float(money), "shares": {}, "last_decision": None,
                                                "last_marked": None}), encoding="utf-8")
    return out


def list_portfolios() -> list[str]:
    return sorted(p.name for p in PAPER_DIR.iterdir() if (p / "settings.json").exists()) if PAPER_DIR.exists() else []


def experiment_for(info: dict) -> Path:
    """The experiment to decide with: the saved one, or the newest one that has all its models."""
    saved = Path(info["experiment"])
    if not info.get("follow_newest"):
        return saved
    models = info["settings"]["models"]
    root = saved.parent

    def same_setup(path: Path) -> bool:          # a retrain of the same experiment: same name and data
        mine, other = _read(saved / "config.json", {}), _read(path / "config.json", {})
        return bool(mine) and other.get("name") == mine.get("name") and other.get("data") == mine.get("data")

    candidates = [p for p in root.iterdir() if p.is_dir() and (p == saved or same_setup(p)) and all(
        (p / m / "predictions.parquet").exists() for m in models)] if root.exists() else []
    return max(candidates, key=lambda p: max((p / m / "predictions.parquet").stat().st_mtime for m in models),
               default=saved)


def step(name: str, exp_dir: Path | None = None, force: bool = False) -> dict:
    """Mark to market up to the newest day in the data, and decide if a decision is due.

    A decision is due on the first run and then once ``horizon_days`` trading days have passed
    since the last one (``force`` decides now). Returns a short report.
    """
    out = folder(name)
    info = _read(out / "settings.json", None)
    if info is None:
        raise FileNotFoundError(f"No paper portfolio named {name!r}.")
    s = AdvisorSettings(**info["settings"])
    exp_dir = Path(exp_dir) if exp_dir else experiment_for(info)
    state = _read(out / "state.json", {})
    context = Context(exp_dir, s, outside=list(state["shares"]))
    close = context.close.ffill()
    days = close.index
    rate = s.cash_rate / 252
    report = {"experiment": exp_dir.name, "marked": 0, "decided": None}

    # 1. mark to market every day since the last one (interest on cash per trading day)
    last = pd.Timestamp(state["last_marked"]) if state["last_marked"] else None
    for day in days[days > last] if last is not None else days[-1:]:
        if last is not None:
            state["cash"] += max(state["cash"], 0.0) * rate
        value = state["cash"] + sum(q * float(close.at[day, t]) for t, q in state["shares"].items()
                                    if t in close.columns and pd.notna(close.at[day, t]))
        _append(out / "values.jsonl", {"date": str(day.date()), "value": value, "cash": state["cash"],
                                       "positions": len(state["shares"])})
        state["last_marked"] = str(day.date())
        report["marked"] += 1

    # 2. decide when due, on the newest forecast
    from stockml.portfolio.advisor import decision_dates
    dates, _ = decision_dates(exp_dir, s.models)
    newest = pd.Timestamp(dates[-1])
    previous = pd.Timestamp(state["last_decision"]) if state["last_decision"] else None
    waited = int(((days > previous) & (days <= newest)).sum()) if previous is not None else None
    due = force or previous is None or (newest > previous and waited >= s.horizon_days)
    if due and (previous is None or newest > previous or force):
        result = advise(exp_dir, replace(s, budget=state["cash"]), dict(state["shares"]), newest)
        chosen = result["choice_objects"][result["chosen"]]
        market = result["market"]
        for _, row in result["trades"].iterrows():
            if abs(row["trade_shares"]) > 1e-9:
                _append(out / "ledger.jsonl", {"date": str(newest.date()), "ticker": row["ticker"],
                                               "action": row["action"], "shares": float(row["trade_shares"]),
                                               "price": float(row["price"]), "value": float(row["trade_value"])})
        shares = {t: float(q) for t, q in zip(market.tickers, chosen.shares) if q > 0}
        shares.update({t: q for t, q in result["outside"].items()})          # no forecast: kept
        pnl = outlook(market, {"c": chosen}, result["capital"], days=s.horizon_days, hold_days=s.horizon_days,
                      n=min(s.scenarios, 2000), seed=s.seed, cash_rate=s.cash_rate)["pnl"]["c"][:, -1]
        _append(out / "decisions.jsonl", {
            "date": str(newest.date()), "experiment": exp_dir.name, "verdict": result["verdict"],
            "value": result["capital"], "costs": chosen.cost, "trades": chosen.trades,
            "positions": len(shares), "cash": chosen.cash, "horizon": s.horizon_days,
            "p_profit": float((pnl > 0).mean()), "q05": float(np.quantile(pnl, 0.05) / result["capital"]),
            "q50": float(np.quantile(pnl, 0.5) / result["capital"]),
            "q95": float(np.quantile(pnl, 0.95) / result["capital"])})
        state.update(cash=float(chosen.cash), shares=shares, last_decision=str(newest.date()))
        report["decided"] = {"date": str(newest.date()), "trades": chosen.trades, "verdict": result["verdict"]}
    elif newest <= (previous or newest):
        report["note"] = (f"no new forecast since {previous.date()}: retrain the experiment on newer data "
                          "(python -m stockml.daily does it)")
    else:
        report["note"] = f"next decision after {s.horizon_days - waited} more trading day(s)"
    (out / "state.json").write_text(json.dumps(state, default=str), encoding="utf-8")
    return report


def record(name: str) -> dict:
    """Everything the Paper Trading page shows: values, trades, decisions with their outcome."""
    out = folder(name)
    values = pd.DataFrame(_lines(out / "values.jsonl"))
    decisions = pd.DataFrame(_lines(out / "decisions.jsonl"))
    if not values.empty:
        values["date"] = pd.to_datetime(values["date"])
        values = values.drop_duplicates("date", keep="last").set_index("date")
    if not decisions.empty and not values.empty:
        # what happened until the next decision (or until now, marked as still open)
        ends = list(pd.to_datetime(decisions["date"]).iloc[1:]) + [None]
        realised, closed = [], []
        for start, end, value in zip(pd.to_datetime(decisions["date"]), ends, decisions["value"]):
            span = values.loc[start:end] if end is not None else values.loc[start:]
            realised.append(span["value"].iloc[-1] / value - 1 if len(span) else np.nan)
            closed.append(end is not None)
        decisions["realised"], decisions["closed"] = realised, closed
    return {"settings": _read(out / "settings.json", {}), "state": _read(out / "state.json", {}),
            "values": values, "ledger": pd.DataFrame(_lines(out / "ledger.jsonl")), "decisions": decisions}
