"""Portfolio advisor: from the newest forecasts, a budget and your current holdings to a trade list.

The backtest (``backtest.py``) asks "what would this have earned?". This module asks
"what should I hold now?" for one decision date, and whether switching from what you
hold is worth the trading costs.

Two ways to turn the models into a decision
-------------------------------------------
**Deterministic** (models that only give a score):

* expected return over the holding period = cumulative IC x volatility x score (Grinold),
  where the *cumulative IC* is measured on the validation period: how well today's score
  ranks the returns of the next 1, 2, ... h days (a 1-day signal fades quickly);
* risk = a factor covariance from past returns (PCA), volatility = last 60 days;
* outcomes are assumed normal; the portfolio maximises expected return minus costs
  with a cap on volatility (mean-variance).

**Probabilistic** (models that predict a distribution):

* volatility and tail thickness per stock come from a distribution model (GARCH,
  gru_t, FactorVAE ...), co-movement from PCA or FactorVAE's own factors;
* the expected return can also come from a distribution model's mean;
* thousands of possible outcomes are *simulated* (factor shocks + fat-tailed stock
  shocks, day by day over the holding period), and the portfolio maximises expected
  return minus costs with a cap on the **CVaR**: the average loss in the worst 5% of
  outcomes (Rockafellar & Uryasev, 2000). Unlike volatility, CVaR sees fat tails.

In both cases the same simulated outcomes are used to compare the choices: keep the
current portfolio, the cost-aware rebalance, or a full switch to the ideal portfolio,
including the probability that switching beats holding after costs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

from stockml.config import opt
from stockml.portfolio.risk import FactorVAERisk, RiskModel, pca_risk
from stockml.portfolio.signals import blended_signal, load_predictions, rank_zscore

TRADING_DAYS = 252


@dataclass
class AdvisorSettings:
    models: list[str] = opt([], "models whose scores are blended into the ranking signal")
    method: str = opt("deterministic", "deterministic: scores + historical risk, mean-variance; probabilistic: "
                                       "distribution models + simulated fat-tailed outcomes, CVaR",
                      choices=["deterministic", "probabilistic"])
    budget: float = opt(10_000.0, "new cash to invest, on top of the current holdings")
    cost_bps: float = opt(10.0, "trading cost in basis points of each trade's value (spread + commission)")
    fee_per_trade: float = opt(0.0, "fixed fee per trade, e.g. a broker's minimum commission")
    horizon_days: int = opt(5, "trading days you plan to hold before deciding again")
    max_volatility: float = opt(0.20, "deterministic: maximum annualised volatility of the portfolio")
    max_cvar: float = opt(0.05, "probabilistic: maximum average loss in the worst 5% of outcomes over the "
                                "holding period (0.05 = 5% of the money)")
    max_weight: float = opt(0.10, "maximum share of the money in one stock")
    allow_cash: bool = opt(True, "allow keeping part of the money in cash (earns cash_rate, no risk)")
    max_cash: float = opt(1.0, "largest share of the money that may stay in cash (1 = any, 0.05 = always at "
                               "least 95% invested); only with allow_cash")
    equity_premium: str = opt("none", "what stocks earn on average besides the models' edge: none (0: only "
                                      "the ranking counts, so cash often wins), fixed (cash rate + "
                                      "premium_rate a year) or history (the stocks' own average return in the "
                                      "data up to the decision; too high for a list of today's winners)",
                              choices=["none", "fixed", "history"])
    premium_rate: float = opt(0.05, "equity_premium fixed: expected return of stocks above cash per year "
                                    "(0.05 = 5%, about the long-run average)")
    cash_rate: float = opt(0.0, "interest on cash per year (0.025 = 2.5%, e.g. Trade Republic pays the ECB "
                                "deposit rate)")
    whole_shares: bool = opt(True, "round to whole shares (leftover goes to cash)")
    candidates: int = opt(200, "consider only this many stocks with the best signal (plus your holdings)")
    vol_model: str = opt("", "probabilistic: distribution model for volatility and tails (e.g. garch)")
    mean_model: str = opt("", "probabilistic: take expected returns from this distribution model's mean "
                              "instead of the blended scores (empty = blended scores)")
    risk_model: str = opt("pca", "co-movement between stocks: 'pca' or 'factorvae'", choices=["pca", "factorvae"])
    confidence: bool = opt(False, "shrink scores the models are unsure about (MC dropout)")
    blend_weights: str = opt("equal", "how the models' scores are combined: equal, or ic = weighted by "
                                      "their skill on the validation period (models that say the same "
                                      "thing share their weight)", choices=["equal", "ic"])
    scenarios: int = opt(2000, "number of simulated outcomes")
    min_trade: float = opt(0.0, "skip trades smaller than this amount (money); fixed fees make small trades "
                                "expensive")
    home_currency: str = opt("", "your account's currency, e.g. EUR: all money (prices, values, profit, risk) "
                                 "is counted in it, with the exchange rate of each day; empty = the stocks' "
                                 "currency (no conversion)")
    stock_currency: str = opt("USD", "currency the stock prices are in")
    fx_cost_bps: float = opt(0.0, "extra cost per trade for converting currency, in basis points (e.g. 25 at "
                                  "brokers that convert automatically; 0 at Trade Republic, which trades US "
                                  "stocks in euros, the conversion being in the spread)")
    seed: int = opt(0, "random seed of the simulation")
    extra: dict = field(default_factory=dict, metadata={"help": "free-form notes"})

    @property
    def converts(self) -> bool:
        """True when the money is counted in another currency than the stocks'."""
        return bool(self.home_currency) and self.home_currency.upper() != self.stock_currency.upper()


# ------------------------------------------------------------------------- inputs --
def prices_wide(exp_dir: Path) -> pd.DataFrame:
    prices = pd.read_parquet(exp_dir / "prices.parquet")
    return prices.pivot(index="date", columns="ticker", values="close").sort_index()


def decision_dates(exp_dir: Path, models: list[str]) -> tuple[list[pd.Timestamp], bool]:
    """Dates for which every chosen model has a forecast, newest last; and whether the newest is 'live'."""
    common, live = None, True
    for model in models:
        frame = load_predictions(exp_dir, model)
        frame = frame[frame["split"].isin(["test", "live"])]
        live &= bool((frame["split"] == "live").any())
        dates = set(pd.to_datetime(frame["date"]).unique())
        common = dates if common is None else common & dates
    return sorted(common or []), live


def signal_on(exp_dir: Path, models: list[str], date, confidence: bool,
              weights: dict[str, float] | None = None) -> pd.Series:
    """Blended rank z-score of every stock on ``date``."""
    split = "live" if _split_of(exp_dir, models[0], date) == "live" else "test"
    return blended_signal(exp_dir, models, split, confidence, weights=weights).loc[pd.Timestamp(date)].dropna()


def _split_of(exp_dir: Path, model: str, date) -> str:
    frame = load_predictions(exp_dir, model)
    found = frame.loc[pd.to_datetime(frame["date"]) == pd.Timestamp(date), "split"]
    return str(found.iloc[0]) if len(found) else "test"


MIN_LAG_DAYS = 60   # a lag of the IC is only measured on at least this many validation days


def ic_by_horizon(exp_dir: Path, models: list[str], horizon: int, close: pd.DataFrame,
                  weights: dict[str, float] | None = None) -> np.ndarray:
    """Rank IC of the validation signal with the return k days later, k = 0 .. horizon-1.

    k = 0 is the usual next-day IC. A 1-day signal usually decays fast, so holding for
    h days earns the *sum* of these, not h times the first. Lag k is measured on the
    validation days that have k more validation days after them, so a long horizon is
    measured on few days (and is noisy).
    """
    signal = blended_signal(exp_dir, models, "valid", weights=weights)
    # Only returns that are known by the end of validation: no peeking into the test period.
    next_return = close.pct_change(fill_method=None).shift(-1).loc[: signal.index.max()]
    ranked_signal = signal.rank(axis=1)
    out = []
    for k in range(horizon):
        future = next_return.shift(-k).reindex(index=signal.index, columns=signal.columns).rank(axis=1)
        days = int(future.notna().any(axis=1).sum())
        # too few validation days to measure this lag: count it as no skill (0) rather than noise
        out.append(_mean_row_corr(ranked_signal.to_numpy(), future.to_numpy()) if days >= MIN_LAG_DAYS else 0.0)
    return np.nan_to_num(np.array(out))


def _mean_row_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    keep = ok.sum(axis=1) > 5
    if not keep.any():
        return 0.0
    a, b, ok = a[keep], b[keep], ok[keep]
    a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
    a = a - np.nanmean(a, axis=1, keepdims=True)
    b = b - np.nanmean(b, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    corr = corr[ok.sum(axis=1) > 5]
    return float(np.nanmean(corr)) if np.isfinite(corr).any() else 0.0


def distribution_on(exp_dir: Path, model: str, date) -> pd.DataFrame:
    """loc, scale, df and std per ticker of a distribution model on ``date``."""
    for split in ("live", "test"):
        path = exp_dir / model / f"{split}_distribution.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            frame = frame[pd.to_datetime(frame["date"]) == pd.Timestamp(date)]
            if len(frame):
                df = frame["df"].astype(float).to_numpy()
                factor = np.sqrt(np.where(np.isfinite(df) & (df > 2), df / np.maximum(df - 2, 1e-6), 1.0))
                frame = frame.assign(std=frame["scale"].to_numpy() * factor)
                return frame.set_index("ticker")[["loc", "scale", "df", "std"]]
    raise FileNotFoundError(f"{model} has no distribution forecast for {pd.Timestamp(date).date()}.")


@dataclass
class Market:
    """Everything the optimiser needs about the candidate stocks on the decision date."""

    tickers: list[str]
    price: np.ndarray
    mu: np.ndarray          # expected return over the holding period
    vol: np.ndarray         # daily volatility
    df: np.ndarray          # tail thickness (inf = normal)
    risk: RiskModel         # daily factor risk model
    signal: pd.Series
    notes: list[str]
    locked: np.ndarray | None = None   # True = held outside the dataset (an ETF, ...): never traded
    premium: float = 0.0               # daily return every stock earns besides the edge (in mu already)
    horizon: int = 1                   # holding period that mu is for

    def __post_init__(self):
        if self.locked is None:
            self.locked = np.zeros(len(self.tickers), dtype=bool)


def _splits_with_predictions(exp_dir: Path, model: str, wanted: list[str]) -> list[str]:
    present = set(load_predictions(exp_dir, model)["split"].unique())
    return [split for split in wanted if split in present]


def best_distribution_model(exp_dir: Path) -> str:
    """The distribution model with the lowest validation NLL in this experiment ('' if none)."""
    import json

    scores = {}
    for summary in Path(exp_dir).glob("*/summary.json"):
        try:
            nll = json.loads(summary.read_text(encoding="utf-8"))["valid"]["distribution"]["nll"]
        except (KeyError, TypeError, ValueError, OSError):
            continue
        if (summary.parent / "test_distribution.parquet").exists() and np.isfinite(nll):
            scores[summary.parent.name] = float(nll)
    return min(scores, key=scores.get) if scores else ""


def _distribution_tables(exp_dir: Path, model: str, splits: list[str]) -> dict[str, pd.DataFrame]:
    """loc, std and df of a distribution model as (date x ticker) tables over the given splits."""
    frames = [pd.read_parquet(exp_dir / model / f"{split}_distribution.parquet") for split in splits
              if (exp_dir / model / f"{split}_distribution.parquet").exists()]
    if not frames:
        raise FileNotFoundError(f"{model} has no distribution forecasts; train it in this experiment.")
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"])
    df = frame["df"].astype(float).to_numpy()
    factor = np.sqrt(np.where(np.isfinite(df) & (df > 2), df / np.maximum(df - 2, 1e-6), 1.0))
    frame["std"] = frame["scale"].to_numpy() * factor
    return {column: frame.pivot_table(index="date", columns="ticker", values=column, aggfunc="last")
            for column in ("loc", "std", "df")}


class Context:
    """What the decision needs and that does not change from day to day, loaded once.

    The Optimiser page asks for one day, the backtest for every rebalance day of a period;
    both get each day's ``Market`` from here, so both make exactly the same decision.
    """

    def __init__(self, exp_dir: Path, s: AdvisorSettings, splits: tuple[str, ...] = ("test", "live"),
                 outside: list[str] = ()):
        self.exp_dir, self.s = Path(exp_dir), s
        if not s.models:
            raise ValueError("Choose at least one model.")
        self.close = prices_wide(self.exp_dir)
        # Holdings outside the dataset (ETFs, ...): their saved prices, on the dataset's days.
        # They are valued and part of the risk, but have no forecast and are never traded.
        self.outside = [t for t in outside if t not in self.close.columns]
        if self.outside:
            from stockml.data.benchmarks import load_benchmark
            extra = pd.concat([load_benchmark(t).rename(t) for t in self.outside], axis=1)
            extra = extra.reindex(extra.index.union(self.close.index)).ffill(limit=5).reindex(self.close.index)
            self.close = pd.concat([self.close, extra], axis=1)
        # Your currency: every price times the exchange rate of its day, so values, returns,
        # realised volatility and the PCA risk are all in your money. Outside holdings were
        # saved in the stocks' currency (fetch_prices), so they convert the same way.
        self.fx, self.fx_returns, self.local_returns = None, None, None
        if s.converts:
            from stockml.data import fx
            self.local_returns = self.close.pct_change(fill_method=None)
            self.fx = fx.on_days(fx.rate(s.stock_currency, s.home_currency), self.close.index)
            self.fx_returns = self.fx.pct_change()
            self.close = self.close.mul(self.fx, axis=0)
        self.returns = self.close.pct_change(fill_method=None)
        self.realised = self.returns.rolling(60, min_periods=30).std()
        splits = _splits_with_predictions(self.exp_dir, s.models[0], list(splits))
        self.blend_weights, self.weight_table = None, None
        if s.blend_weights == "ic" and len(s.models) > 1:
            from stockml.portfolio.selection import ic_weights
            found = ic_weights(self.exp_dir, list(s.models), s.horizon_days)
            self.blend_weights, self.weight_table = found["weights"], found["table"]
        parts = [blended_signal(self.exp_dir, s.models, split, s.confidence, weights=self.blend_weights)
                 for split in splits]
        self.signal = pd.concat(parts).sort_index()
        self.signal = self.signal[~self.signal.index.duplicated(keep="last")]

        ic = ic_by_horizon(self.exp_dir, s.models, s.horizon_days, self.close, self.blend_weights)
        self.ic_next_day, self.cumulative_ic = float(ic[0]), max(float(ic.sum()), 0.0)

        probabilistic = s.method == "probabilistic"
        if probabilistic and not s.vol_model:   # not chosen: the best on the validation period
            best = best_distribution_model(self.exp_dir)
            if best:
                self.s = s = replace(s, vol_model=best)
        self.vol_tables = _distribution_tables(self.exp_dir, s.vol_model, splits) \
            if probabilistic and s.vol_model else None
        self.mean_tables, self.persistence = None, 0.0
        if probabilistic and s.mean_model:
            self.mean_tables = _distribution_tables(self.exp_dir, s.mean_model, splits)
            own = ic_by_horizon(self.exp_dir, [s.mean_model], s.horizon_days, self.close)
            self.persistence = max(float(own.sum()), 0.0) / own[0] if own[0] > 0 else 0.0
        self.factorvae = {}
        if s.risk_model == "factorvae":
            for split in splits:
                if (self.exp_dir / "factorvae" / f"{split}_risk_extras.npz").exists():
                    self.factorvae[split] = FactorVAERisk(self.exp_dir, split)
            if not self.factorvae:
                raise FileNotFoundError("risk_model 'factorvae' needs the factorvae model in this experiment.")

    def _with_currency(self, vol: pd.Series, date, tickers: list[str], window: int = 250) -> pd.Series:
        """A volatility forecast in the stocks' currency -> in your currency.

        r_home = r_stock + f (+ a tiny product term), so
        var_home = var_stock + var_f + 2 beta var_f, with beta the stock's sensitivity to the
        exchange rate over the last ``window`` days.
        """
        f = self.fx_returns.loc[:date].tail(window)
        var_f = float(f.var())
        if not np.isfinite(var_f) or var_f <= 0:
            return vol
        local = self.local_returns.loc[f.index].reindex(columns=tickers)
        beta = local.apply(lambda col: col.cov(f)).fillna(0.0) / var_f
        return np.sqrt(np.maximum(vol ** 2 + var_f + 2 * beta * var_f, 1e-10))

    def premium(self, date, cash_rate: float | None = None) -> float:
        """Daily return every stock is expected to earn besides the models' edge (equity_premium)."""
        s = self.s
        if s.equity_premium == "fixed":
            cash = s.cash_rate if cash_rate is None else cash_rate
            return (cash + s.premium_rate) / TRADING_DAYS
        if s.equity_premium == "history":
            return market_drift(self.close, date)
        return 0.0

    def market(self, date, held: list[str] = (), cash_rate: float | None = None) -> Market:
        s, date = self.s, pd.Timestamp(date)
        signal = self.signal.loc[date].dropna()
        price_today = self.close.loc[date]
        signal = signal[price_today.reindex(signal.index).notna().to_numpy()]
        keep = list(signal.sort_values(ascending=False).index[: s.candidates])
        keep += [t for t in held if t in signal.index and t not in keep]
        signal = signal.loc[keep]
        outside = [t for t in held if t in self.outside and pd.notna(price_today.get(t))]
        signal = pd.concat([signal, pd.Series(0.0, index=outside)])   # no forecast: a neutral score
        tickers = list(signal.index)
        locked = np.isin(tickers, outside)
        notes = []
        if outside:
            notes.append(f"held outside the dataset, kept as they are (no forecast, but in the risk): "
                         f"{', '.join(outside)}")

        realised = self.realised.loc[date].reindex(tickers)
        vol = realised.fillna(realised.median() if realised.notna().any() else 0.02)
        df = pd.Series(np.inf, index=tickers)
        if self.vol_tables is not None:
            vol = self.vol_tables["std"].reindex(index=[date], columns=tickers).iloc[0].fillna(vol)
            df = self.vol_tables["df"].reindex(index=[date], columns=tickers).iloc[0].fillna(np.inf).clip(lower=2.5)
            notes.append(f"volatility and tails from {s.vol_model}")
            if self.fx is not None:
                vol = self._with_currency(vol, date, tickers)
        if self.fx is not None:
            fx_vol = float(self.fx_returns.loc[:date].tail(60).std() * np.sqrt(252))
            notes.append(f"money in {s.home_currency.upper()}: prices converted at "
                         f"{self.fx.loc[date]:.4f} {s.home_currency.upper()} per {s.stock_currency.upper()}; "
                         f"the exchange rate's volatility ({fx_vol:.1%} a year) is part of the risk")

        if self.blend_weights:
            notes.append("blend weighted by validation skill: " + ", ".join(
                f"{m} {w:.0%}" for m, w in sorted(self.blend_weights.items(), key=lambda kv: -kv[1])))
        if self.mean_tables is not None:
            loc = self.mean_tables["loc"].reindex(index=[date], columns=tickers).iloc[0].fillna(0.0)
            mu = loc.to_numpy() * self.persistence
            notes.append(f"expected returns: {s.mean_model}'s mean x {self.persistence:.2f} (signal persistence)")
        else:
            mu = self.cumulative_ic * vol.to_numpy() * signal.to_numpy()
            notes.append(f"expected returns: cumulative IC over {s.horizon_days} days = {self.cumulative_ic:.4f} "
                         f"(next day: {self.ic_next_day:+.4f}) x volatility x score")
            if self.cumulative_ic == 0:
                notes.append("the blend showed no skill on the validation period: expected returns are zero, "
                             "so the result is the lowest-risk portfolio")

        premium = self.premium(date, cash_rate)
        if s.equity_premium != "none":
            mu = np.asarray(mu, float) + premium * s.horizon_days
            mu[locked] = premium * s.horizon_days
            notes.append(f"plus the stocks' expected growth ({s.equity_premium}): {premium * TRADING_DAYS:+.1%} "
                         f"a year, {premium * s.horizon_days:+.2%} over {s.horizon_days} days")

        if self.factorvae and locked.any():
            risk = pca_risk(self.returns, date, tickers, vol, n_factors=10, window=250)
            notes.append("co-movement from 10 PCA factors (FactorVAE has no exposures for the outside holdings)")
        elif self.factorvae:
            source = next((r for r in self.factorvae.values() if date in r.day), None)
            if source is None:
                raise KeyError(f"FactorVAE has no risk forecast for {date.date()}.")
            risk = source(date, tickers)
            notes.append("co-movement from FactorVAE's factors")
        else:
            risk = pca_risk(self.returns, date, tickers, vol, n_factors=10, window=250)
            notes.append("co-movement from 10 PCA factors of the last 250 days")

        return Market(tickers, price_today.reindex(tickers).to_numpy(float), np.asarray(mu, float),
                      vol.to_numpy(float), df.to_numpy(float), risk, signal, notes, locked,
                      premium if s.equity_premium != "none" else 0.0, s.horizon_days)


def build_market(exp_dir: Path, s: AdvisorSettings, date, held: list[str]) -> Market:
    return Context(exp_dir, s).market(date, held)


# --------------------------------------------------------------------- simulation --
def simulate(market: Market, horizon: int, n: int, seed: int = 0) -> np.ndarray:
    """(n, stocks) simulated returns over the holding period.

    Each day: factor shocks (shared, through the exposures) + stock-specific shocks.
    With finite tail parameters the stock shocks are Student-t and the factor shocks are
    scaled by a common random "market stress" variable, so crashes hit many stocks on
    the same day. Shocks are standardised so the variances match the risk model.
    """
    total = np.zeros((n, len(market.tickers)))
    for day in daily_shocks(market, horizon, n, seed):
        total += day
    return total + market.mu


def daily_shocks(market: Market, horizon: int, n: int, seed: int = 0):
    """One (n, stocks) array of simulated daily returns (without the expected return) per day."""
    rng = np.random.default_rng(seed)
    exposures, idio_sd = market.risk.exposures, np.sqrt(np.maximum(market.risk.idio, 0))
    df = market.df
    fat = np.isfinite(df).any()
    market_df = float(np.median(df[np.isfinite(df)])) if fat else np.inf
    for _ in range(horizon):
        factors = rng.standard_normal((n, exposures.shape[1]))
        if fat:
            stress = np.sqrt((market_df - 2) / rng.chisquare(market_df, size=(n, 1)))
            factors *= stress
        shocks = rng.standard_normal((n, len(df)))
        finite = np.isfinite(df)
        if finite.any():
            d = df[finite]
            shocks[:, finite] = rng.standard_t(d, size=(n, finite.sum())) * np.sqrt((d - 2) / d)
        yield factors @ exposures.T + shocks * idio_sd


def outlook(market: Market, portfolios: dict[str, "Choice"], capital: float, days: int, hold_days: int,
            n: int = 2000, seed: int = 0, drift: float = 0.0, cash_rate: float = 0.0) -> dict:
    """Profit or loss of each portfolio, bought now and held for ``days`` trading days.

    Every portfolio sees the same simulated days (so they can be compared outcome by outcome).
    The models' expected return (``market.mu``, for the holding period) is spread evenly over
    the first ``hold_days`` days and assumed to be used up after that; ``drift`` is a daily
    return every stock earns on top (the market's long-run average, or 0). Trading costs are
    paid on day 0; cash earns ``cash_rate`` per year. No trading during the period.

    Returns ``{"day": [1..days], "pnl": {name: (n, days) array of profit in money}}``.
    """
    money = {name: c.weights * capital for name, c in portfolios.items()}
    pnl = {name: np.zeros((n, days)) for name in portfolios}
    total = np.zeros((n, len(market.tickers)))
    for t, day in enumerate(daily_shocks(market, days, n, seed), start=1):
        total += day
        edge = (market.mu - market.premium * market.horizon) * min(t, hold_days) / max(hold_days, 1) \
            + (market.premium + drift) * t
        for name, c in portfolios.items():
            pnl[name][:, t - 1] = ((total + edge) @ money[name] - c.cost
                                   + max(c.cash, 0.0) * cash_rate * t / TRADING_DAYS)
    return {"day": np.arange(1, days + 1), "pnl": pnl}


def outlook_market(exp_dir: Path, s: "AdvisorSettings", result: dict, holdings: dict[str, float],
                   vol_model: str) -> Market:
    """The advice's market with volatility, fat tails and co-movement from ``vol_model``.

    The expected returns (the centre of the outlook) stay those of the advice; only the
    risk changes. Used so the outlook has realistic tails even when the advice used the
    deterministic method (normal shocks).
    """
    from dataclasses import replace

    base: Market = result["market"]
    if not vol_model:
        return base
    risky = replace(s, method="probabilistic", vol_model=vol_model, mean_model="")
    context = Context(Path(exp_dir), risky, outside=saved_outside(Path(exp_dir), holdings))
    other = context.market(pd.Timestamp(result["date"]), list(base.tickers))
    if list(other.tickers) != list(base.tickers):
        raise ValueError("The stocks differ from the advice's; press Optimise again.")
    return Market(base.tickers, base.price, base.mu, other.vol, other.df, other.risk, base.signal,
                  [n for n in other.notes if n.startswith("volatility") or n.startswith("co-movement")],
                  base.locked, base.premium, base.horizon)


def market_drift(close: pd.DataFrame, date) -> float:
    """Long-run average daily return of an equal-weight portfolio of the stocks, up to ``date``."""
    returns = close.loc[:pd.Timestamp(date)].pct_change(fill_method=None)
    daily = returns.mean(axis=1).dropna()
    return float(daily.mean()) if len(daily) > 20 else 0.0


# ---------------------------------------------------------------------- optimiser --
def cash_return(s: AdvisorSettings) -> float:
    """Interest earned by cash over the holding period (trading days -> calendar time)."""
    return s.cash_rate * s.horizon_days / TRADING_DAYS

def optimise(market: Market, s: AdvisorSettings, current: np.ndarray, scenarios: np.ndarray,
             cost: float, frozen: np.ndarray | None = None, invested: float = 1.0,
             keep_bigger: bool = True) -> np.ndarray:
    """Weights (shares of the money) that maximise expected return minus costs under a risk cap."""
    n = len(market.tickers)
    w = cp.Variable(n)
    trading_cost = cost * cp.norm1(w - current)
    frozen = np.zeros(n, dtype=bool) if frozen is None else frozen
    # max_weight limits buying; a position that is already bigger may be kept (or reduced)
    upper = np.maximum(current, s.max_weight) if keep_bigger else np.full(n, s.max_weight)
    constraints = [w >= 0, w <= upper]
    invested = max(invested, float(current[frozen].sum()))
    floor = invested * (1 - min(max(s.max_cash, 0.0), 1.0)) if s.allow_cash else invested
    # few stocks x max_weight, or stocks that must stay as they are, may not reach it: then all one can
    reachable = float(np.where(frozen, current, upper).sum())
    floor = min(floor, reachable)
    constraints.append(cp.sum(w) <= invested)
    if floor > 0:
        constraints.append(cp.sum(w) >= floor)
    if frozen.any():
        upper = np.where(frozen, np.maximum(upper, current), upper)
        constraints[1] = w <= upper
        constraints.append(w[frozen] == current[frozen])
    # Everything in percent: returns of ~0.01% and variances of ~0.0001 are badly scaled for the solver.
    # Returns above cash: money in cash earns the interest rate, so a stock must beat that.
    gain = 100 * (market.mu - cash_return(s)) @ w - 100 * trading_cost
    if s.method == "probabilistic":
        losses = -(100 * scenarios) @ w
        zeta = cp.Variable()
        risk = zeta + cp.sum(cp.pos(losses - zeta)) / (0.05 * len(scenarios))   # CVaR 5%, in percent
        cap = 100 * s.max_cvar
    else:
        exposures = 100 * market.risk.exposures
        idio_sd = 100 * np.sqrt(np.maximum(market.risk.idio, 0))
        risk = cp.norm(cp.hstack([exposures.T @ w, cp.multiply(idio_sd, w)]), 2)  # daily volatility, percent
        cap = 100 * s.max_volatility / np.sqrt(TRADING_DAYS)
    tie_break = 1e-3 * risk                                     # among equal returns, prefer less risk
    problem = cp.Problem(cp.Maximize(gain - tie_break), constraints + [risk <= cap])
    _solve(problem)
    if w.value is None and (frozen.any() or floor > 0):
        # The positions that must stay, or the share that must be invested, break the risk limit:
        # drop the limit, penalise risk instead (the least risky portfolio that is invested enough).
        problem = cp.Problem(cp.Maximize(gain - risk), constraints)
        _solve(problem)
    if w.value is None:
        raise RuntimeError(f"No portfolio meets the limits ({problem.status}). Raise the risk limit, the "
                           "maximum weight, or allow cash.")
    weights = np.clip(np.asarray(w.value).ravel(), 0, None)
    weights[weights < 1e-5] = 0.0
    return weights


def _solve(problem: cp.Problem) -> None:
    """Try the solvers that come with cvxpy, best first; leave the variables empty if all fail."""
    import warnings
    for solver in (cp.CLARABEL, cp.ECOS, cp.SCS):
        if solver not in cp.installed_solvers():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)   # "solution may be inaccurate": checked below
                problem.solve(solver=solver)
            if problem.status in ("optimal", "optimal_inaccurate"):
                return
        except cp.SolverError:
            continue


# ------------------------------------------------------------------------- advice --
@dataclass
class Choice:
    name: str
    weights: np.ndarray       # share of the money per candidate stock (after rounding)
    shares: np.ndarray
    cash: float
    cost: float               # money paid to trade into it
    trades: int


class Trader:
    """Turns weights into whole shares, fees and cash, starting from the current holdings.

    Shared by the Optimiser page and the backtest, so both trade the same way.
    """

    def __init__(self, market: Market, s: AdvisorSettings, current_shares: np.ndarray, cash: float,
                 scenarios: np.ndarray | None = None):
        self.market, self.s = market, s
        self.current_shares = np.asarray(current_shares, dtype=float)
        self.price = market.price
        self.capital = float(self.current_shares @ self.price) + cash
        if self.capital <= 0:
            raise ValueError("Nothing to invest: add a budget or current holdings.")
        self.current = self.current_shares * self.price / self.capital
        self.cost = (s.cost_bps + (s.fx_cost_bps if s.converts else 0.0)) / 1e4
        self.scenarios = scenarios
        # Room for fees so the trades stay affordable: invest at most (capital - expected fees).
        self.invested = max(1.0 - 2 * self.cost - s.fee_per_trade * min(len(self.price), 50) / self.capital, 0.5)

    def ideal(self) -> np.ndarray:
        locked = self.market.locked if self.market.locked.any() else None
        return optimise(self.market, self.s, self.current, self.scenarios, cost=0.0, frozen=locked,
                        invested=self.invested, keep_bigger=False)

    def cost_aware(self, frozen: np.ndarray | None = None) -> np.ndarray:
        """Optimise with proportional costs; then drop trades that are too small for the fixed fee.

        A fixed fee per trade cannot be put into the convex problem directly. Instead, each
        trade's expected gain (expected return x amount - proportional cost) is compared with
        the fee; trades that don't cover it, or are below ``min_trade``, are cancelled and the
        rest is optimised again (a few rounds).
        """
        s, market, current, capital, cost = self.s, self.market, self.current, self.capital, self.cost
        frozen = np.zeros(len(current), dtype=bool) if frozen is None else frozen.copy()
        frozen |= market.locked
        weights = optimise(market, s, current, self.scenarios, cost=cost, frozen=frozen, invested=self.invested)
        for _ in range(5):
            delta = weights - current
            amount = np.abs(delta) * capital
            gain = ((market.mu - cash_return(s)) * delta - cost * np.abs(delta)) * capital
            # without a fixed fee the convex problem already priced every trade (a trade that loses
            # a little may be needed for the risk limit or the cash cap): only min_trade applies then
            too_small = gain < s.fee_per_trade if s.fee_per_trade > 0 else np.zeros(len(gain), dtype=bool)
            drop = (amount > 1e-6) & ~frozen & ((amount < s.min_trade) | too_small)
            if not drop.any():
                break
            frozen |= drop
            weights = optimise(market, s, current, self.scenarios, cost=cost, frozen=frozen, invested=self.invested)
        return weights

    def choice(self, name: str, weights: np.ndarray) -> Choice:
        target = weights * self.capital / self.price
        if self.s.whole_shares:
            target = np.floor(target + 1e-9)
        # positions the optimiser left unchanged keep their exact number of shares
        unchanged = np.abs(weights - self.current) < 1e-7
        target[unchanged] = self.current_shares[unchanged]
        choice = self.from_shares(name, target)
        if choice.cash < 0:  # rounding + fees overshot: one share less of the biggest buys until it fits
            for i in np.argsort(-(target - self.current_shares) * self.price):
                if choice.cash >= 0 or target[i] <= self.current_shares[i]:
                    break
                target[i] -= min(np.ceil(-choice.cash / self.price[i]), target[i] - self.current_shares[i])
                choice = self.from_shares(name, target)
        return choice

    def from_shares(self, name: str, target: np.ndarray) -> Choice:
        changed = np.abs(target - self.current_shares) > 1e-9
        fees = float((np.abs(target - self.current_shares) * self.price).sum() * self.cost
                     + self.s.fee_per_trade * changed.sum())
        return Choice(name, target * self.price / self.capital, target,
                      self.capital - float(target @ self.price) - fees, fees, int(changed.sum()))


def choice_pnl(choice: Choice, capital: float, scenarios: np.ndarray, interest: float = 0.0) -> np.ndarray:
    """Profit per scenario over the holding period, after costs, with interest on the cash."""
    return scenarios @ (choice.weights * capital) - choice.cost + max(choice.cash, 0.0) * interest


def evaluate_choice(choice: Choice, capital: float, scenarios: np.ndarray, hold_value: np.ndarray | None,
                    interest: float = 0.0) -> dict:
    """Outcome over the holding period, in money, from the simulated scenarios."""
    pnl = choice_pnl(choice, capital, scenarios, interest)
    worst = np.sort(pnl)[: max(int(0.05 * len(pnl)), 1)]
    out = {
        "choice": choice.name,
        "expected_profit": float(pnl.mean()),
        "expected_return": float(pnl.mean() / capital),
        "volatility": float(pnl.std() / capital),
        "var_5": float(-np.quantile(pnl, 0.05) / capital),
        "cvar_5": float(-worst.mean() / capital),
        "trading_cost": choice.cost,
        "trades": choice.trades,
        "positions": int((choice.shares > 0).sum()),
        "cash": choice.cash,
    }
    if hold_value is not None:
        out["chance_beats_holding"] = float(np.mean(pnl > hold_value))   # vs not switching
    return out


def saved_outside(exp_dir: Path, holdings: dict[str, float]) -> list[str]:
    """Held tickers that are not in the dataset but have saved prices (Data page / Trade Advisor)."""
    from stockml.data.benchmarks import _path

    columns = set(prices_wide(exp_dir).columns)
    out = []
    for ticker, shares in holdings.items():
        try:
            if shares > 0 and ticker not in columns and _path(ticker).exists():
                out.append(ticker)
        except ValueError:
            continue
    return out


def advise(exp_dir: Path, s: AdvisorSettings, holdings: dict[str, float], date=None) -> dict:
    """The full advice: market, choices, their outcomes, a trade list and a recommendation.

    ``holdings`` maps ticker -> number of shares currently held.
    """
    exp_dir = Path(exp_dir)
    if not s.models:
        raise ValueError("Choose at least one model.")
    dates, live = decision_dates(exp_dir, s.models)
    if not dates:
        raise ValueError("The chosen models have no forecasts in common.")
    date = pd.Timestamp(date) if date is not None else dates[-1]

    context = Context(exp_dir, s, outside=saved_outside(exp_dir, holdings))
    close = context.close
    known = {t: q for t, q in holdings.items() if t in close.columns and q > 0}
    unknown = sorted(t for t, q in holdings.items() if t not in close.columns and q > 0)
    market = context.market(date, list(known))
    outside = {t: q for t, q in known.items() if t not in market.tickers}  # e.g. no forecast that day
    if unknown:
        market.notes.append(f"not in the data and no saved prices, ignored (not counted in the money or the "
                            f"risk): {', '.join(unknown)}. Fetch their prices under 'Current portfolio'.")
    if outside:
        market.notes.append(f"no forecast on this date, left unchanged: {', '.join(outside)}")

    price = market.price
    current_shares = np.array([known.get(t, 0.0) for t in market.tickers])
    held_value = float(current_shares @ price)
    scenarios = simulate(market, s.horizon_days, s.scenarios, s.seed)
    trader = Trader(market, s, current_shares, s.budget, scenarios)
    capital, current = trader.capital, trader.current
    to_choice, to_choice_from_shares = trader.choice, trader.from_shares
    ideal = trader.ideal()
    best = trader.cost_aware()
    if held_value > 0:
        # "Don't switch": keep every current position, put only the new cash to work.
        holding = current_shares > 0
        keep = trader.cost_aware(holding) if s.budget > 0 else current
        choices = [to_choice_from_shares("do nothing", current_shares.astype(float)),
                   to_choice("keep holdings, invest new cash", keep) if s.budget > 0 else None,
                   to_choice("rebalance (cost-aware)", best),
                   to_choice("full switch to ideal", ideal)]
        choices = [c for c in choices if c is not None]
        baseline = choices[1] if s.budget > 0 else choices[0]
    else:
        choices = [to_choice("invest", best), to_choice("ideal ignoring costs", ideal)]
        baseline = None

    interest = cash_return(s)
    base_pnl = choice_pnl(baseline, capital, scenarios, interest) if baseline else None
    table = pd.DataFrame([evaluate_choice(c, capital, scenarios, base_pnl, interest) for c in choices])
    if baseline is not None:
        table.loc[table["choice"].isin(["do nothing", baseline.name]), "chance_beats_holding"] = np.nan
    recommended = choices[-2]
    if baseline is not None:
        row = table.set_index("choice")
        gain = row.loc[recommended.name, "expected_profit"] - row.loc[baseline.name, "expected_profit"]
        chance = row.loc[recommended.name, "chance_beats_holding"]
        same = np.allclose(recommended.shares, baseline.shares)
        if same:
            table.loc[table["choice"] == recommended.name, "chance_beats_holding"] = np.nan
        switch = gain > 0 and chance > 0.5 and not same
        verdict = (f"Don't switch: with these costs the best portfolio keeps all current positions "
                   f"('{baseline.name}'); no sale is expected to pay for its costs within {s.horizon_days} days."
                   if same else
                   f"Switch: rebalancing ({recommended.trades} trades, costs {recommended.cost:,.2f}) is expected "
                   f"to add {gain:,.2f} over {s.horizon_days} days compared with '{baseline.name}', and comes "
                   f"out ahead in {chance:.0%} of the simulated outcomes."
                   if switch else
                   f"Don't switch: '{baseline.name}' is as good or better after costs over {s.horizon_days} days "
                   f"(rebalancing adds {gain:,.2f} expected, ahead in {chance:.0%} of outcomes).")
    else:
        switch, verdict = True, f"Invest {capital:,.2f} in {int((recommended.shares > 0).sum())} stocks."
    chosen = recommended if switch or baseline is None else baseline
    ideal_choice = choices[-1]
    table["recommended"] = table["choice"] == chosen.name

    trades = pd.DataFrame({
        "ticker": market.tickers, "price": price, "score": market.signal.to_numpy(),
        "expected_return": market.mu, "daily_volatility": market.vol,
        "current_shares": current_shares, "target_shares": chosen.shares,
    })
    trades["trade_shares"] = trades["target_shares"] - trades["current_shares"]
    trades["trade_value"] = trades["trade_shares"] * trades["price"]
    trades["current_weight"] = trades["current_shares"] * price / capital
    trades["target_weight"] = trades["target_shares"] * price / capital
    trades["ideal_weight"] = ideal_choice.weights
    trades["action"] = np.select([trades["trade_shares"] > 0, trades["trade_shares"] < 0], ["buy", "sell"], "keep")
    trades = trades[(trades["current_shares"] > 0) | (trades["target_shares"] > 0) | (trades["ideal_weight"] > 1e-4)]
    trades = trades.sort_values("target_weight", ascending=False).reset_index(drop=True)


    return {"date": date, "live": live and date == dates[-1], "dates": dates, "capital": capital,
            "held_value": held_value, "unknown": unknown, "outside": outside, "market": market,
            "choices": table, "trades": trades, "switch": switch, "verdict": verdict,
            "chosen": chosen.name, "scenarios_pnl": {c.name: choice_pnl(c, capital, scenarios, interest) for c in choices},
            "choice_objects": {c.name: c for c in choices}, "market_drift": market_drift(close, date),
            "settings": asdict(s)}


def frontier(exp_dir: Path, s: AdvisorSettings, holdings: dict[str, float], date, steps: int = 6) -> pd.DataFrame:
    """Expected return and risk of the best portfolio for a range of risk limits (no costs)."""
    from dataclasses import replace
    rows = []
    limits = (np.linspace(0.05, 0.40, steps) if s.method == "deterministic" else np.linspace(0.01, 0.12, steps))
    for limit in limits:
        settings = replace(s, **({"max_volatility": limit} if s.method == "deterministic" else {"max_cvar": limit}),
                           cost_bps=0.0, fee_per_trade=0.0, min_trade=0.0)
        try:
            result = advise(exp_dir, settings, holdings, date)
        except (RuntimeError, ValueError):
            continue
        row = result["choices"].iloc[-1]
        rows.append({"limit": limit, "expected_return": row["expected_return"], "volatility": row["volatility"],
                     "cvar_5": row["cvar_5"]})
    return pd.DataFrame(rows)


__all__ = ["AdvisorSettings", "advise", "frontier", "rank_zscore"]
