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

from dataclasses import asdict, dataclass, field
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
    allow_cash: bool = opt(True, "allow keeping part of the money in cash (0% return, no risk)")
    whole_shares: bool = opt(True, "round to whole shares (leftover goes to cash)")
    candidates: int = opt(200, "consider only this many stocks with the best signal (plus your holdings)")
    vol_model: str = opt("", "probabilistic: distribution model for volatility and tails (e.g. garch)")
    mean_model: str = opt("", "probabilistic: take expected returns from this distribution model's mean "
                              "instead of the blended scores (empty = blended scores)")
    risk_model: str = opt("pca", "co-movement between stocks: 'pca' or 'factorvae'", choices=["pca", "factorvae"])
    confidence: bool = opt(False, "shrink scores the models are unsure about (MC dropout)")
    scenarios: int = opt(2000, "number of simulated outcomes")
    min_trade: float = opt(0.0, "skip trades smaller than this amount (money); fixed fees make small trades "
                                "expensive")
    seed: int = opt(0, "random seed of the simulation")
    extra: dict = field(default_factory=dict, metadata={"help": "free-form notes"})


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


def signal_on(exp_dir: Path, models: list[str], date, confidence: bool) -> pd.Series:
    """Blended rank z-score of every stock on ``date``."""
    split = "live" if _split_of(exp_dir, models[0], date) == "live" else "test"
    return blended_signal(exp_dir, models, split, confidence).loc[pd.Timestamp(date)].dropna()


def _split_of(exp_dir: Path, model: str, date) -> str:
    frame = load_predictions(exp_dir, model)
    found = frame.loc[pd.to_datetime(frame["date"]) == pd.Timestamp(date), "split"]
    return str(found.iloc[0]) if len(found) else "test"


def ic_by_horizon(exp_dir: Path, models: list[str], horizon: int, close: pd.DataFrame) -> np.ndarray:
    """Rank IC of the validation signal with the return k days later, k = 0 .. horizon-1.

    k = 0 is the usual next-day IC. A 1-day signal usually decays fast, so holding for
    h days earns the *sum* of these, not h times the first.
    """
    signal = blended_signal(exp_dir, models, "valid")
    next_return = close.pct_change(fill_method=None).shift(-1)
    ranked_signal = signal.rank(axis=1)
    out = []
    for k in range(horizon):
        future = next_return.shift(-k).reindex(index=signal.index, columns=signal.columns).rank(axis=1)
        out.append(_mean_row_corr(ranked_signal.to_numpy(), future.to_numpy()))
    return np.nan_to_num(np.array(out))


def _mean_row_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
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


def build_market(exp_dir: Path, s: AdvisorSettings, date, held: list[str]) -> Market:
    close = prices_wide(exp_dir)
    date = pd.Timestamp(date)
    signal = signal_on(exp_dir, s.models, date, s.confidence)
    notes = []

    # candidates: best signals + everything currently held that the models know
    tradable = signal.index[close.loc[date, signal.index].notna().to_numpy()]
    signal = signal.loc[tradable]
    keep = list(signal.sort_values(ascending=False).index[: s.candidates])
    keep += [t for t in held if t in signal.index and t not in keep]
    signal = signal.loc[keep]
    tickers = list(signal.index)

    returns = close.pct_change(fill_method=None)
    realised = returns.loc[:date].tail(60).std().reindex(tickers)
    vol = realised.fillna(realised.median())
    df = pd.Series(np.inf, index=tickers)
    if s.method == "probabilistic" and s.vol_model:
        dist = distribution_on(exp_dir, s.vol_model, date).reindex(tickers)
        vol = dist["std"].fillna(vol)
        df = dist["df"].fillna(np.inf).clip(lower=2.5)
        notes.append(f"volatility and tails from {s.vol_model}")

    ic = ic_by_horizon(exp_dir, s.models, s.horizon_days, close)
    cumulative_ic = max(float(ic.sum()), 0.0)
    if s.method == "probabilistic" and s.mean_model:
        dist = distribution_on(exp_dir, s.mean_model, date).reindex(tickers)
        own_ic = ic_by_horizon(exp_dir, [s.mean_model], s.horizon_days, close)
        persistence = max(own_ic.sum(), 0.0) / own_ic[0] if own_ic[0] > 0 else 0.0
        mu = dist["loc"].fillna(0.0).to_numpy() * persistence
        notes.append(f"expected returns: {s.mean_model}'s mean x {persistence:.2f} (signal persistence)")
    else:
        mu = cumulative_ic * vol.to_numpy() * signal.to_numpy()
        notes.append(f"expected returns: cumulative IC over {s.horizon_days} days = {cumulative_ic:.4f} "
                     f"(next day: {ic[0]:+.4f}) x volatility x score")
    if cumulative_ic == 0 and not s.mean_model:
        notes.append("the blend showed no skill on the validation period: expected returns are zero, "
                     "so the result is the lowest-risk portfolio")

    if s.risk_model == "factorvae":
        split = "live" if (exp_dir / "factorvae" / "live_risk_extras.npz").exists() and \
            _split_of(exp_dir, "factorvae", date) == "live" else "test"
        risk = FactorVAERisk(exp_dir, split)(date, tickers)
        notes.append("co-movement from FactorVAE's factors")
    else:
        risk = pca_risk(returns, date, tickers, vol, n_factors=10, window=250)
        notes.append("co-movement from 10 PCA factors of the last 250 days")

    return Market(tickers, close.loc[date, tickers].to_numpy(float), np.asarray(mu, float),
                  vol.to_numpy(float), df.to_numpy(float), risk, signal, notes)


# --------------------------------------------------------------------- simulation --
def simulate(market: Market, horizon: int, n: int, seed: int = 0) -> np.ndarray:
    """(n, stocks) simulated returns over the holding period.

    Each day: factor shocks (shared, through the exposures) + stock-specific shocks.
    With finite tail parameters the stock shocks are Student-t and the factor shocks are
    scaled by a common random "market stress" variable, so crashes hit many stocks on
    the same day. Shocks are standardised so the variances match the risk model.
    """
    rng = np.random.default_rng(seed)
    exposures, idio_sd = market.risk.exposures, np.sqrt(np.maximum(market.risk.idio, 0))
    df = market.df
    fat = np.isfinite(df).any()
    market_df = float(np.median(df[np.isfinite(df)])) if fat else np.inf
    total = np.zeros((n, len(market.tickers)))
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
        total += factors @ exposures.T + shocks * idio_sd
    return total + market.mu


# ---------------------------------------------------------------------- optimiser --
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
    constraints.append(cp.sum(w) <= invested if s.allow_cash else cp.sum(w) == invested)
    if frozen.any():
        constraints.append(w[frozen] == current[frozen])
    h = s.horizon_days

    if s.method == "probabilistic":
        losses = -(scenarios @ w)
        zeta = cp.Variable()
        cvar = zeta + cp.sum(cp.pos(losses - zeta)) / (0.05 * len(scenarios))
        constraints.append(cvar <= s.max_cvar)
        objective = market.mu @ w - trading_cost - 1e-3 * cvar   # tiny tie-break towards less risk
    else:
        factor = market.risk.exposures.T @ w
        variance = cp.sum_squares(factor) + cp.sum(cp.multiply(market.risk.idio, cp.square(w)))
        daily_cap = (s.max_volatility / np.sqrt(TRADING_DAYS)) ** 2
        constraints.append(variance <= daily_cap)
        objective = market.mu @ w - trading_cost - 1e-3 * h * variance
    problem = cp.Problem(cp.Maximize(objective), constraints)
    _solve(problem)
    if w.value is None and frozen.any():
        # The positions that must stay already break the risk limit: drop the limit, penalise risk instead.
        risk_term = cvar if s.method == "probabilistic" else variance * TRADING_DAYS
        problem = cp.Problem(cp.Maximize(market.mu @ w - trading_cost - risk_term), constraints[:-1])  # last = cap
        _solve(problem)
    if w.value is None:
        raise RuntimeError(f"No portfolio meets the limits ({problem.status}). Raise the risk limit, the "
                           "maximum weight, or allow cash.")
    weights = np.clip(np.asarray(w.value).ravel(), 0, None)
    weights[weights < 1e-5] = 0.0
    return weights


def _solve(problem: cp.Problem) -> None:
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        problem.solve()


# ------------------------------------------------------------------------- advice --
@dataclass
class Choice:
    name: str
    weights: np.ndarray       # share of the money per candidate stock (after rounding)
    shares: np.ndarray
    cash: float
    cost: float               # money paid to trade into it
    trades: int


def evaluate_choice(choice: Choice, capital: float, scenarios: np.ndarray, hold_value: np.ndarray | None) -> dict:
    """Outcome over the holding period, in money, from the simulated scenarios."""
    value = scenarios @ (choice.weights * capital)            # profit per scenario before costs
    pnl = value - choice.cost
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

    close = prices_wide(exp_dir)
    known = {t: q for t, q in holdings.items() if t in close.columns and q > 0}
    unknown = sorted(t for t, q in holdings.items() if t not in close.columns and q > 0)
    market = build_market(exp_dir, s, date, list(known))
    outside = {t: q for t, q in known.items() if t not in market.tickers}  # e.g. no forecast that day
    if unknown:
        market.notes.append(f"not in the data, left unchanged: {', '.join(unknown)}")
    if outside:
        market.notes.append(f"no forecast on this date, left unchanged: {', '.join(outside)}")

    price = market.price
    current_shares = np.array([known.get(t, 0.0) for t in market.tickers])
    held_value = float(current_shares @ price)
    capital = held_value + s.budget
    if capital <= 0:
        raise ValueError("Nothing to invest: add a budget or current holdings.")
    current = current_shares * price / capital
    cost = s.cost_bps / 1e4
    scenarios = simulate(market, s.horizon_days, s.scenarios, s.seed)

    def to_choice(name: str, weights: np.ndarray) -> Choice:
        target = weights * capital / price
        if s.whole_shares:
            target = np.floor(target + 1e-9)
        changed = np.abs(target - current_shares) > 1e-9
        traded = np.abs(target - current_shares) * price
        fees = float(traded.sum() * cost + s.fee_per_trade * changed.sum())
        cash = capital - float(target @ price) - fees
        if cash < 0 and s.whole_shares:  # rounding + fees overshot: sell/buy one share less of the biggest
            biggest = np.argmax(target * price)
            target[biggest] -= np.ceil(-cash / price[biggest])
            return to_choice_from_shares(name, target)
        return Choice(name, target * price / capital, target, cash, fees, int(changed.sum()))

    def to_choice_from_shares(name: str, target: np.ndarray) -> Choice:
        changed = np.abs(target - current_shares) > 1e-9
        fees = float((np.abs(target - current_shares) * price).sum() * cost + s.fee_per_trade * changed.sum())
        return Choice(name, target * price / capital, target, capital - float(target @ price) - fees, fees,
                      int(changed.sum()))

    # Room for fees so the trades stay affordable: invest at most (capital - expected fees).
    invested = max(1.0 - 2 * cost - s.fee_per_trade * min(len(price), 50) / capital, 0.5)
    ideal = optimise(market, s, current, scenarios, cost=0.0, invested=invested, keep_bigger=False)

    def cost_aware(frozen: np.ndarray) -> np.ndarray:
        """Optimise with proportional costs; then drop trades that are too small for the fixed fee.

        A fixed fee per trade cannot be put into the convex problem directly. Instead, each
        trade's expected gain (expected return x amount - proportional cost) is compared with
        the fee; trades that don't cover it, or are below ``min_trade``, are cancelled and the
        rest is optimised again (a few rounds).
        """
        frozen = frozen.copy()
        weights = optimise(market, s, current, scenarios, cost=cost, frozen=frozen, invested=invested)
        for _ in range(5):
            delta = weights - current
            amount = np.abs(delta) * capital
            gain = (market.mu * delta - cost * np.abs(delta)) * capital
            drop = (amount > 1e-6) & ~frozen & ((amount < s.min_trade) | (gain < s.fee_per_trade))
            if not drop.any():
                break
            frozen |= drop
            weights = optimise(market, s, current, scenarios, cost=cost, frozen=frozen, invested=invested)
        return weights

    nothing_frozen = np.zeros(len(price), dtype=bool)
    best = cost_aware(nothing_frozen)
    if held_value > 0:
        # "Don't switch": keep every current position, put only the new cash to work.
        holding = current_shares > 0
        keep = cost_aware(holding) if s.budget > 0 else current
        choices = [to_choice_from_shares("do nothing", current_shares.astype(float)),
                   to_choice("keep holdings, invest new cash", keep) if s.budget > 0 else None,
                   to_choice("rebalance (cost-aware)", best),
                   to_choice("full switch to ideal", ideal)]
        choices = [c for c in choices if c is not None]
        baseline = choices[1] if s.budget > 0 else choices[0]
    else:
        choices = [to_choice("invest", best), to_choice("ideal ignoring costs", ideal)]
        baseline = None

    base_pnl = scenarios @ (baseline.weights * capital) - baseline.cost if baseline else None
    table = pd.DataFrame([evaluate_choice(c, capital, scenarios, base_pnl) for c in choices])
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
            "chosen": chosen.name, "scenarios_pnl": {c.name: scenarios @ (c.weights * capital) - c.cost for c in choices},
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
