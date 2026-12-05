"""Settings of one portfolio backtest (every setting is explained on the Portfolio page).

The backtest replays the Optimiser's decision on every rebalance day, so most settings
are the Optimiser's (``AdvisorSettings``); the holding period is the rebalancing interval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from stockml.config import opt
from stockml.portfolio.advisor import AdvisorSettings


@dataclass
class PortfolioConfig:
    name: str = opt("portfolio", "results go to runs/<experiment>/portfolios/<name>/")
    models: list[str] = opt([], "models whose scores are blended (standardised and averaged)")
    split: str = opt("test", "period to backtest; 'valid' to tune settings, then 'test' once",
                     choices=["test", "valid"])
    last_days: int = opt(0, "backtest only the last N trading days of the period (252 = the last year); 0 = all")
    benchmarks: list[str] = opt([], "index funds to compare with, e.g. SPY (S&P 500) or URTH (MSCI World); add "
                                    "them on the Data page, Benchmarks tab")
    auto_select: bool = opt(False, "choose the blend automatically from 'models' on the validation period: "
                                   "drop models without significant skill, then add models only while they "
                                   "improve the blend")
    min_t: float = opt(2.0, "auto_select: minimum t-statistic of a model's validation IC (2 = unlikely luck)")
    each_model: bool = opt(False, "also backtest every model on its own (same settings), to see what each "
                                  "one adds to the blend")
    rebalance_every: int = opt(21, "trading days between decisions (1 = daily, 5 = weekly, 21 = monthly); also "
                                   "the holding period the optimiser plans for")
    # --- the Optimiser's settings -------------------------------------------------------
    method: str = opt("deterministic", "deterministic: scores + historical risk, volatility limit; "
                                       "probabilistic: distribution models + simulated outcomes, CVaR limit",
                      choices=["deterministic", "probabilistic"])
    budget: float = opt(10_000.0, "money at the start")
    cost_bps: float = opt(10.0, "trading cost in basis points of each trade's value (spread + commission)")
    fee_per_trade: float = opt(1.0, "fixed fee per trade (buying or selling one stock = one trade)")
    max_volatility: float = opt(0.20, "deterministic: maximum annualised volatility of the portfolio")
    max_cvar: float = opt(0.05, "probabilistic: maximum average loss in the worst 5% of outcomes over the "
                                "holding period")
    max_weight: float = opt(0.10, "maximum share of the money in one stock when buying")
    allow_cash: bool = opt(True, "allow keeping part of the money in cash")
    max_cash: float = opt(1.0, "largest share of the money that may stay in cash (1 = any, 0.05 = always at "
                               "least 95% invested)")
    equity_premium: str = opt("none", "what stocks earn on average besides the models' edge: none, fixed "
                                      "(cash rate + premium_rate) or history (the stocks' average so far)",
                              choices=["none", "fixed", "history"])
    premium_rate: float = opt(0.05, "equity_premium fixed: expected return of stocks above cash per year")
    cash_interest: str = opt("none", "interest on cash: none, fixed (cash_rate per year) or ecb (the ECB deposit "
                                     "rate of each day, not below 0, as Trade Republic pays)",
                             choices=["none", "fixed", "ecb"])
    cash_rate: float = opt(0.0, "cash interest per year when cash_interest is fixed (0.025 = 2.5%)")
    whole_shares: bool = opt(True, "trade whole shares only")
    candidates: int = opt(200, "consider only this many stocks with the best signal (plus the holdings)")
    vol_model: str = opt("", "probabilistic: distribution model for volatility and tails (e.g. garch)")
    mean_model: str = opt("", "probabilistic: expected returns from this distribution model's mean "
                              "(empty = blended scores)")
    risk_model: str = opt("pca", "co-movement between stocks: 'pca' or 'factorvae'", choices=["pca", "factorvae"])
    confidence: bool = opt(False, "shrink scores the models are unsure about (MC dropout)")
    blend_weights: str = opt("equal", "how the models' scores are combined: equal, or ic = weighted by "
                                      "their skill on the validation period (models that say the same "
                                      "thing share their weight)", choices=["equal", "ic"])
    min_trade: float = opt(0.0, "skip trades smaller than this amount of money")
    scenarios: int = opt(1000, "probabilistic: simulated outcomes per decision")
    home_currency: str = opt("", "your account's currency, e.g. EUR: all money (prices, values, profit, risk) "
                                 "is counted in it, with the exchange rate of each day; empty = the stocks' "
                                 "currency (no conversion)")
    stock_currency: str = opt("USD", "currency the stock prices are in")
    fx_cost_bps: float = opt(0.0, "extra cost per trade for converting currency, in basis points (e.g. 25 at "
                                  "brokers that convert automatically; 0 at Trade Republic, which trades US "
                                  "stocks in euros, the conversion being in the spread)")
    delisting_return: float = opt(-0.30, "return on a held stock whose prices end before the data does "
                                         "(delisted): sold at the last price times (1 + this). -0.30 follows "
                                         "Shumway (1997) for performance delistings; 0 for takeovers")
    top_frac: float = opt(0.1, "comparison portfolio 'top': equal weights in this top fraction of the signal")
    extra: dict = field(default_factory=dict, metadata={"help": "free-form notes"})

    def to_dict(self) -> dict:
        return asdict(self)

    def to_cli(self) -> list[str]:
        """The same settings as command-line options for ``python -m stockml.portfolio``."""
        args = []
        for key, value in self.to_dict().items():
            option = f"--{key.replace('_', '-')}"
            if key == "extra":
                continue
            if isinstance(value, bool):
                args.append(option if value else f"--no-{key.replace('_', '-')}")
            elif isinstance(value, list):
                args += [option, *map(str, value)]
            else:
                args += [option, str(value)]
        return args

    def advisor_settings(self) -> AdvisorSettings:
        """The Optimiser settings this backtest replays."""
        shared = {k: v for k, v in self.to_dict().items() if k in AdvisorSettings.__dataclass_fields__}
        return AdvisorSettings(**{**shared, "horizon_days": self.rebalance_every})


def estimated_seconds(cfg: "PortfolioConfig", test_days: int = 252) -> float:
    """Rough running time of a backtest: decisions x optimisations x time per optimisation.

    Measured on a laptop CPU: the probabilistic method's CVaR optimisation over 1000 scenarios
    takes ~2.5 s with 200 stocks and ~140 s with 2000 (it grows faster than the square of the
    stocks considered); about 8 optimisations per decision (the choices compared, the
    cost-aware re-optimisation). The deterministic method is ~20x faster.
    """
    import math

    days = cfg.last_days or test_days
    decisions = math.ceil(days / max(cfg.rebalance_every, 1)) + 1
    portfolios = 1 + (len(cfg.models) if cfg.each_model and len(cfg.models) > 1 else 0)
    stocks = max(cfg.candidates, 10)
    per_solve = 2.5 * (stocks / 200) ** 1.75 * (cfg.scenarios / 1000)
    if cfg.method != "probabilistic":
        per_solve /= 20
    return decisions * portfolios * 8 * per_solve
