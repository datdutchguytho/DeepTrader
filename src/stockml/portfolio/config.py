"""Settings of one portfolio backtest (every setting is explained on the Portfolio page)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from stockml.config import opt


@dataclass
class PortfolioConfig:
    name: str = opt("portfolio", "results go to runs/<experiment>/portfolios/<name>/")
    models: list[str] = opt([], "models whose scores are blended (standardised and averaged)")
    split: str = opt("test", "period to backtest; 'valid' to tune settings, then 'test' once",
                     choices=["test", "valid"])
    style: str = opt("long_only", "long_only: invest 100% in stocks, no shorting; long_short: as much short "
                                  "as long (market-neutral)", choices=["long_only", "long_short"])
    max_weight: float = opt(0.05, "maximum weight per stock (0.05 = 5% of the portfolio)")
    gross_exposure: float = opt(2.0, "long_short only: total of long + short positions (2 = 100% long, 100% short)")
    risk_aversion: float = opt(10.0, "how strongly risk is avoided; higher = more diversified, closer to "
                                     "the minimum-risk portfolio")
    cost_bps: float = opt(10.0, "trading cost per trade in basis points (0.01%); ~5 for mega-caps, 10-30 "
                                "for mid/small caps")
    rebalance_every: int = opt(1, "trading days between rebalances (1 = daily, 5 = weekly). The models predict one "
                                   "day ahead, so slower rebalancing wastes most of the signal")
    smoothing_halflife: float = opt(0.0, "average the signal over past days (half-life in days); 0 = off. "
                                         "Smoother signals trade less")
    ic: float | None = opt(None, "how predictive the signal is (rank IC); empty = measured on the "
                                 "validation period")
    vol_source: str = opt("realized", "per-stock volatility used for alpha and risk: 'realized' (60-day) "
                                      "or the name of a distribution model (garch, gru_t, ...)")
    risk_model: str = opt("pca", "'pca': statistical factors from past returns; 'factorvae': FactorVAE's "
                                 "learned factors (needs that model)")
    n_factors: int = opt(10, "pca: number of factors")
    risk_window: int = opt(250, "pca: trading days of history used to estimate co-movement")
    confidence: bool = opt(False, "shrink scores the model is unsure about (needs mc_dropout_samples > 0)")
    last_days: int = opt(0, "backtest only the last N trading days of the period (252 = the last year); 0 = all")
    benchmarks: list[str] = opt([], "index funds to compare with, e.g. SPY (S&P 500) or URTH (MSCI World); add "
                                    "them on the Data page, Benchmarks tab")
    top_frac: float = opt(0.1, "comparison portfolios: buy the top (and short the bottom) fraction")
    extra: dict = field(default_factory=dict, metadata={"help": "free-form notes"})

    def to_dict(self) -> dict:
        return asdict(self)
