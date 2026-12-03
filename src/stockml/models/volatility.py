"""Classic volatility models: they forecast how much each stock will move, not where.

* ``ewma_vol`` - RiskMetrics (J.P. Morgan, 1996): tomorrow's variance is an exponentially
  weighted average of past squared returns, ``var(t) = lam * var(t-1) + (1 - lam) * r(t)^2``
  with ``lam = 0.94``. One fixed rule for every stock; nothing is fitted except the
  tail shape. The baseline every risk model must beat.
* ``garch`` - GARCH(1,1) with Student-t shocks (Bollerslev 1986, 1987), fitted per stock:
  ``var(t) = omega + alpha * shock(t)^2 + beta * var(t-1)``. Like EWMA, but each stock
  gets its own speed of reaction (alpha), memory (beta), long-run level
  (omega / (1 - alpha - beta)) and tail thickness. Fitted with the ``arch`` package
  (Sheppard) on the training period only, then run forward with fixed parameters.

Both capture *volatility clustering*: calm and turbulent periods each persist, so
recent squared returns predict tomorrow's spread well. That is why volatility, unlike
the direction of returns, is quite predictable.

As ranking models they score stocks by **low** predicted volatility, the "low-volatility
anomaly" (calmer stocks have had better risk-adjusted returns; Ang et al. 2006,
Frazzini & Pedersen 2014). Their ranking metrics therefore test that effect.
Their main output is the ``Distribution``, used by the Distributions and Portfolio pages.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import optimize, stats

from stockml.data import features as feat
from stockml.data.dataset import MarketData
from stockml.models.base import Distribution, Predictor


MIN_STD = 1e-3  # 0.1% a day: stale prices (no trades) would otherwise give a zero-width forecast


def daily_returns(data: MarketData) -> np.ndarray:
    """Return of each stock from day t-1 to day t, shape (T, N); NaN where unknown."""
    close = feat.to_wide(data.prices)["close"].reindex(index=data.dates, columns=data.tickers)
    return close.pct_change(fill_method=None).to_numpy()


def fit_student_df(z: np.ndarray) -> float:
    """Degrees of freedom of a unit-variance Student-t that best fits standardised returns ``z``."""
    z = z[np.isfinite(z)]

    def negative_log_likelihood(nu: float) -> float:
        scale = np.sqrt((nu - 2) / nu)  # scale that gives the t distribution variance 1
        return -stats.t.logpdf(z, nu, scale=scale).sum()

    return float(optimize.minimize_scalar(negative_log_likelihood, bounds=(2.1, 100), method="bounded").x)


def t_scale(std: np.ndarray, nu) -> np.ndarray:
    """Scale parameter of a Student-t with standard deviation ``std``."""
    return std * np.sqrt((np.asarray(nu) - 2) / np.asarray(nu))


class VolatilityModel(Predictor):
    """Shared parts: ``self.var`` (T, N) is the variance forecast for the return t -> t+1."""

    var: np.ndarray
    mean: np.ndarray | float = 0.0
    nu: np.ndarray | float = np.inf

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        return -np.sqrt(np.maximum(self.var[data.splits[split]], MIN_STD ** 2))  # calm stocks first

    def predict_distribution(self, data: MarketData, split: str) -> Distribution:
        days = data.splits[split]
        std = np.sqrt(np.maximum(self.var[days], MIN_STD ** 2))
        nu = np.broadcast_to(np.asarray(self.nu, dtype=float), std.shape)
        loc = np.broadcast_to(np.asarray(self.mean, dtype=float), std.shape)
        return Distribution(loc=loc.copy(), scale=t_scale(std, nu), df=nu.copy())


class EWMAVolatility(VolatilityModel):
    name = "ewma_vol"

    def __init__(self, lam: float = 0.94, **_):
        self.lam = lam

    def fit(self, data: MarketData, logger) -> None:
        returns = daily_returns(data)
        train = data.splits["train"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # stocks listed after the training period
            start = np.nanvar(returns[: train[-1] + 1], axis=0)
        start = np.where(np.isfinite(start) & (start > 0), start, np.nanmedian(start[start > 0]))

        var = np.empty_like(returns)
        previous = start
        for t in range(len(returns)):
            r = returns[t]
            # missing return (not listed yet / holiday): keep yesterday's estimate
            previous = np.where(np.isfinite(r), self.lam * previous + (1 - self.lam) * r ** 2, previous)
            var[t] = previous
        self.var = var

        # Tail thickness from the training period: returns divided by the forecast std.
        z = data.label_raw[train] / np.sqrt(np.maximum(var[train], MIN_STD ** 2))
        self.nu = fit_student_df(np.where(data.mask[train], z, np.nan))
        logger.save_json("fitted.json", {"lambda": self.lam, "student_df": self.nu})


class GARCHModel(VolatilityModel):
    name = "garch"

    def __init__(self, min_days: int = 250, **_):
        self.min_days = min_days

    def fit(self, data: MarketData, logger) -> None:
        try:
            from arch import arch_model  # only needed here
        except ImportError as error:
            raise ImportError("GARCH needs the 'arch' package, new in version 0.2. Install it with "
                              "`pip install -e .` (or `pip install arch`) in the project folder, then "
                              "restart the dashboard.") from error

        returns = daily_returns(data)
        train = data.splits["train"]
        # EWMA as the fallback for stocks with too little history to fit a GARCH model.
        fallback = EWMAVolatility()
        fallback.fit(data, logger)

        n_days, n_stocks = returns.shape
        self.var = fallback.var.copy()
        self.mean = np.zeros(n_stocks)
        self.nu = np.full(n_stocks, fallback.nu)
        fitted = []
        for i in range(n_stocks):
            history = returns[1: train[-1] + 2, i]  # returns known by the end of the training period
            history = history[np.isfinite(history)]
            if len(history) >= self.min_days:
                params = self._fit_one(arch_model, history)
                if params is not None:
                    self.var[:, i], self.mean[i], self.nu[i] = self._filter(returns[:, i], params, history)
                    fitted.append({"ticker": data.tickers[i], **{k: float(v) for k, v in params.items()}})
            if (i + 1) % 25 == 0 or i + 1 == n_stocks:
                logger.status("training", progress=(i + 1) / n_stocks, fitted=len(fitted), stocks=n_stocks)

        logger.save_json("fitted.json", {"stocks_fitted": len(fitted), "stocks_ewma_fallback": n_stocks - len(fitted),
                                         "parameters": fitted})

    @staticmethod
    def _fit_one(arch_model, history: np.ndarray) -> dict | None:
        """Maximum-likelihood GARCH(1,1)-t on returns in percent (better for the optimiser)."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = arch_model(100 * history, mean="Constant", vol="GARCH", p=1, q=1,
                                    dist="t").fit(disp="off", show_warning=False)
            params = result.params
            values = {"mu": params["mu"], "omega": params["omega"], "alpha": params["alpha[1]"],
                      "beta": params["beta[1]"], "nu": params["nu"]}
            ok = all(np.isfinite(v) for v in values.values()) and values["nu"] > 2.05
            return values if ok and values["alpha"] + values["beta"] < 1.0 else None
        except Exception:  # a stock the optimiser cannot fit keeps the EWMA forecast
            return None

    @staticmethod
    def _filter(returns: np.ndarray, p: dict, history: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Run the fitted recursion over all days: variance forecast for t -> t+1 at each day t."""
        r = 100 * returns
        var = np.empty_like(r)
        previous = np.var(100 * history)
        for t in range(len(r)):
            shock = r[t] - p["mu"]
            if np.isfinite(shock):
                previous = p["omega"] + p["alpha"] * shock ** 2 + p["beta"] * previous
            else:  # no return today: expected value of the shock^2 is the variance itself
                previous = p["omega"] + (p["alpha"] + p["beta"]) * previous
            var[t] = previous
        return var / 100 ** 2, p["mu"] / 100, p["nu"]
