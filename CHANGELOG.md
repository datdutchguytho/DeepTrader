# Changelog

## 0.3.0 (2026-12-03)

* **Portfolio backtest = Optimiser decision.** The Portfolio page replays the Optimiser on
  every rebalance day (default monthly), in money: budget, proportional costs **and fixed
  fees per trade**, whole shares, cash, volatility or CVaR limit, deterministic or
  probabilistic. Start and end value and fees paid are reported. Long-short and the old
  risk-aversion optimiser (`optimizer.py`) are removed; ranking skill is on the Results page.
* More robust solving (rescaled problem, fallback solvers).

* **Benchmarks**: compare portfolios with the S&P 500 (SPY), MSCI World (URTH), ACWI, ...
  added from the Stooq zip, Yahoo or a CSV (Data page → Benchmarks; `python -m
  stockml.data.benchmarks`). Excess return, beta, alpha, tracking error, information
  ratio, up/down capture.
* Portfolio backtests can cover only the end of the period (`last_days`, e.g. last year).
* `configs/last_year.yaml`: test on the most recent 12 months.

* **Optimiser page** (7): the best portfolio for a budget, proportional costs and fixed
  fees, starting from your current holdings (table or CSV). Deterministic mode:
  Grinold expected returns + PCA risk, mean-variance with a volatility limit.
  Probabilistic mode: volatility, tails and factors from distribution models, simulated
  outcomes, CVaR limit. Compares do nothing / keep and invest new cash / cost-aware
  rebalance / full switch, with the probability that switching beats not switching,
  an efficient frontier, and a downloadable order list in whole shares.
* Expected returns over a holding period use the measured decay of the signal's IC.
* Training also forecasts the **newest day** in the data (split `live`), so advice is
  about tomorrow, not the last test day.
* Stooq import: explains why fewer stocks than requested qualify; dataset name follows the
  number of stocks; duplicate tickers across folders removed.
* Docs: optimiser, and what the backtest costs are exactly.
* Pages renumbered: Model Insights 8, Docs 9.

## 0.2.0 (2026-12-03)

### Probabilistic models: predict a distribution, not just a score
* `ewma_vol`: RiskMetrics EWMA volatility with Student-t tails.
* `garch`: GARCH(1,1)-t per stock (`arch` package), fitted on the training period.
* `gru_t`: GRU with a Student-t head trained by maximum likelihood (DeepAR-style).
* `factorvae`: FactorVAE (Duan et al., AAAI 2022): learned latent factors, mean and risk
  per stock, and a factor risk model for the portfolio.
* `chronos`: now also reports its sample spread as a distribution.
* MC dropout for every network: `training.mc_dropout_samples` saves a `score_std` per
  prediction.
* New scores: NLL, CRPS, coverage, PIT, VaR exceedances, volatility rank IC.
* Synthetic market: optional stock-specific volatility differences, GARCH clustering and
  fat tails (`idio_vol_spread`, `idio_garch`, `tail_df`), so risk models have something to find.
* New config `configs/probabilistic.yaml`.

### Portfolio construction
* `stockml.portfolio`: blend models (rank z-scores, optional MC-dropout confidence),
  Grinold expected returns, PCA or FactorVAE factor risk, cvxpy optimiser with
  costs and limits, long-only or long-short, backtest against simple portfolios.
* CLI: `python -m stockml.portfolio --help`.

### Dashboard
* **5 · Distributions**: score table, calibration, PIT histograms, volatility over time,
  VaR exceedances, a fan chart per stock.
* **6 · Portfolio**: settings form, live progress, wealth, drawdowns, predicted vs
  realised risk, turnover, holdings.
* Model Insights and Docs moved to pages 7 and 8.

### Other
* New dependencies: `arch`, `cvxpy`.
* Docs: volatility, gru_t, factorvae, portfolio, evaluation of distributions.

## 0.1.0

First version: 12 ranking models, datasets (Yahoo, Stooq, CSV, synthetic), training with
live monitoring, evaluation and the Streamlit dashboard.
