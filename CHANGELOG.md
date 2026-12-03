# Changelog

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
