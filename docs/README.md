# Documentation overview

This lab compares models on one well-defined task:

> **Every trading day t, rank all stocks by their expected return from the close of
> day t to the close of day t+1, using only information available at the close of day t.**

That is *cross-sectional* prediction: the question is "which stocks will do better
than the others tomorrow", not "will the market go up". Predicting the overall
market reliably beats the historical average only rarely (Goyal & Welch, 2008;
Goyal, Welch & Zafirov, 2024). Relative ranking is where machine learning has a
documented, replicated edge (Gu, Kelly & Xiu, 2020).

## How to read the docs

| Document | What it covers |
|---|---|
| [Data](data.md) | Which data to use, where to get it, and the traps (survivorship bias, look-ahead) |
| [Scores, ranks and blends](scores.md) | **The maths**: features, losses, scores, IC, rank z-scores, blending, expected returns |
| [Evaluation](evaluation.md) | Rank IC, ICIR, t-stats, backtests, distribution scores, and how not to fool yourself |
| [Strategy Backtest](portfolio.md) | The Strategy Backtest: how the advice would have done, in money |
| [Trade Advisor](optimiser.md) | The Trade Advisor: what to buy and sell now; importing your holdings |
| [How the portfolio is optimised](optimisation.md) | **The maths** of the optimiser, and other strategies worth trying |
| [All models at a glance](models/overview.md) | All 18 models at a glance |
| [Baselines](models/baselines.md) | Random, historical mean, momentum, reversal |
| [LightGBM](models/lightgbm.md) | Gradient-boosted trees: the classical bar to beat |
| [LSTM and GRU](models/lstm_gru.md) | Recurrent networks, Fischer & Krauss style |
| [iTransformer](models/itransformer.md) | Attention across stocks, one token per stock |
| [DTML](models/dtml.md) | Attention-LSTM per stock + market context + attention across stocks |
| [MASTER](models/master.md) | Market-guided gating, attention over time *and* across stocks |
| [Cross-stock attention](models/cross_attention.md) | The "history of many stocks -> one target" design, with its ablation |
| [Pretrained: Chronos and Kronos](models/pretrained.md) | Kronos, Chronos, TimesFM, Moirai and published reference numbers |
| [Student-t GRU (gru_t)](models/gru_t.md) | A GRU that forecasts a whole Student-t distribution |
| [FactorVAE](models/factorvae.md) | A learned factor model: returns, risk and correlations |
| [Volatility: EWMA and GARCH](models/volatility.md) | EWMA and GARCH: the classical risk forecasts |

## The shared pipeline (what every model gets)

```
prices (date, ticker, OHLCV)
   │
   ├─ 9 stock features per day ── standardised across stocks each day ──► x: (N stocks, L days, 9)
   ├─ 7 market features per day ── standardised with training statistics ─► market: (L days, 7)
   └─ label = return close t → close t+1 ── standardised across stocks ──► y: (N,)
```

* One training example is **one day with all stocks** (shape `N × L × F`). Models that
  look at a single stock (LSTM, GRU, LightGBM) simply process the N stocks
  independently with shared weights; models with cross-stock attention use all N together.
* The data is split by time: train → (embargo) → validation → (embargo) → test.
  Validation is used for early stopping only; the test period is touched once.
* All neural models share one training loop (`src/stockml/training/trainer.py`):
  AdamW, masked MSE (or IC) loss, gradient clipping, learning-rate halving on
  plateaus, early stopping on validation rank IC. The formulas are in [Scores, ranks and blends](scores.md).

## Code map

```
src/stockml/
  config.py               YAML -> dataclasses
  data/                   datasets (download/generate/save), sources, features, MarketData + Dataset
  models/                 one module per model + registry.py (name -> class)
  training/               shared trainer + RunLogger (writes live logs for the dashboard)
  evaluation/             metrics (IC, rank IC, ...) and backtests
  run.py                  CLI: run an experiment
  dashboard/              loaders + Plotly charts used by app/
app/                      Streamlit dashboard (Home + pages/)
configs/                  experiment configs
```
