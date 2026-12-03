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
| [data.md](data.md) | Which data to use, where to get it, and the traps (survivorship bias, look-ahead) |
| [evaluation.md](evaluation.md) | Rank IC, ICIR, t-stats, backtests, and how not to fool yourself |
| [models/baselines.md](models/baselines.md) | Random, historical mean, momentum, reversal |
| [models/lightgbm.md](models/lightgbm.md) | Gradient-boosted trees: the classical bar to beat |
| [models/lstm_gru.md](models/lstm_gru.md) | Recurrent networks, Fischer & Krauss style |
| [models/itransformer.md](models/itransformer.md) | Attention across stocks, one token per stock |
| [models/dtml.md](models/dtml.md) | Attention-LSTM per stock + market context + attention across stocks |
| [models/master.md](models/master.md) | Market-guided gating, attention over time *and* across stocks |
| [models/cross_attention.md](models/cross_attention.md) | The "history of many stocks -> one target" design, with its ablation |
| [models/pretrained.md](models/pretrained.md) | Kronos, Chronos, TimesFM, Moirai and published reference numbers |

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
  plateaus, early stopping on validation rank IC.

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
