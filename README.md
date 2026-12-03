# DeepTrader

A readable Python lab for comparing machine-learning models that **rank stocks by
their expected next-day return**: from simple rules and LightGBM to LSTMs and
attention models that look across stocks (iTransformer, DTML, MASTER, and a
cross-stock attention model). Everything shows up in a Streamlit dashboard with
live training curves, backtests and attention maps.

> ⚠️ Research and learning code. The backtests are simplified and are not
> evidence that a strategy would make money. Nothing here is investment advice.

![Learned attention on the synthetic market: the model attends to the true leaders (orange circles)](docs/images/model_insights.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 1. a synthetic market with a planted lead-lag effect (no download, ~15 min on a laptop CPU)
python -m stockml.run --config configs/synthetic.yaml

# 2. open the dashboard (also lets you start runs)
streamlit run app/Home.py
```

Real data (Yahoo Finance, 50 large US stocks since 2010):

```bash
python -m stockml.data.sources --universe us_large_cap_50 --start 2010-01-01
python -m stockml.run --config configs/us_stocks.yaml
```

Your own data: a CSV with `date,ticker,open,high,low,close,volume`, see `configs/csv_example.yaml`.

Useful flags: `--models gru cross_attention` (run a subset), `--epochs 3` (smoke test),
`--device cuda`.

## Models

| Name | Module | Looks across stocks? | Docs |
|---|---|---|---|
| `random`, `historical_mean`, `momentum`, `reversal` | `models/baselines.py` | – | [baselines](docs/models/baselines.md) |
| `lightgbm` | `models/lightgbm_model.py` | via relative features only | [lightgbm](docs/models/lightgbm.md) |
| `lstm`, `gru` | `models/rnn.py` | no | [lstm_gru](docs/models/lstm_gru.md) |
| `itransformer` | `models/itransformer.py` | yes: one token per stock | [itransformer](docs/models/itransformer.md) |
| `dtml` | `models/dtml.py` | yes: + market context | [dtml](docs/models/dtml.md) |
| `master` | `models/master.py` | yes: over time *and* stocks, market gate | [master](docs/models/master.md) |
| `cross_attention` / `cross_attention_off` | `models/cross_attention.py` | yes / ablation without | [cross_attention](docs/models/cross_attention.md) |
| `chronos`, `kronos` (optional) | `models/pretrained/` | no: zero-shot foundation models | [pretrained](docs/models/pretrained.md) |

Each doc explains the architecture, the reasoning behind it, the differences from
the original paper, and the references.

## Dashboard pages

* **Home**: run status and the test-period leaderboard.
* **Data**: candles, return distribution vs normal, correlation and *lead–lag* heatmaps,
  autocorrelation, per-feature IC, data availability.
* **Training**: start experiments; live loss curves, validation IC per epoch, per-batch
  loss, gradient norms, learning rate, epoch times, architecture.
* **Results**: rank IC with confidence intervals, IC distributions, rolling and cumulative
  IC, quantile returns, validation-vs-test check, cumulative returns, drawdowns, rolling
  Sharpe, turnover, monthly IC heatmap, gross-vs-net, score scatter, IC per stock.
* **Model Insights**: stock-to-stock attention heatmaps (with the true links on synthetic
  data), "who does stock X look at", attention over time, MASTER's feature gate,
  LightGBM feature importance.
* **Model Docs**: these documents, inside the app.

![Results page](docs/images/results.png)

## How it fits together

```
configs/*.yaml ─► stockml.run ─► data (features, splits) ─► each model: fit → predict → evaluate
                                                                  │
                                         runs/<experiment>/<model>/  (live JSONL logs, parquet results)
                                                                  │
                                                   streamlit run app/Home.py
```

* `docs/README.md`: the task, shared pipeline and code map
* `docs/data.md`: which data to use and the traps (survivorship, look-ahead)
* `docs/evaluation.md`: metrics, backtests and a protocol that avoids fooling yourself

## Adding a model

1. Create `src/stockml/models/my_model.py` with a `StockNet` subclass:
   `forward(x (B,N,L,F), market (B,L,M), mask (B,N)) -> scores (B,N)`.
2. Register it in `NEURAL_NETS` in `src/stockml/models/registry.py`.
3. Add `my_model: {}` to the `models:` section of a config.

Training, logging, evaluation and all dashboard pages work automatically. Return
attention maps from `insight_tensors()` to see them on the Model Insights page.

## Troubleshooting

* **`OMP: Error #15 ... libomp.dylib already initialized` (macOS).** PyTorch and LightGBM
  each ship an OpenMP runtime, and loading both in one process aborts. `stockml.run`
  therefore trains every model in its own process, and the LightGBM process never imports
  PyTorch (`tests/test_pipeline.py` checks this). If you import both yourself (e.g. in a
  notebook), restart the kernel between them rather than setting `KMP_DUPLICATE_LIB_OK`.
* **A model shows `failed` in the dashboard.** The Training page shows the error and the
  traceback. The other models keep running.

## Tests

```bash
pytest -q
```

Includes a look-ahead test: changing future prices must not change past features.
