# DeepTrader

[![tests](https://github.com/datdutchguytho/DeepTrader/actions/workflows/tests.yml/badge.svg)](https://github.com/datdutchguytho/DeepTrader/actions/workflows/tests.yml)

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
streamlit run app/Home.py
```

The dashboard is a workflow:

1. **Data**: download prices from Yahoo Finance (e.g. the 50-stock preset since 2010,
   about a minute), import the ~1000 most traded US stocks from Stooq's free bulk zip
   (`d_us_txt.zip`), upload your own CSV, or generate a synthetic market with a planted
   lead-lag effect. Datasets are saved under `data/datasets/` and reused, so the
   download happens once.
2. **Models** (optional): every hyper-parameter of every model, explained, with presets and
   checks; set a model's own training settings (e.g. a smaller batch for MASTER). Saved
   settings are used by the Train page.
3. **Train**: start from a config file (each one explains itself), pick a dataset and
   models, adjust any setting (hover ⓘ for what it does), press **Start**.
   `quick_test.yaml` checks the installation in under a minute.
4. **Monitor**: opens automatically. Shows the stage (loading data / training / done),
   overall progress, a per-model table with epoch, batch, losses, validation rank IC
   and time left, live curves, the program's log, and a **Stop** button.
5. **Results** and **Model Insights**: compare the models. With `walk_forward_folds` set,
   each model is also retrained on earlier periods and judged on several test periods
   ([docs/walk_forward.md](docs/walk_forward.md)).

The same from a terminal:

```bash
python -m stockml.data.datasets download --name us_large_cap_50 --universe us_large_cap_50 --start 2010-01-01
python -m stockml.run --config configs/us_stocks.yaml        # or quick_test.yaml, synthetic.yaml
python -m stockml.config                                     # every setting, explained
python -m stockml.run --config configs/probabilistic.yaml   # v0.2: distribution models
python -m stockml.portfolio --exp-dir runs/<experiment> --models lightgbm gru   # optimised portfolio
```

Useful flags: `--models gru cross_attention` (run a subset), `--epochs 3`, `--device cuda`.
Config files are explained in [docs/configs.md](docs/configs.md).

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
| `ewma_vol`, `garch` 🎲 | `models/volatility.py` | no: classical volatility forecasts | [volatility](docs/models/volatility.md) |
| `gru_t` 🎲 | `models/distributional.py` | via market features | [gru_t](docs/models/gru_t.md) |
| `factorvae` 🎲 | `models/factorvae.py` | yes: learned latent factors | [factorvae](docs/models/factorvae.md) |

🎲 = predicts a full return distribution (mean, spread, tails), scored on the
Distributions page; see `configs/probabilistic.yaml`. Any network can also report
its uncertainty with MC dropout (`training.mc_dropout_samples`).

Each doc explains the architecture, the reasoning behind it, the differences from
the original paper, and the references.

## Dashboard pages

* **Home**: the workflow, all experiments, and the leaderboard of the selected one.
* **Data**: create datasets (download / upload / synthetic), then explore one: candles,
  return distribution, correlation and *lead–lag* heatmaps, autocorrelation, per-feature
  IC, data availability.
* **Train**: the experiment form, generated from the config with an explanation per setting;
  checks and suggested values for your data size and models (apply with one click); save it
  as a new config file or start it.
* **Monitor**: live progress per model (updated every few batches), validation rank IC of
  all networks, per-batch loss, gradient norms, learning rate, epoch times, architecture,
  log, Stop, *Finish now* (keep the best epoch so far) and *Skip* (go to the next model).
* **Results**: rank IC with confidence intervals, IC distributions, rolling and cumulative
  IC, quantile returns, validation-vs-test check, cumulative returns, drawdowns, rolling
  Sharpe, turnover, monthly IC heatmap, gross-vs-net, score scatter, IC per stock.
* **Distributions**: risk forecasts of the 🎲 models: NLL/CRPS table, calibration and
  PIT charts, VaR exceedances, volatility over time, a fan chart per stock.
* **Strategy Backtest**: how the Trade Advisor's decisions would have done over a past
  period, in money: fixed fees, interest on cash, vs SPY / world ETFs, every model alone
  vs the blend. Broker preset for Trade Republic. See [docs/portfolio.md](docs/portfolio.md).
* **Trade Advisor**: what to buy and sell now: the best portfolio for your budget, trading costs and
  current holdings, imported from Trade Republic or another broker, ETFs you hold outside the
  dataset included (deterministic mean-variance, or probabilistic CVaR on simulated
  fat-tailed outcomes), whether switching pays, the orders, and the chance of a profit over
  1 week to 6 months; all in euros if you like, with the dollar's swings in the risk. See [docs/optimiser.md](docs/optimiser.md);
  exactly how it optimises, and alternatives: [docs/optimisation.md](docs/optimisation.md).
* **Model Insights**: stock-to-stock attention heatmaps (with the true links on synthetic
  data), "who does stock X look at", attention over time, MASTER's feature gate,
  LightGBM feature importance.
* **Docs**: every model and all the maths (LaTeX), searchable, with a table of every setting.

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

* **`No module named 'stockml'` when running `python -m stockml...` in a terminal.** The
  project isn't installed in the Python you're running. In the project folder, with the
  virtual environment active: `python -m pip install -e ".[pretrained]"` (use `python -m pip`
  so it installs into that same Python, not e.g. Anaconda's). Or prefix the command with
  `PYTHONPATH=src` (macOS/Linux) / run `$env:PYTHONPATH="src"` first (Windows PowerShell).
  The dashboard doesn't need this.
* **`Library not loaded: @rpath/libomp.dylib` (macOS, LightGBM).** LightGBM needs the
  OpenMP runtime: `brew install libomp` once (Homebrew: https://brew.sh).
* **Windows.** Everything runs on Windows (tested on every push). Use PowerShell: activate
  the environment with `.venv\Scripts\Activate.ps1`. To keep the PC awake overnight, set
  *Settings → System → Power → Sleep* to *Never* while plugged in; schedule daily runs with
  the Task Scheduler.
* **`OMP: Error #15 ... libomp.dylib already initialized` (macOS).** PyTorch and LightGBM
  each ship an OpenMP runtime, and loading both in one process aborts. `stockml.run`
  therefore trains every model in its own process, and the LightGBM process never imports
  PyTorch (`tests/test_pipeline.py` checks this). If you import both yourself (e.g. in a
  notebook), restart the kernel between them rather than setting `KMP_DUPLICATE_LIB_OK`.
* **A model shows `failed` in the dashboard.** The Monitor page shows the error and the
  traceback. The other models keep running. Exit code −9 (or 137) means the process ran
  out of memory: lower `batch_size` (the Train page warns about large attention models).
* **Chronos / Kronos fail.** `pip install -e ".[pretrained]"`; Kronos also needs its code:
  `git clone https://github.com/shiyu-coder/Kronos external/Kronos` (don't install its
  requirements.txt). Both download weights from Hugging Face on first use. The Train page
  checks all of this before you start.

## Tests

```bash
pytest -q
```

Includes a look-ahead test: changing future prices must not change past features.
