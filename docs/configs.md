# Config files

A **config file** (`configs/*.yaml`) is a saved set of choices for one experiment:
which data, which models, and how to train and evaluate them. The **Train** page
fills in its form from a config file. You can change anything there and save the
result as a new config file. A run from the terminal uses the same files:

```bash
python -m stockml.run --config configs/synthetic.yaml
```

Every run also copies its full config into `runs/<experiment>/config.json`, so any
result can be reproduced.

## The files that come with the repo

| File | Data | Models | Use it to |
|---|---|---|---|
| `quick_test.yaml` | small synthetic market, generated on the fly | 4 baselines, LightGBM, a small GRU, 3 epochs | check the installation (under a minute) |
| `synthetic.yaml` | synthetic market with 4 planted leader stocks | all 12 | see which models find a known cross-stock pattern (~5 min on CPU) |
| `us_stocks.yaml` | saved dataset `us_large_cap_50` (download it on the Data page) | all 12, smaller networks | the real test: train 2010–2019, validate 2020–21, test 2022+ |
| `large_universe.yaml` | dataset `us_top1000` (import the Stooq zip on the Data page) | baselines, LightGBM, GRU, cross_attention | the scaled-up test: ~1000 stocks, train 2005–2016, test 2020+ (hours on CPU) |
| `probabilistic.yaml` | synthetic market with volatility clustering and fat tails, 40 stocks | baselines, LightGBM, EWMA, GARCH, GRU and cross_attention (with MC dropout), gru_t, FactorVAE | compare distribution forecasts and build portfolios (~10 min on CPU) |
| `last_year.yaml` | dataset `us_top1000`, updated to now | reversal, LightGBM, GRU, cross_attention, GARCH | test on the most recent 12 months against SPY / world ETFs (Strategy Backtest page, *last year*) |
| `csv_example.yaml` | your own CSV file | a selection | template for your own data (uploading the CSV on the Data page is easier) |

## Structure

```yaml
name: us_large_cap            # results go to runs/us_large_cap_<date>_<time>/

data:                         # WHICH prices, and how to split the days
  source: dataset             # dataset (saved on the Data page) | synthetic | csv
  dataset: us_large_cap_50
  lookback: 20                # days of history each model sees
  train_end: "2019-12-31"     # or train_frac / valid_frac
  valid_end: "2021-12-31"     # test = everything after (minus embargo_days)

train:                        # HOW the neural networks are trained
  epochs: 30                  # maximum; early stopping usually ends sooner
  patience: 6                 # stop after 6 epochs without a better validation rank IC
  batch_size: 16
  lr: 0.0005

backtest:                     # how scores become the portfolios on the Results page
  top_frac: 0.2
  cost_bps: 5

models:                       # name: {hyper-parameters}, trained in this order
  reversal: {}
  lightgbm: {num_leaves: 15}
  gru: {hidden_size: 32, dropout: 0.2}
  master:
    d_model: 32
    train: {batch_size: 2}    # this model's own training settings (see below)
```

### Training settings per model

The `train:` section is shared by all neural networks. A model can override any of
`epochs`, `batch_size`, `lr`, `weight_decay`, `patience`, `monitor`, `loss`,
`lr_decay_factor`, `lr_decay_patience`, `grad_clip`, `seed` and `mc_dropout_samples` with a
`train:` block inside its own entry, as `master` does above (attention across many stocks
needs a lot of memory, so a smaller batch). `device` and `log_every` stay the same for the
whole run. The settings each model actually used are saved in `runs/<experiment>/<model>/params.json`.

### The Models page

The **Models** page of the dashboard shows every hyper-parameter of every model with an
explanation, its default and a sensible range, grouped into *Architecture*, *Regularisation*,
*Training* and *Prediction*. It has presets (small for a CPU, default, large for a GPU),
checks against a dataset's size, and a count of the network's weights. Saved settings go to
`data/model_settings.yaml` (only the values that differ from the defaults), and the Train
page lays them over the chosen config file. A config saved from the Train page contains the
merged values, so `python -m stockml.run --config <file>` reproduces the run; the command line
itself does not read `data/model_settings.yaml`.

Settings that are left out take their default. Defaults and explanations for every
setting are in `src/stockml/config.py`, listed in the table below (on the Docs page),
and printed by `python -m stockml.config`. Model hyper-parameters are the
arguments of each model class's `__init__`, described in `docs/models/`; the full list with
explanations and ranges is in `src/stockml/models/params.py` and on the Models page.
