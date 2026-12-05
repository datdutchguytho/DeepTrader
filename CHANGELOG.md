# Changelog

## 0.6.11

- Fixed: a backtest that also tests each model alone failed with `KeyError: Timestamp(...)` when a model had forecasts for only part of the period (Chronos and Kronos with a small `max_days`). Such a model is now skipped as "alone" with a note in the log and on the Results tab (`skipped_alone` in the summary).
- Fixed: in a blend, on days one model has no forecast the other models now carry the signal; before, the blend had no signal at all on those days.

## 0.6.10

- Fixed: since 0.6.7 the backtest's Progress panel no longer refreshed itself, so a started backtest looked like nothing was happening until the page reloaded. It refreshes every 2 seconds again (a test guards this), and a new backtest is listed at once.
- New backtest settings in five sections: 1 Models, 2 Period and comparison, 3 Money, costs and interest, 4 Market view and cash, 5 Risk and limits. Broker and Method sit above them; section 5 only shows the settings of the chosen method.

## 0.6.9

- Strategy Backtest → Results → *In money* → **How much of this is luck?**: the return without the best day and without the best 5 days, the best day with the stock that moved the portfolio most, and the stocks that made and lost the most money. A warning when one day carries more than 30% of the growth, when one stock made more than 30% of the profit, or when the result falls behind SPY without its 5 best days. Works for older backtests too (the stock names only for backtests run with this version).
- Backtests save, per day, the stock that moved each portfolio most (`<portfolio>_best_stock`, `_best_stock_gain`) and the money made per stock (`top_winners`, `top_losers` in the summary).

## 0.6.9

- Strategy Backtest → Results: *top* and *equal weight* are off by default under *Show* (click to add them). Equal weight buys every stock, so with a fixed fee per trade it pays thousands of fees on day 1 (-26% with 10,000 and ~2,700 stocks), which squashed the charts.

## 0.6.8

- Strategy Backtest → Results → *In money*: a row against the S&P 500 for the chosen portfolio: the same start money in SPY, the difference in money and in percentage points, the difference per year, and the share of days the portfolio was ahead. Older backtests get it too (from the saved SPY prices, in your currency).
- Every new backtest is compared with SPY when its prices are saved on the Data page, even if it isn't ticked under *Compare with*.

## 0.6.7

- Running backtests show the time left and when they will finish ("about 1 h 20 min left, done around 13:05"). After the first 3 decisions the pace is measured (time per decision so far × decisions left); before that the rough estimate from the settings stands in, marked as such.

## 0.6.6

- The risk model ("Volatility and tails from") is no longer garch by default: both the Strategy Backtest and the Trade Advisor list the distribution models best first by their validation NLL and pick the best one, with each model's score shown in the picker. The engine does the same when `vol_model` is left empty. The test period stays untouched.

## 0.6.5 (2026-12-05)

* **Backtest time estimate**: before starting a backtest that may take more than two hours, the
  Strategy Backtest page says how long (decisions × portfolios × optimisations, measured: one
  probabilistic optimisation takes ~2.5 s over 200 stocks, ~140 s over 2000) and what makes it
  faster; *Run anyway* or *Change settings*. The Trade Advisor warns when *Stocks considered*
  is above 500 with the probabilistic method.

## 0.6.4 (2026-12-04)

* **Big datasets start fast**: the features are computed once per experiment and saved
  (`_market_data.pkl`, removed when the run ends or is stopped); every model's process loads
  them in about a second instead of recomputing them from the prices (minutes with ~2700
  stocks, for each model, even `random`). The Monitor says what a model is doing while it
  loads, and shows the new "saving data" stage.

## 0.6.3 (2026-12-04)

* **Long runs from the dashboard**: the Train page has *Keep this computer awake until the run
  is done* (on by default; `stockml.run --keep-awake`: caffeinate on macOS, the Windows power API,
  systemd-inhibit on Linux) and says that the run continues after closing the tab and the
  dashboard. On Windows a run also leaves the terminal's job object, so closing the terminal
  doesn't end it.
* `stockml.run --patience N --dataset NAME` overrides, next to `--epochs`.

## 0.6.2 (2026-12-04)

* **Windows**: the dashboard's background jobs (downloads, training, backtests, tuning) work on
  Windows. Checking a job no longer uses POSIX-only calls (`os.WNOHANG`; `os.kill(pid, 0)`, which
  on Windows sends Ctrl+C); Stop ends the whole process tree (`taskkill /T`); jobs start without a
  console window.
* Every text file is read and written as UTF-8 (Windows defaulted to cp1252: docs with "→" or
  "≈" failed to load, logs failed to write); job output is forced to UTF-8.
* Status files are replaced with a short retry (Windows refuses while the dashboard reads them).
* CI also runs on Windows and macOS; a test fails when a file is opened without an encoding.
* macOS: a missing OpenMP library for LightGBM now says `brew install libomp` instead of a
  `dlopen` error. README troubleshooting for `No module named 'stockml'`, libomp and Windows.

## 0.6.1 (2026-12-04)

* **Expected growth of stocks** (`equity_premium`: none / fixed / history, `premium_rate`): the
  models only rank stocks, so the optimiser assumed the average stock earns 0 while cash earns
  interest, and kept the money in cash whenever the edge was small. Now every stock can be
  expected to earn the cash rate plus a premium (default 5% a year in the dashboard) or the
  stocks' own past average; the models' ranking decides which stocks. On the Trade Advisor and
  the Strategy Backtest; the outlook uses the same growth (not added twice).
* **Most in cash** (`max_cash`): keep at least a given share invested (the risk limit gives way
  if needed).
* Without a fixed fee, trades the optimiser chose are no longer cancelled for a small expected
  loss (they may be needed for the risk limit or the cash cap). Infeasible "fully invested" with
  few stocks now invests as much as `max_weight` allows instead of failing.
* **Chronos / Kronos**: they don't train, they forecast every scored day; the Monitor now shows
  "test day i of N" with the time left instead of an endless "evaluating". `device: auto`
  (Mac GPU / CUDA / CPU, with MPS fallback to the CPU), Chronos scores the last 250 days by
  default. The macOS "MallocStackLogging" message is no longer passed to the jobs; the Hugging
  Face token warning is explained in the docs (optional; `hf auth login`).

## 0.6.0 (2026-12-03)

* **Paper trading** (`stockml.portfolio.paper`): follow the Trade Advisor's advice with
  pretend money from today on. Marks to market every new day, decides every holding period,
  logs trades and each decision's predicted outlook next to what then happened.
  Started from the Trade Advisor; new **Paper Trading** page with value chart, decisions
  (predicted vs realised), holdings, trades and the schedule command.
* **Daily runs**: `python -m stockml.daily --paper NAMES --update --retrain` downloads new
  prices, retrains into a new experiment and steps the paper portfolios; cron example in
  `docs/portfolio.md`.
* CI: actions bumped to `checkout@v5` / `setup-python@v6` (Node 24).

## 0.5.8 (2026-12-03)

* **Continuous integration**: `.github/workflows/tests.yml` lints (pyflakes) and runs the
  test suite on Python 3.11 and 3.13 on every push and pull request, with CPU-only PyTorch.
  Badge in the README.
* Missing dependencies found by a clean install: `scikit-learn` (peer groups) and
  `openpyxl` (broker statement import). `pyflakes` added to the `dev` extra.

## 0.5.7 (2026-12-03)

* **Tuning** (Models page → *Find good settings automatically*; `python -m stockml.tuning`):
  random search over sensible ranges of a model's important settings, each trial trained on
  an experiment's training period and judged by its validation rank IC (test never looked
  at); trial 1 = the current settings. Runs in the background with progress and Stop; the
  trials table, best vs current, and the gain luck alone would explain with that many
  trials; *Use the best settings* loads them into the form. Documented in
  docs/walk_forward.md.

## 0.5.6 (2026-12-03)

* **Skill-weighted blend** (`blend_weights: ic`; Trade Advisor *Weigh the models*, Strategy
  Backtest): weights ∝ C⁻¹·IC from the validation period (C = how alike the models' scores
  are, shrunk halfway), no weight for models without skill, equal weights as the fallback.
  Used for the signal, the IC behind the expected returns and the live forecast; shown in the
  advice notes and the backtest caption (`selection.ic_weights`). On the example experiment
  the blend's test rank IC rose from 0.057 to 0.086.
* Currency: when the exchange rate isn't saved yet, the Trade Republic preset counts in dollars
  with a hint instead of stopping the page with an error.

## 0.5.5 (2026-12-03)

* **Extended features** (`data.feature_set: extended`, Train page → Features): 12-1
  momentum, distance to the 52-week high, lottery effect (max daily return), beta,
  idiosyncratic volatility, Amihud illiquidity, **learned peer groups** (k-means on trailing
  correlations, regrouped every 63 days, no look-ahead; `data.peer_groups`) with the peer
  group's return and the return relative to it, and five **market-regime** features
  (drawdown, trend, volatility ratio, co-movement, breadth). Missing long-window values count
  as the day's average instead of removing the stock. Look-ahead and training tests;
  documented in docs/data.md. On the 150-stock Stooq test set, test rank IC: lightgbm
  0.029 → 0.026, gru 0.026 → 0.027 (within noise), so `basic` stays the default.

## 0.5.4 (2026-12-03)

* **Survivorship bias.** `stockml.data.survivorship` reports whether any stock stops trading
  before the data ends; the Data page (Explore) and Strategy Backtest results warn when a
  dataset holds only survivors and say how to judge the result instead. A held stock that
  stops trading is sold at its last price plus the **delisting return** (`delisting_return`,
  default −30%, Shumway 1997), also in the equal-weight and top comparisons; payouts are
  saved per portfolio (`<name>_delisted`, `summary["survivorship"]`).
* Deflated Sharpe: the spread of Sharpe ratios is measured on trials over the same days
  (at least 5), otherwise the no-skill variance 1/T is used; the luck threshold is no longer
  distorted by backtests of different lengths.

## 0.5.3 (2026-12-03)

* **Calibration: did the predictions come true?** Every backtest decision records the Trade
  Advisor outlook's forecast until the next decision (chance of profit, 5/50/95% outcomes,
  same risk model, costs included) next to what happened (`calibration.parquet`,
  `summary["calibration"]`). Strategy Backtest → Results: predicted vs actual share of
  profitable periods, share inside the 5-95% range and below the 5% worst case, Brier skill,
  reliability chart and PIT histogram per portfolio, and a warning when the tails are too
  thin. Documented in docs/portfolio.md.

## 0.5.2 (2026-12-03)

* **Deflated Sharpe ratio and trial counting** (Strategy Backtest): every backtest logs its
  portfolios as trials (`portfolios/_trials.jsonl`; reruns of the same settings don't count
  twice, deleting a backtest doesn't remove them, older backtests are added automatically).
  The Results table shows the *chance of real skill* (probabilistic Sharpe ratio, corrects
  for few days, skew and fat tails) and the same *after all trials* (deflated Sharpe ratio),
  the Sharpe reachable by luck from that many tries, and the list of trials.
  Results page: the best IC t-stat expected by luck from the number of models compared.
  `stockml.portfolio.overfitting`, documented in docs/portfolio.md.

## 0.5.1 (2026-12-03)

* **Your currency** (Trade Advisor and Strategy Backtest; `home_currency`, `stock_currency`,
  `fx_cost_bps`): money is counted in euros (or GBP, CHF) by converting every price with the
  exchange rate of its day, so the dollar's swings are part of the volatility, PCA risk, CVaR,
  outlook and backtest values. Distribution-model volatility is converted with the stock's
  sensitivity to the rate. Optional conversion cost per trade. Dollar-listed benchmarks are
  converted, euro-listed ones are not. The Trade Republic preset uses EUR. The rate
  (`EURUSD=X`) is saved on the Data page like a benchmark (`stockml.data.fx`).

## 0.5.0 (2026-12-03)

* **Walk-forward testing** (`data.walk_forward_folds`): every model is also retrained on
  earlier periods with a growing training window and tested on the period after each; all
  test periods are scored as one long out-of-sample test. Results page: period
  *walk-forward*, rank IC per test period, fold details. Monitor: fold k/K and progress over
  all folds. Market features are re-standardised per fold. Checks warn when folds don't fit
  and about the training time. See docs/walk_forward.md.

## 0.4.2 (2026-12-03)

* The outlook takes volatility, fat tails and co-movement from a distribution model (GARCH by
  default) even when the advice used the deterministic method, whose normal shocks understate
  the worst cases. Selectable under *Risk and tails from*; the source is shown under the
  charts (`advisor.outlook_market`).
* **Profit outlook** (Trade Advisor): the recommended portfolio bought now and held for 1
  week to 6 months, simulated with the advice's risk model: distribution curve of the profit
  (loss red, profit blue), chance of a profit, expected and median profit, 5% worst case,
  chance of losing more than 10%, chance of profit day by day and a fan chart of the range.
  Compared with *do nothing* when you hold stocks. Optional market growth (the stocks'
  long-run average) or none. `advisor.outlook`, documented in docs/optimiser.md.

## 0.4.1 (2026-12-03)

* **Strategy Backtest: every model in every chart.** With *Also test each model alone* (now on
  by default) each model's portfolio is saved like the blend: value, costs, positions, cash,
  predicted risk and holdings. The Results tab has one row of **Show** toggles (blend, each
  model alone, top, equal weight, benchmarks) that applies to all tables and charts: value
  before/after costs, drawdowns, predicted vs realised risk, turnover, positions, cash, top-10
  concentration, the money figures and the holdings. Backtests made before this version show
  only the blend in the position/cash/risk charts.
* **Running and results separated**: progress bars, logs, Stop and Remove (for unfinished
  runs) are on the New backtest tab, for every backtest still running in the experiment; the
  Results tab lists only finished backtests. *Blend a different set* moved to the New
  backtest tab.

## 0.4.0 (2026-12-03)

* **Models page**: every hyper-parameter of all 18 models with an explanation, default and
  range, grouped (architecture, regularisation, training, prediction); changed values are
  marked; presets per model (small for a CPU, default, large for a GPU, ...); checks against
  a dataset's size; the number of weights of a network; a table of all models with your
  settings. Saved to `data/model_settings.yaml` (only the changes) and used by the Train
  page on top of the config file. The catalogue is `stockml/models/params.py`; a test checks
  it against the defaults in the code.
* **Training settings per model**: `models: {master: {train: {batch_size: 2}}}` overrides the
  shared `train:` section for one model. The checks look at each model's own settings and
  put a suggested fix where the setting lives. `params.json` records what each model used.
* **New settings**: `lr_decay_factor` and `lr_decay_patience` (the learning-rate schedule was
  fixed at 0.5 / 2 epochs), `ff_mult` for the attention models, `encoder_layers` for
  cross_attention, `num_layers` for gru_t and factorvae. Defaults keep the old behaviour.

## 0.3.0 (2026-12-03)

* **Docs page rebuilt**: grouped navigation (Start, Using the lab, The maths, Models), search
  across all documents, an *On this page* contents list, buttons for links between documents,
  images, shareable links (`/Docs?doc=models-master`), download as Markdown.
* **The maths in LaTeX**: new *Scores, ranks and blends* (features, standardisation, losses,
  each model's score, IC / rank IC / ICIR / t-stat, ranking backtest, rank z-scores,
  confidence, blending, automatic selection, Grinold's rule) and *All models at a glance*;
  every model document has a *The maths* section (LSTM/GRU gates, attention, iTransformer,
  DTML, MASTER, FactorVAE, Student-t GRU, boosting, EWMA/GARCH, Chronos/Kronos); evaluation,
  backtest and advisor formulas converted to LaTeX. Rendering is checked in a browser and by
  `test_docs_parse_for_the_dashboard`.
* Fix: the Train-page check no longer claims dropout does nothing in a one-layer LSTM/GRU (the
  output layer has dropout too). The `momentum` description now says 20 days (what it uses).

* **Import from Trade Republic** (Trade Advisor → Current portfolio): the official
  transaction export (CSV, or the same table as Excel) becomes positions (bought − sold per
  ISIN). Other brokers' files work if they have an ISIN/ticker and a quantity column; a plain
  list of positions works too. ISINs are mapped to tickers from a built-in list of common
  ETFs, a saved map (`data/isin_map.csv`), or OpenFIGI. The cash balance is estimated.
* **Holdings outside the dataset** (ETFs such as `EUNL.DE`, other markets, crypto): their
  prices are fetched from Yahoo (converted to USD) and they are kept unchanged by every
  choice, but count in the money and in the risk (co-movement with the stocks). Before,
  they were ignored.
* **Checks before training** (Train page): warnings and suggested values for the data size
  and the chosen models (heads that don't divide the size, patience ≥ epochs, too few
  validation/test days, attention memory, unknown hyper-parameters, missing packages or
  Kronos code, ...), applied with one click. `stockml.advice.check`.
* **Finish now / Skip** on the Monitor page: *Finish* stops training the current model
  after the batch and keeps its best epoch (networks and LightGBM), *Skip* kills it and
  moves on to the next model (status `skipped`).
* Fix **Chronos**: chronos-forecasting 2.x renamed the `context` argument (the run failed
  with *missing 'inputs'*). Predictions are now batched.
* **Kronos**: clear messages when its code is not cloned, a dependency is missing or the
  weights can't be downloaded; predictions in batches (less memory); the crash exit codes
  are explained (−9 = out of memory). Don't install Kronos's own requirements.txt.

* Durations read as 42 s / 6 min 21 s / 2 h 05 min / 1 d 3 h everywhere (Monitor table,
  leaderboard train time, backtest progress, the training log).
* **Y-axis switch** on the Monitor page (losses, gradient norm): linear, log, or *zoom on
  validation* (fits the axis to the validation loss). Log works for losses that go to 0 or
  below by showing the distance above the lowest value. Learning rate is always on a log
  axis. Strategy Backtest: linear / log for the value charts.
* Fix: the IC over the holding period (and the automatic selection) used returns after the
  end of the validation period, i.e. from the test period, for the last `horizon` days.
  Lags measured on fewer than 60 validation days now count as 0.
* **Automatic blend selection** on the validation period (`auto_select`): drop models
  without significant next-day IC (t ≥ 2) or whose signal reverses over the holding
  period, then add models one by one only while they improve the blend. Strategy Backtest
  checkbox and Trade Advisor button, with the reason for every model.
* Pages renamed: **Portfolio → Strategy Backtest** (how the advice would have done) and
  **Optimiser → Trade Advisor** (what to do now).
* **Interest on cash**: none, fixed, or the ECB deposit rate of each day (as Trade Republic
  pays it, accrued daily, paid monthly), in the backtest and in the advisor's decision.
  Broker preset *Trade Republic*: €1 per order, 10 bps spread, ECB rate.
* **Each model alone**: the backtest can repeat itself for every model separately; the
  Results tab compares them with the blend and can run a blend of any subset.
* The progress bar shows under *Run backtest*, includes a preparing step, and the results
  appear by themselves when done.
* `top` comparison: the top 10% of all stocks with a forecast (was: of the candidates).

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
