# Portfolio: from scores to weights

Code: `src/stockml/portfolio/` · dashboard page **6 · Portfolio** · CLI `python -m stockml.portfolio`

> A research tool, not investment advice. A good backtest is necessary, not sufficient.

The models output a score per stock and day. This module turns those scores into
portfolio weights in four steps, then backtests the result against simple comparisons.

```
scores of several models ─► 1 blend ─► 2 expected returns ─► 4 optimiser ─► weights ─► backtest
past returns / FactorVAE ─────────────► 3 risk model ──────────┘
```

## 1 · Blend (`signals.py`)

* Each model's scores are converted to **ranks** each day, then to a z-score
  (uniform ranks mapped through the normal quantile). Ranks make models with very
  different score scales comparable and ignore outliers.
* Optional **confidence**: with MC dropout (`training.mc_dropout_samples > 0`) each score
  has a standard deviation; scores the model is unsure about are shrunk by
  `1 / (1 + (sd / typical sd)²)`.
* The z-scores are averaged across models; optional exponential smoothing over days
  (`smoothing_halflife`) reduces trading.

## 2 · Expected returns: Grinold's rule

```
expected return_i = IC × volatility_i × z_i
```

Grinold & Kahn's "alpha = IC × volatility × score": a signal with a rank IC of 0.03 earns
on average 0.03 standard deviations per unit of score. The IC is the blend's rank IC on
the **validation** period (clipped to [0, 0.2]); if it is ≤ 0, expected returns are zero
and the optimiser builds the minimum-risk portfolio. Volatility is the 60-day realised
volatility or, with `vol_source`, a distribution model's forecast (e.g. `garch`).

## 3 · Risk model (`risk.py`)

The optimiser needs the covariance between all pairs of stocks. With 1000 stocks that is
500 000 numbers, far too many to estimate from a few hundred days. A **factor model**
needs far fewer:

```
covariance = B Fᵀ F Bᵀ + diag(specific variance)
```

* `pca` (default): the `n_factors` main components of the last `risk_window` days of
  returns (shrinks noise like Ledoit & Wolf, 2004, but scales to many stocks).
* `factorvae`: the factor exposures and stock-specific risk predicted by the FactorVAE
  model for each day.

## 4 · Optimiser (`optimizer.py`, cvxpy)

```
maximise   αᵀw − risk_aversion × wᵀΣw − cost × |w − w_current| / holding days
```

| Style | Constraints |
|---|---|
| `long_only` | w ≥ 0, Σw = 1, w ≤ `max_weight` |
| `long_short` | Σw = 0, Σ\|w\| ≤ `gross_exposure`, \|w\| ≤ `max_weight` |

* The cost term makes the optimiser trade only when the expected gain exceeds the cost.
  It is divided by the expected holding period (`rebalance_every`), because the gain of
  a trade is earned on every day the position is held.
* `rebalance_every` defaults to 1 (daily), because the models predict one day ahead. On
  `probabilistic.yaml`, `cross_attention` alone, long-short: daily rebalancing gave a net
  Sharpe of 3.3 (the naive top/bottom 10% portfolio: 2.0, with 2.4× the turnover);
  weekly rebalancing lost money after costs. Weekly is 5× faster to backtest for a quick look.

**Rebalancing less often** (`rebalance_every`, e.g. 21 ≈ monthly): the weights are then held
for that many days, but a daily signal fades. The expected returns therefore use the
*average* IC over the holding period, measured on the validation period (how well today's
score ranks the returns 1, 2, ... h days later), not the next-day IC.

## Backtest (`backtest.py`)

* Between rebalances the weights **drift** with prices; costs are charged on the
  traded amount, `cost_bps` per trade.
* Compared with: `equal_weight` and `top` (equal-weighted top 10% of the blend) for
  long-only; `top_bottom` (long top 10%, short bottom 10%) for long-short.
* Reported: annual return before and after costs, volatility, Sharpe, maximum drawdown,
  turnover, cost per year, average number of positions, and **predicted vs realised
  volatility** (a check on the risk model).

Outputs: `runs/<experiment>/portfolios/<name>/` with `config.json`, `daily.parquet`,
`weights.parquet` and `summary.json`.

## Benchmarks: S&P 500, world ETFs

Add index funds on the Data page → *Benchmarks* (from the Stooq zip, Yahoo or a CSV), then
choose them on the Portfolio page. `last_days` (e.g. 252 = the last year) restricts the
backtest to the end of the period. Each benchmark is bought and held (no costs), using the
same timing as the portfolio: the return on day *d* is from the close of *d* to the next close.

| Measure | Meaning |
|---|---|
| excess return | portfolio − benchmark, per year |
| beta | how much the portfolio moves when the benchmark moves 1% |
| alpha | return per year not explained by beta × benchmark |
| tracking error | volatility of the difference |
| information ratio | excess return / tracking error (≈ the Sharpe ratio of beating the index) |
| up / down capture | share of the benchmark's up (down) days' return the portfolio got |

Things to keep in mind:

* **Like for like.** The long-only portfolio is the one to compare with an index. A long-short
  portfolio is market-neutral by design (beta ≈ 0); judge it by Sharpe ratio and alpha.
* **Same universe, same currency, same dividends.** The stocks are the ~1000 most traded US
  stocks in dollars, so SPY (S&P 500) is the closest index; URTH/ACWI add non-US stocks.
  A euro-listed fund (IWDA, VWCE) mixes in the EUR/USD rate. Yahoo prices include dividends;
  use the same source for stocks and benchmark.
* **Survivorship.** Stooq mostly lacks delisted companies, which flatters a stock portfolio
  against an index that held the losers too, especially over long periods.
* **One year is short.** With ~15% volatility, a 5% difference in one year is within luck
  (standard error of a one-year excess return ≈ the tracking error).
* For an honest "last year" test, train on data up to just before it: `configs/last_year.yaml`.

## What to hold now

The backtest answers "what would this have earned". For a decision about today, with your
budget, costs and current holdings, see the **Optimiser** page ([optimiser.md](optimiser.md)).

## Command line

```bash
python -m stockml.portfolio --exp-dir runs/probabilistic_2026... --name blend \
    --models lightgbm gru cross_attention --style long_short --vol-source garch
python -m stockml.portfolio --help        # every setting
```

## Tuning without fooling yourself

Choose settings on `--split valid`, then run `test` **once**. Each extra test run spends
some of the test period's credibility (see Evaluation → protocol).

## References

* Grinold, R., Kahn, R. (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill.
* Ledoit, O., Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *J. Portfolio Management* 30.
* Boyd, S. et al. (2017). Multi-period trading via convex optimization. *Foundations and Trends in Optimization* 3.
* Diamond, S., Boyd, S. (2016). CVXPY: a Python-embedded modeling language for convex optimization. *JMLR* 17.
* DeMiguel, V., Garlappi, L., Uppal, R. (2009). Optimal versus naive diversification: how inefficient
  is the 1/N portfolio strategy? *Rev. Financial Studies* 22.
