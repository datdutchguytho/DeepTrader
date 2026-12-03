# Strategy Backtest: from scores to money

(Page 6, *Strategy Backtest*. The decision itself is the *Trade Advisor*, page 7: [optimiser.md](optimiser.md).)

Code: `src/stockml/portfolio/` · dashboard page **6 · Portfolio** · CLI `python -m stockml.portfolio`

> A research tool, not investment advice. A good backtest is necessary, not sufficient.

The models output a score per stock and day. This module turns those scores into
portfolio weights in four steps, then backtests the result against simple comparisons.

```
scores of several models ─► 1 blend ─► 2 expected returns ─► 4 optimiser ─► weights ─► backtest
past returns / FactorVAE ─────────────► 3 risk model ──────────┘
```

## 1 · Blend (`signals.py`): one ranking from several models

* Each model's scores are converted to **ranks** each day, then to a z-score
  (uniform ranks mapped through the normal quantile). Ranks make models with very
  different score scales comparable and ignore outliers.
* Optional **confidence**: with MC dropout (`training.mc_dropout_samples > 0`) each score
  has a standard deviation; scores the model is unsure about are shrunk by
  $1 / \big(1 + (u / \operatorname{sd}_t(s))^2\big)$, with $u$ the MC-dropout spread.
* The z-scores are averaged across models; optional exponential smoothing over days
  (`smoothing_halflife`) reduces trading.

### Choosing the blend automatically (`selection.py`)

Tick *Choose the blend automatically* (or `--auto-select`): the models you list become the
pool, and the blend is picked on the **validation** period only:

1. **Skill filter**: keep a model if its next-day rank IC is positive with a t-statistic of
   at least `min_t` (default 2: unlikely to be luck), and its IC summed over the holding
   period is still positive (the signal does not reverse before the next rebalance).
2. **Forward selection**: start with the best model, then add the model that raises the
   blend's IC most, as long as it raises it by at least 2%. A model that repeats what is
   already in the blend, or adds noise, stays out.

The Results tab shows each model's numbers and the reason it was kept or left out. Since
the test period is never looked at, the backtest stays an honest check of the choice.
On the Trade Advisor page, the *✨ Choose automatically* button does the same.

### Weighing the models by skill (`blend_weights: ic`)

Instead of an equal average, the models can be weighted by how well they ranked stocks on
the **validation** period, the way Grinold & Kahn combine signals to maximise the blend's IC:

$$w \propto C^{-1}\,\text{IC},\qquad C = \tfrac12 I + \tfrac12\,\bar\rho,$$

with IC each model's average next-day rank IC and $\bar\rho$ the average daily correlation
between the models' scores. Two models that say the same thing share their weight instead
of counting twice; shrinking $C$ halfway to the identity keeps one validation year from
producing extreme weights. Models without skill (IC ≤ 0, or a signal that reverses over the
holding period) get 0, negative weights are set to 0, and without any skill the weights stay
equal. The same weights are used for the validation IC behind the expected returns, the
test period and the live forecast. On the example experiment (lightgbm, gru,
cross_attention, reversal) the test-period rank IC of the blend rose from 0.057 (equal) to
0.086 (cross_attention 77%, lightgbm 12%, reversal 8%, gru 3%).

Auto-selection (which models) and skill weights (how much each) can be combined.

## 2 · Expected returns: Grinold's rule

$$
\mu_i = IC_h \cdot \sigma_i \cdot z_i, \qquad IC_h = \max\Big(0, \sum_{k=0}^{h-1} IC(k)\Big)
$$

Grinold & Kahn's "alpha = IC × volatility × score": a signal with a rank IC of 0.03 earns
on average 0.03 standard deviations per unit of score. $IC_h$ is the blend's rank IC summed over
the holding period of $h$ days, measured on the **validation** period; if it is $\le 0$, expected
returns are zero and the optimiser builds the minimum-risk portfolio. $\sigma_i$ is the 60-day
realised volatility or a distribution model's forecast (e.g. `garch`). Details in
[Scores, ranks and blends](scores.md) and [How the portfolio is optimised](optimisation.md).

## 3 · Risk model (`risk.py`)

The optimiser needs the covariance between all pairs of stocks. With 1000 stocks that is
500 000 numbers, far too many to estimate from a few hundred days. A **factor model**
needs far fewer:

$$
\Sigma = B B^\top + \operatorname{diag}(d)
$$

with $B \in \mathbb R^{N \times K}$ the exposures of the stocks to $K$ factors and $d$ their specific variances:
$NK + N$ numbers instead of $N(N+1)/2$.

* `pca` (default): the `n_factors` main components of the last `risk_window` days of
  returns (shrinks noise like Ledoit & Wolf, 2004, but scales to many stocks).
* `factorvae`: the factor exposures and stock-specific risk predicted by the FactorVAE
  model for each day.

## 4 · Decision (`advisor.py`, cvxpy): the same as the Trade Advisor page

The backtest **replays the Trade Advisor's own decision** on every rebalance day of the test
period, in money. There is one engine; the Trade Advisor runs it once on the newest day,
the Strategy Backtest runs it on every rebalance day of the past.

On each rebalance day *d*:

1. Take the candidates (the top `candidates` stocks by blended score) plus what you hold.
2. Expected returns over the holding period (`rebalance_every` days) from the score and
   the measured IC decay; risk from PCA factors (deterministic) or from simulated outcomes
   of the distribution models (probabilistic).
3. Solve, starting from the current holdings:

   $$
   \max_{w}\; (\mu - r_{\text{cash}})^\top w - c\,\lVert w - w_{\text{now}}\rVert_1
   \quad \text{s.t.} \quad
   \begin{cases}
   \sqrt{w^\top \Sigma w} \le \texttt{max\_volatility} & \text{deterministic}\\
   \operatorname{CVaR}_{5\%}(w) \le \texttt{max\_cvar} & \text{probabilistic}\\
   0 \le w_i \le \texttt{max\_weight}, \;\; \textstyle\sum_i w_i \le 1 & \text{always (rest is cash)}
   \end{cases}
   $$

4. **Fixed fees**: trades whose expected gain is smaller than the fee (or than `min_trade`)
   are dropped and the problem is solved again, so small adjustments are not made.
5. Round to **whole shares**, pay the fees from cash, hold until the next rebalance day.
   Prices drift in between.

Long-only, because that is what you can buy with a budget. How well the models *rank*
stocks (long-short) is on the Results page.

**How often?** `rebalance_every` (default 21 ≈ monthly; 5 weekly, 1 daily). The decision
is only made on those days. The models predict one day ahead and their skill fades over a
month, which the expected returns take into account (the IC over the holding period,
measured on the validation period). On `probabilistic.yaml`, last year, 10,000 budget,
€1 fee: daily 10,000 → 10,624 (costs 365), monthly 10,000 → 9,374 (costs 178).
The CVaR limit is for the whole holding period, so raise it for longer periods
(roughly $\times\sqrt{\text{days}}$: 4% weekly ≈ 8% monthly).

## Backtest (`backtest.py`)

* Starts with `budget` in cash; trades at the close of rebalance days.
* Costs: `cost_bps` of every traded amount **plus** `fee_per_trade` per order.
* **Interest on cash** (`cash_interest`): `none`, `fixed` (`cash_rate` per year) or `ecb`: the
  ECB deposit facility rate of each day, never below 0, as Trade Republic pays it (accrued
  daily, paid monthly). The table of ECB rates is in `portfolio/rates.py`; add new decisions
  there. The optimiser also knows the rate: a stock is only bought if it is expected to beat cash.
* **Broker preset** Trade Republic: €1 per order (their external settlement cost), 10 bps for
  the trading venue's spread (they charge no commission, but buy and sell prices differ), ECB
  rate on cash. Note that the backtest is in the stocks' currency (dollars); Trade Republic
  trades US stocks in euros, so your real result also includes the EUR/USD rate.
* **Each model alone** (`each_model`, on by default in the dashboard): the same backtest is
  repeated for every model on its own, so you can see what each adds to the blend. Each one is
  saved like the blend (value, costs, positions, cash, predicted risk, holdings). On the
  Results tab, the **Show** toggles switch the blend, each model alone, the simple comparisons
  and the benchmarks on and off in every table and chart. A blend of any subset can be started
  from the New backtest tab (*Blend a different set of models*).
* **Where things happen**: backtests run in the background. Their progress bars, logs and a
  Stop button are on the **New backtest** tab (for every backtest of the experiment that is
  still running); the **Results** tab lists only finished backtests.
* Compared with `top` (equal-weighted top 10% of the blend) and `equal_weight` (all stocks),
  rebalanced on the same days with the same costs, and with the benchmarks you choose.
* Reported: annual return before and after costs, volatility, Sharpe, maximum drawdown,
  trades and cost per year, positions, cash share, start and end value, and **predicted vs
  realised volatility** (a check on the risk model).

Outputs: `runs/<experiment>/portfolios/<name>/` with `config.json`, `daily.parquet`,
`weights.parquet` (shares and weights per rebalance) and `summary.json`.

## Benchmarks: S&P 500, world ETFs

Add index funds on the Data page → *Benchmarks* (from the Stooq zip, Yahoo or a CSV), then
choose them on the Portfolio page. `last_days` (e.g. 252 = the last year) restricts the
backtest to the end of the period. Each benchmark is bought and held (no costs), using the
same timing as the portfolio: the return on day *d* is from the close of *d* to the next close.

| Measure | Meaning |
|---|---|
| excess return | portfolio − benchmark, per year |
| beta | how much the portfolio moves when the benchmark moves 1% |
| alpha | return per year not explained by $\beta \times$ benchmark |
| tracking error | volatility of the difference |
| information ratio | excess return / tracking error (≈ the Sharpe ratio of beating the index) |
| up / down capture | share of the benchmark's up (down) days' return the portfolio got |

Things to keep in mind:

* **Like for like.** The portfolio is long-only, like an index fund, so the comparison is fair.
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
    --models lightgbm gru cross_attention --benchmarks SPY --last-days 252 \
    --rebalance-every 21 --budget 10000 --fee-per-trade 1 --method probabilistic --vol-model garch
python -m stockml.portfolio --help        # every setting
```

## Tuning without fooling yourself

Choose settings on `--split valid`, then run `test` **once**. Each extra test run spends
some of the test period's credibility (see Evaluation → protocol).

### Did the predictions come true? (calibration)

At every decision the backtest also asks the Trade Advisor's outlook what it expects until
the next decision: the chance of a profit and the range of outcomes, simulated with the
advice's own risk model, costs included. When that period is over it notes what happened
(`calibration.parquet`, one row per decision and portfolio). The Results tab shows:

* **Predicted chance of profit vs profitable periods**, overall and in equal-count groups
  (the reliability chart): honest forecasts lie on the diagonal.
* **Inside the 5-95% range** (should be ~90%) and **worse than the 5% worst case** (should be
  ~5%). Too many outcomes below the worst case means the tails are too thin; the page warns
  when it is more than 10%.
* **Where the outcome fell in the forecast** (PIT, the percentile of the outcome among the
  simulated ones): flat when centre and spread are right; U-shaped when the spread is too
  narrow; tilted when the expected return is biased.
* **Brier skill** $1 - \overline{(p-y)^2}/\overline{(\bar y - y)^2}$: above 0 when the chances tell
  better periods from worse ones than always quoting the overall share $\bar y$.

This checks the numbers the Trade Advisor's outlook shows you. Deterministic advice uses
normal shocks and usually understates the worst cases; the probabilistic method with a
distribution model (GARCH) is the fix to try.

### Deflated Sharpe ratio: counting the tries

Try enough portfolios and one will look good by luck. Every finished backtest writes its
portfolios (the blend, each model alone, top, equal weight) to `portfolios/_trials.jsonl`;
the same settings run again are not a new trial, and deleting a backtest does not remove
its trials. The Results table then shows two chances (Bailey & López de Prado, 2014):

* **Chance of real skill**, the probabilistic Sharpe ratio: the probability that the true
  Sharpe ratio is above 0, given the measured one $\widehat{SR}$ (per day), the number of
  days $T$, the skewness $\gamma_3$ and kurtosis $\gamma_4$ of the daily returns:

  $$\text{PSR}(SR^*) = \Phi\!\left(\frac{(\widehat{SR}-SR^*)\sqrt{T-1}}
  {\sqrt{1-\gamma_3\widehat{SR}+\tfrac{\gamma_4-1}{4}\widehat{SR}^2}}\right),\quad SR^*=0.$$

* **… after all trials**, the deflated Sharpe ratio: the same, against the best Sharpe you
  would expect from $N$ tries with no skill at all,

  $$SR^* = \sqrt{V}\left((1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac1N\right)
  + \gamma\,\Phi^{-1}\!\left(1-\tfrac1{Ne}\right)\right),$$

  with $V$ the variance of the Sharpe ratios of the trials over the same days (with fewer
  than 5 such trials: $1/T$, the variance of a measured Sharpe ratio without skill) and
  $\gamma\approx0.5772$. Above 95% is hard to explain by luck.

The Results page (models) applies the same idea to choosing a model: with $N$ models the best
rank-IC t-statistic expected by luck alone is $SR^*$ with $V = 1$ (about 1.5 for 9 models,
2.2 for 50).

## Paper trading: the honest test

A backtest, however careful, was run on data you had already seen. Paper trading follows the
Trade Advisor's advice with pretend money **from the day you start**, so every decision is made
on a forecast for days nobody had seen yet.

* Start one from the Trade Advisor (*Start paper trading*, after *Optimise*); it keeps the
  settings used (models, blend weights, method, costs, currency, holding period).
* Each update marks the holdings to market at the newest close (cash earns the daily
  risk-free rate) and, once `horizon_days` trading days have passed since the last decision,
  asks the advisor again with the current value as the budget and trades to the new targets
  with the same costs and whole shares as the Trade Advisor.
* Every decision stores the predicted chance of profit and the 5/50/95% outlook; when the
  next decision comes, the realised return is filled in. After a few periods the
  **Paper Trading** page compares predictions with what happened, like the backtest's
  calibration section.
* With *follow newest*, a decision uses the newest retrain of the same config on the same
  data, so retraining every night keeps the forecasts current.
* Files: `data/paper/<name>/` holds `settings.json`, `state.json`, `ledger.jsonl` (trades)
  and `decisions.jsonl`.

### Running it every day

`python -m stockml.daily --paper NAME [--update] [--retrain] [--force]` downloads new prices
(Yahoo datasets), retrains into a new timestamped experiment, and steps the portfolio.
Schedule it after the US close, e.g. with cron on weekdays at 23:30:

```bash
30 23 * * 1-5  cd /path/to/deeptrader && python -m stockml.daily --paper my_book --update --retrain >> data/paper/daily.log 2>&1
```

On Windows use the Task Scheduler with the same command. The computer has to be on at that
time; a missed day is simply caught up on the next run (marking uses every new day in the data).

## References

* Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management* 40(5).

* Grinold, R., Kahn, R. (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill.
* Ledoit, O., Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *J. Portfolio Management* 30.
* Boyd, S. et al. (2017). Multi-period trading via convex optimization. *Foundations and Trends in Optimization* 3.
* Diamond, S., Boyd, S. (2016). CVXPY: a Python-embedded modeling language for convex optimization. *JMLR* 17.
* DeMiguel, V., Garlappi, L., Uppal, R. (2009). Optimal versus naive diversification: how inefficient
  is the 1/N portfolio strategy? *Rev. Financial Studies* 22.
