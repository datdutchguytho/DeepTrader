# How the portfolio is optimised

This document explains, step by step, how the **Trade Advisor** (page 7) turns model scores into
a portfolio, and how the **Strategy Backtest** (page 6) replays that decision over a past period.
Everything here matches the code in `src/stockml/portfolio/` (`advisor.py`, `risk.py`,
`selection.py`, `backtest.py`, `rates.py`). The second half discusses other ways to build the
portfolio, and which are worth trying.

> A research tool, not investment advice.

---

## Part 1 · What happens today

### 0. When decisions are made

A decision is made only on a **rebalance day**: every `rebalance_every` trading days (default 21,
about monthly) in the backtest, or the day you choose on the Trade Advisor page. Orders are
filled at that day's **close**. Between rebalance days nothing is traded: positions move with
prices, and cash earns interest.

The **holding period** `h` is the time until the next decision (`h = rebalance_every` in the
backtest, "Holding period" on the Trade Advisor page). Every expected return and every risk number
below is measured over `h` days.

### 1. Which models: the blend

Each model gives each stock a score every day. Scores from different models aren't on the same
scale, so for each model and each day:

```
z_model(stock) = (rank of the stock's score − average rank) / standard deviation of ranks
```

The **blend** is the average of these z-scores over the chosen models, ranked and standardised
once more. That gives a number between about −1.7 (worst stock) and +1.7 (best stock) with
mean 0 and standard deviation 1. With *MC-dropout confidence* on, z-scores that a model is unsure
about are shrunk first.

**Automatic selection** (`auto_select`, ✨ button), using only the **validation** period:

1. A model is kept if its next-day rank IC is positive, its t-statistic is at least `min_t` (2), and
   its IC summed over the holding period is still positive (the signal doesn't reverse).
2. Starting with the best model, the model that raises the blend's IC most is added, as long as it
   raises it by at least 2%.

### 2. The shortlist

The `candidates` stocks (default 200) with the highest blend score, plus every stock you already
hold. Other stocks can't be bought that day. Stocks without a price that day are skipped.

### 3. Expected return of each stock

**Deterministic and probabilistic (default):** Grinold's rule, over the holding period:

```
μ_i = IC_h × σ_i × z_i
```

* `z_i`: the blend score (−1.7 … +1.7).
* `σ_i`: the stock's daily volatility. Deterministic: the standard deviation of its last 60 daily
  returns. Probabilistic: the volatility predicted by the chosen distribution model (e.g. GARCH).
* `IC_h`: the **IC summed over the holding period**, measured on the validation period:

  ```
  IC_h = Σ_{k=0}^{h−1} IC(k),   IC(k) = mean over days of rankcorr(score today, return k+1 days later)
  ```

  A one-day signal fades, so the sum grows much more slowly than `h × IC(0)`. Only returns known
  by the end of validation are used. A lag measured on fewer than 60 days counts as 0. If the
  sum is ≤ 0 it is set to 0: then all expected returns are 0, and the portfolio only minimises
  risk (and stays in cash when cash pays interest).

**Probabilistic with "Expected returns from" a model** (gru_t, factorvae, chronos): `μ_i` = that
model's predicted mean × the signal's persistence (`Σ IC(k) / IC(0)` for that model).

What `μ` means: the return **relative to the average stock**. The ranking says which stocks do
better than others, not whether the market goes up. See *Strategy A* below.

Example: `IC_h = 0.21`, `σ = 2%` a day, `z = 1.7` → `μ = 0.21 × 0.02 × 1.7 ≈ 0.73%` over the month.

### 4. Risk

**Deterministic: a factor model** (`risk.py`, `pca_risk`). From the last 250 days of returns of
the shortlisted stocks:

```
return_i = Σ_f B_if × factor_f + e_i
Var(portfolio) = ‖Bᵀ w‖² + Σ_i d_i w_i²
```

* `B`: the 10 strongest principal components of the correlation matrix, scaled by each stock's
  volatility `σ_i`. They capture what stocks share: the market, sectors, styles.
* `d_i`: each stock's own risk, at least 5% of its variance.
* With `risk_model = factorvae`, `B` and `d` are FactorVAE's forecasts for that day instead.

**Probabilistic: simulated outcomes** (`simulate`). `scenarios` outcomes (2000 on the Trade
Advisor, 1000 in the backtest), each simulated **day by day over the holding period**:

```
day return = B × (factor shocks × stress) + √d × stock shock
```

* Stock shocks are Student-t with each stock's tail parameter from the distribution model
  (normal when it has none), scaled to the right variance.
* `stress` is a random factor shared by all stocks on that day: √((ν−2)/χ²_ν), with ν the median
  tail parameter. Crashes therefore hit many stocks on the same day, which fat tails per stock
  alone would miss.
* The `h` days are added up, plus `μ`.

### 5. The optimisation problem

The variables are the weights `w_i` (share of all your money in stock `i`). `w₀` are the current
weights, `c` the proportional cost (`cost_bps / 10 000`), and `r_cash` the interest on cash over
the holding period (`cash_rate × h / 252`).

```
maximise     Σ_i (μ_i − r_cash) w_i  −  c Σ_i |w_i − w₀_i|  −  0.001 × risk(w)

subject to   0 ≤ w_i ≤ max_weight            (a position already larger may be kept or reduced)
             Σ_i w_i ≤ invested              (= invested exactly if cash is not allowed)
             risk(w) ≤ limit
             w_i = w₀_i for "frozen" stocks  (see step 6)
```

* **Deterministic:** `risk(w)` is the daily volatility `√Var(portfolio)`, and the limit is
  `max_volatility / √252` (20% a year by default).
* **Probabilistic:** `risk(w)` is the **CVaR 5%**, the average loss in the worst 5% of the
  simulated outcomes over the holding period, written as a linear program (Rockafellar–Uryasev):
  `CVaR = ζ + Σ_s max(loss_s − ζ, 0) / (0.05 × S)`. The limit is `max_cvar` (5% by default). It
  holds for the whole holding period, so it should grow with it: about 4% for weekly is
  comparable to 8% for monthly.
* `invested = max(1 − 2c − fee × min(#stocks, 50) / money, 0.5)`, which leaves room for the costs.
* The `0.001 × risk` term only breaks ties: among portfolios with the same return, take the
  safer one.
* Everything is multiplied by 100 (percent) so the numbers suit the solver. It is solved by
  cvxpy with CLARABEL, falling back to ECOS and SCS.

**What the solution looks like.** The objective is *linear* in `w`, so the solver fills the best
stock to `max_weight`, then the next, and so on, until the money or the risk limit runs out. The
risk limit is what spreads money over more stocks: it prefers stocks that move differently from
the ones already held. With a 10% maximum and a risk limit that isn't reached, you get **about
10 stocks at 10% each**. Proportional costs make it keep a position unless the move clearly pays.

### 6. Fixed fees

A fee per order (€1 at Trade Republic) can't go into this kind of problem directly. Instead, up
to 5 rounds:

1. Solve.
2. For every trade: expected gain = `((μ_i − r_cash) × Δw_i − c × |Δw_i|) × money`. If it is below the
   fee, or the amount is below `min_trade`, cancel that trade (freeze the stock at its current weight).
3. Solve again without those trades.

If the frozen positions alone already break the risk limit, the limit is dropped and risk is
penalised instead (rather than failing).

### 7. Whole shares and cash

Target shares = `floor(w_i × money / price_i)`. Stocks the optimiser left unchanged keep exactly
their current shares. If rounding plus fees leave negative cash, the largest purchases are cut by
one share at a time until it fits. Whatever is left is cash.

### 8. Trade Advisor only: switch or not?

With current holdings, the Trade Advisor compares:

| Choice | What |
|---|---|
| do nothing | keep everything |
| keep holdings, invest new cash | current positions frozen, only the budget is invested |
| rebalance (cost-aware) | steps 5–7 |
| full switch to ideal | the best portfolio ignoring costs and the 10%-keep rule |

Each is evaluated on the simulated outcomes (also in deterministic mode, then with normal shocks):
expected profit after costs and interest, volatility, VaR and CVaR, and the chance of beating the
baseline. It recommends switching if the expected gain over "keep holdings, invest new cash"
(or "do nothing" without a budget) is positive **and** switching comes out ahead in more than
half of the outcomes.

### 9. Strategy Backtest: the same decision every rebalance day

Start with `budget` in cash. On each rebalance day the backtest builds the same shortlist,
expected returns, risk and problem from what it holds that day, takes **the cost-aware
rebalance** (steps 2–7), trades at the close, and pays the costs from cash. Cash earns
`cash_interest` (none, fixed, or the ECB deposit rate of each day, floored at 0), accrued daily
and paid monthly.

One difference from step 8: the backtest always takes the cost-aware rebalance. It doesn't
apply the "ahead in more than half of the outcomes" rule. The cost-aware rebalance already only
trades when the expected gain beats the costs, so the two rarely differ.

Comparisons, on the same days with the same costs: `top` (equal weights in the top 10% of the
blend), `equal_weight` (all stocks), each model alone (optional), and benchmarks (SPY, URTH, …,
bought and held).

### 10. Settings and defaults

| Setting | Default | Effect |
|---|---|---|
| `rebalance_every` / holding period | 21 days (Advisor: 5) | How often to decide; how far ahead `μ` and risk look |
| `candidates` | 200 | Size of the shortlist |
| `max_weight` | 10% | Most money in one stock: mainly sets the number of positions |
| `max_volatility` | 20% a year | Deterministic risk limit |
| `max_cvar` | 5% per holding period | Probabilistic risk limit |
| `cost_bps` | 10 | Spread + commission, % of the traded amount |
| `fee_per_trade` | €1 (backtest) | Per order; cancels small trades |
| `min_trade` | 0 | Skip trades below this amount |
| `allow_cash` | on | Otherwise all money must be invested |
| `cash_interest`, `cash_rate` | none / ECB with the Trade Republic preset | Cash return; stocks must beat it |
| `whole_shares` | on | Round down to whole shares |
| `risk_model` | pca | Or FactorVAE's factors |
| `vol_model`, `mean_model` | – | Probabilistic: where volatility/tails and means come from |

### 11. Known weaknesses of the current method

1. **No market return.** `μ` is relative to the average stock, so the optimiser treats the
   market as earning 0%. Compared with cash it under-invests, and badly so for long holding periods.
2. **Corner solutions.** The linear objective gives ~10 stocks at the maximum weight. Results
   depend a lot on `max_weight`, and errors in `μ` aren't diversified away.
3. **`μ` is taken at face value.** A score of 1.7 is treated as a sure 0.73%, though the IC
   behind it is small and uncertain.
4. **One-shot decisions.** Each rebalance plans only until the next one, and all trading
   happens on one day, so results depend on the luck of that date.
5. **Fixed fees by heuristic.** The pruning in step 6 is good but not exactly optimal.

---

## Part 2 · Other ways to optimise

Ordered roughly by how much they are likely to help, and how easy they are to add here.

### A. Add the market return (equity premium)

**Idea.** Expected return = market + stock-specific part:
`μ_i = β_i × E[market over h] + IC_h × σ_i × z_i`, with `E[market]` a setting (e.g. 5–7% a year
above cash, from long-run history, or 0 to keep today's behaviour). `β_i` comes from the risk
model (its exposure to the first factor).

**Why.** Fixes weakness 1. Stocks then beat cash on average, as they have historically, and the
ranking decides *which* stocks rather than *whether* to invest.

**Cost.** One setting and one line in `Context.market`. The risk limit then decides how much is
invested.

### B. Core-satellite: an index fund plus tilts

**Idea.** Hold SPY (or a world ETF) as the core and let the model tilt away from it: add SPY as an
asset, and replace the volatility limit by a **tracking-error** limit against SPY (e.g. 3–5% a
year):

```
maximise  α'(w − w_SPY) − costs   s.t.  TE(w − w_SPY) ≤ limit
```

**Why.** What you really want to know is whether you beat the index. With a weak signal, most
of the money belongs in the index (one €1 trade), and only the confident part goes to individual
stocks. Fewer trades, much less risk of lagging the market badly.

**Cost.** Needs the benchmark's prices as a tradable asset, and its exposures in the risk model
(regress SPY on the factors). Medium effort, probably the most useful for a real account.

### C. Mean-variance with risk aversion (instead of only a cap)

**Idea.** `maximise μ'w − (λ/2) w'Σw − costs`, the classic Markowitz form, with risk aversion `λ`
(and optionally still a cap).

**Why.** The quadratic penalty gives **smooth, diversified** weights: each stock gets weight in
proportion to its expected return per unit of risk, instead of a corner at `max_weight`. Fixes
weakness 2.

**Cost.** Small change in `optimise`; λ has to be chosen (e.g. so that average volatility ≈ the
current cap). The repository had this before; it can come back as an option.

### D. Shrink expected returns (Bayesian / Black-Litterman / robust)

**Idea.** Don't trust `μ` fully:

* **Shrinkage:** multiply `μ` by a factor < 1 that reflects how uncertain the validation IC is
  (e.g. IC / (IC + its standard error²/…)), or shrink each stock towards the average.
* **Black-Litterman:** start from the market portfolio's implied returns and blend in the model's
  "views" with a confidence that depends on the IC.
* **Robust optimisation:** maximise the *worst case* of `μ'w` over an uncertainty set around `μ`.
  With an ellipsoid this becomes `μ'w − κ‖Ω^{1/2} w‖`: a penalty on bets the model is unsure of.

**Why.** Fixes weakness 3. It reduces turnover and the "10 stocks at 10%" concentration, which
are where estimation error hurts most.

**Cost.** Shrinkage is trivial. Black-Litterman needs market-cap weights (not in the Stooq data).
Robust is one extra term in the objective.

### E. Simple, robust rules (no optimiser)

* **Top-k equal weight:** buy the best `k` stocks equally (the `top` comparison does this with
  `k` = 10%).
* **Top-k inverse volatility / risk parity:** weight ∝ 1/σ_i, so each position adds similar risk.
* **Rank-weighted:** weight ∝ max(z_i, 0).
* **Hierarchical risk parity** (López de Prado, 2016): cluster stocks by correlation, split the
  money between clusters, then within them. Diversified, needs no `μ` and no matrix inversion.

**Why.** With a weak signal, simple rules often beat optimisers out of sample (DeMiguel et al.,
2009: "1/N"). They are good **baselines**: an optimiser that can't beat them isn't worth its
complexity.

**Cost.** Easy to add as extra comparisons in the backtest.

### F. Trade less, and smarter

* **No-trade bands:** don't touch a position unless its weight is more than ±x% away from the
  target. Fewer €1 fees for small adjustments.
* **Partial trading towards the aim** (Gârleanu & Pedersen, 2013): with a fading signal and
  costs, the best move is only part of the way towards the ideal portfolio each time. The share
  depends on how fast the signal fades and how high costs are.
* **Fixed fees exactly:** a mixed-integer program (a yes/no variable per trade, fee × number of
  trades in the objective). Exact, but needs a MIP solver (e.g. HiGHS via cvxpy) and is slower.
* **Cardinality limit:** at most N positions, for a small account where €1 fees per stock matter.

**Why.** Costs are a big part of the result (≈ 1.5–2% a year in the monthly backtests).

### G. Spread the timing: staggered tranches

**Idea.** Split the money into, say, 4 parts. Each part rebalances monthly, but a week apart
from the others.

**Why.** Fixes weakness 4. With monthly rebalancing, results depend heavily on the day of the
month the decision lands on ("timing luck"). Tranches average this out, and use the fresh
signal more often without daily costs. Each tranche pays fees though, so it fits larger accounts.

**Cost.** Easy in the backtest (run 4 offsets, combine).

### H. Control the risk level over time

* **Volatility targeting:** scale the invested share so that predicted volatility stays at a
  target (more cash when markets are wild). Historically improves Sharpe ratios for stock
  portfolios (Moreira & Muir, 2017).
* **Drawdown control:** reduce exposure after losses beyond a threshold.
* **Kelly / growth-optimal sizing:** maximise expected log-growth. That is mean-variance with
  `λ = 1`. Practitioners use a *fraction* (½ Kelly) because `μ` is uncertain.

### I. Better use of the models

* **IC-weighted blend:** weight each model by its validation IC (or IC / std) instead of equally.
* **Stacking:** a small model (e.g. ridge regression) learns on validation how to combine the
  models' scores.
* **Regime-dependent blends:** different weights when volatility is high or low.

Careful: each of these fits more on the same validation year, so the overfitting risk grows.

---

## Part 3 · What I would try first

1. **A + C:** add the market return and a risk-aversion option. Small changes that fix the two
   biggest weaknesses (under-investing, and concentration).
2. **E** as extra comparisons: inverse-volatility top-k and HRP. Cheap, and they show whether the
   optimiser earns its keep.
3. **B** (core-satellite with SPY): the most realistic setup for a personal account with a weak
   signal.
4. **F** (no-trade bands, partial trading) and **G** (tranches) once costs and timing luck are
   the main problems.

**Testing them fairly.** Choose every setting on the **validation** period, then run the test
period **once**. Compare against SPY, equal weight and the simple rules, after all costs. Treat
a one-year difference of a few percent as luck unless it repeats: with ~15% volatility, the
standard error of a one-year return difference is about the tracking error. Each extra variant
you try on test makes the best result look better than it is (Bailey & López de Prado, 2014:
the *deflated* Sharpe ratio).

---

## References

* Grinold, R. & Kahn, R. (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill.
* Markowitz, H. (1952). Portfolio Selection. *Journal of Finance* 7(1).
* Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk* 2(3).
* Black, F. & Litterman, R. (1992). Global portfolio optimization. *Financial Analysts Journal* 48(5).
* DeMiguel, V., Garlappi, L. & Uppal, R. (2009). Optimal versus naive diversification. *Review of Financial Studies* 22(5).
* Gârleanu, N. & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance* 68(6).
* López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of Portfolio Management* 42(4).
* Moreira, A. & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance* 72(4).
* Bailey, D. & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management* 40(5).
