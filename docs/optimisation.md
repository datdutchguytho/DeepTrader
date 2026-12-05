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

The **holding period** $h$ is the time until the next decision ($h$ = `rebalance_every` in the
backtest, "Holding period" on the Trade Advisor page). Every expected return and every risk number
below is measured over $h$ days.

### 1. Which models: the blend

Each model gives each stock a score every day. Scores from different models aren't on the same
scale, so for each model and each day:

$$
z_{m,i} = \frac{\operatorname{rank}_i(\text{score}_m) - \overline{\operatorname{rank}}}{\operatorname{sd}(\operatorname{rank})}
$$

The **blend** is the average of these z-scores over the chosen models $M$, ranked and standardised
once more:

$$
z_i = \operatorname{rankz}\Big(\frac{1}{|M|}\sum_{m \in M} z_{m,i}\Big)
$$

That gives a number between about −1.7 (worst stock) and +1.7 (best stock) with
mean 0 and standard deviation 1. With *MC-dropout confidence* on, z-scores that a model is unsure
about are shrunk first.

**Automatic selection** (`auto_select`, ✨ button), using only the **validation** period:

1. A model is kept if its next-day rank IC is positive, its t-statistic $t = \overline{IC}\,/\,(s_{IC}/\sqrt{T})$ is at least `min_t` (2), and
   its IC summed over the holding period is still positive (the signal doesn't reverse).
2. Starting with the best model, the model that raises the blend's IC most is added, as long as it
   raises it by at least 2%.

### 2. The shortlist

The `candidates` stocks (default 200) with the highest blend score, plus every stock you already
hold. Other stocks can't be bought that day. Stocks without a price that day are skipped.

### 3. Expected return of each stock

**Deterministic and probabilistic (default):** Grinold's rule, over the holding period:

$$
\mu_i = IC_h \cdot \sigma_i \cdot z_i
$$

* $z_i$: the blend score ($-1.7 \ldots +1.7$).
* $\sigma_i$: the stock's daily volatility. Deterministic: the standard deviation of its last 60 daily
  returns. Probabilistic: the volatility predicted by the chosen distribution model (e.g. GARCH).
* $IC_h$: the **IC summed over the holding period**, measured on the validation period:

  $$
  IC_h = \sum_{k=0}^{h-1} IC(k), \qquad
  IC(k) = \frac{1}{T}\sum_{t} \rho_S\big(z_{t},\, r_{t+k+1}\big)
  $$

  with $\rho_S$ the rank correlation across stocks and $r_{t+k+1}$ the returns $k+1$ days later.
  A one-day signal fades, so the sum grows much more slowly than $h \cdot IC(0)$. Only returns known
  by the end of validation are used. A lag measured on fewer than 60 days counts as 0. If the
  sum is $\le 0$ it is set to 0: then all expected returns are 0, and the portfolio only minimises
  risk (and stays in cash when cash pays interest).

**Probabilistic with "Expected returns from" a model** (gru_t, factorvae, chronos): $\mu_i$ = that
model's predicted mean $\hat m_i$ times the signal's persistence:
$\mu_i = \hat m_i \cdot \sum_k IC(k) \,/\, IC(0)$ (for that model).

What $\mu$ means: the return **relative to the average stock**. The ranking says which stocks do
better than others, not whether the market goes up. See *Strategy A* below.

Example: $IC_h = 0.21$, $\sigma = 2\%$ a day, $z = 1.7$ gives $\mu = 0.21 \times 0.02 \times 1.7 \approx 0.73\%$ over the month.

**Expected growth of stocks (`equity_premium`, v0.6.1).** Without it, $\mu$ is the return *relative
to the average stock*: the average stock is expected to earn 0, while cash earns interest. A stock
is then only bought when its edge beats the interest rate, so with a weak blend, or one without
validation skill ($IC_h = 0$), the optimiser keeps the money in cash and misses the market's
own return. The setting adds a return every stock earns:

$$
\mu_i = g \cdot h + IC_h\, \sigma_i\, z_i, \qquad
g = \begin{cases}
(\text{cash rate} + \text{premium\_rate}) / 252 & \text{fixed} \\
\text{average daily return of an equal-weight portfolio of the stocks, up to the decision} & \text{history} \\
0 & \text{none}
\end{cases}
$$

The premium above cash has averaged about 3–6% a year over a century (Dimson, Marsh & Staunton);
5% is the default. *History* is too high for a dataset of today's large companies (the ones that
failed are missing). The dashboard defaults to *fixed*; configs and the command line default to
*none* (the old behaviour). In the outlook the growth continues after the holding period, while
the models' edge is used up.

**Most in cash (`max_cash`).** The share of the money that may stay in cash; $0.05$ = always at
least 95% invested. If that breaks the risk limit, the limit is dropped and the least risky
portfolio that is invested enough is chosen.

### 4. Risk

**Deterministic: a factor model** (`risk.py`, `pca_risk`). From the last 250 days of returns of
the shortlisted stocks:

$$
r_i = \sum_{f=1}^{10} B_{if}\, F_f + e_i, \qquad
\operatorname{Var}(w^\top r) = \big\lVert B^\top w \big\rVert_2^2 + \sum_i d_i\, w_i^2
$$

* $B$: the 10 strongest principal components of the correlation matrix, scaled by each stock's
  volatility $\sigma_i$. They capture what stocks share: the market, sectors, styles.
* $d_i$: each stock's own risk, at least 5% of its variance: $d_i \ge 0.05\,\sigma_i^2$.
* With `risk_model = factorvae`, $B$ and $d$ are FactorVAE's forecasts for that day instead.

**Probabilistic: simulated outcomes** (`simulate`). `scenarios` outcomes (2000 on the Trade
Advisor, 1000 in the backtest), each simulated **day by day over the holding period**:

$$
r^{(s)}_{i} = \mu_i + \sum_{\tau=1}^{h} \Big( \sum_f B_{if}\, \varepsilon^{(s)}_{f\tau}\, \lambda^{(s)}_\tau + \sqrt{d_i}\; \eta^{(s)}_{i\tau} \Big),
\qquad \varepsilon \sim \mathcal N(0,1),\quad
\lambda_\tau = \sqrt{\frac{\nu-2}{\chi^2_\nu}}
$$

* $\eta_{i\tau}$, the stock shocks, are Student-t with each stock's tail parameter $\nu_i$ from the
  distribution model (normal when it has none), scaled to variance 1:
  $\eta = t_{\nu_i}\sqrt{(\nu_i-2)/\nu_i}$.
* $\lambda_\tau$ is a random "stress" level shared by all stocks on day $\tau$, with $\nu$ the median
  tail parameter. Crashes therefore hit many stocks on the same day, which fat tails per stock
  alone would miss.
* The $h$ days are added up, plus $\mu$.

### 5. The optimisation problem

The variables are the weights $w_i$ (share of all your money in stock $i$). $w^0$ are the current
weights, $c$ the proportional cost (`cost_bps` / 10 000), and $r_c$ the interest on cash over
the holding period ($r_c = \text{cash\_rate} \cdot h / 252$).

$$
\begin{aligned}
\max_{w}\quad & \sum_i (\mu_i - r_c)\, w_i \;-\; c \sum_i \lvert w_i - w^0_i \rvert \;-\; 0.001\, \mathcal R(w) \\
\text{s.t.}\quad & 0 \le w_i \le \max\!\big(w_{\max},\, w^0_i\big) && \text{(a larger position may be kept or reduced)} \\
& \textstyle\sum_i w_i \le I && \text{($= I$ if cash is not allowed)} \\
& \mathcal R(w) \le L \\
& w_i = w^0_i \quad \text{for frozen stocks} && \text{(step 6)}
\end{aligned}
$$

* **Deterministic:** $\mathcal R(w)$ is the daily volatility and the limit is the annual limit
  scaled to a day (20% a year by default):

  $$
  \mathcal R(w) = \sqrt{\lVert B^\top w\rVert_2^2 + \textstyle\sum_i d_i w_i^2}, \qquad L = \frac{\text{max\_volatility}}{\sqrt{252}}
  $$

* **Probabilistic:** $\mathcal R(w)$ is the **CVaR 5%**, the average loss in the worst 5% of the
  $S$ simulated outcomes over the holding period, written as a linear program (Rockafellar–Uryasev):

  $$
  \mathcal R(w) = \min_{\zeta}\; \zeta + \frac{1}{0.05\, S}\sum_{s=1}^{S} \max\!\big(-w^\top r^{(s)} - \zeta,\; 0\big)
  $$
 The limit is `max_cvar` (5% by default). It
  holds for the whole holding period, so it should grow with it: about 4% for weekly is
  comparable to 8% for monthly.
* $I = \max\big(1 - 2c - \text{fee}\cdot\min(n, 50)/V,\; 0.5\big)$, with $n$ shortlisted stocks and
  $V$ your money, leaves room for the costs.
* The $0.001\,\mathcal R(w)$ term only breaks ties: among portfolios with the same return, take the
  safer one.
* Everything is multiplied by 100 (percent) so the numbers suit the solver. It is solved by
  cvxpy with CLARABEL, falling back to ECOS and SCS.

**What the solution looks like.** The objective is *linear* in $w$, so the solver fills the best
stock to `max_weight`, then the next, and so on, until the money or the risk limit runs out. The
risk limit is what spreads money over more stocks: it prefers stocks that move differently from
the ones already held. With a 10% maximum and a risk limit that isn't reached, you get **about
10 stocks at 10% each**. Proportional costs make it keep a position unless the move clearly pays.

### 6. Fixed fees

A fee per order (€1 at Trade Republic) can't go into this kind of problem directly. Instead, up
to 5 rounds:

1. Solve.
2. For every trade $\Delta w_i = w_i - w^0_i$, the expected gain in money is
   $g_i = \big((\mu_i - r_c)\,\Delta w_i - c\,\lvert\Delta w_i\rvert\big)\, V$.
   If $g_i < \text{fee}$, or $\lvert\Delta w_i\rvert V$ is below `min_trade`, cancel that trade (freeze
   the stock at its current weight).
3. Solve again without those trades.

If the frozen positions alone already break the risk limit, the limit is dropped and risk is
penalised instead (rather than failing).

### 7. Whole shares and cash

Target shares $q_i = \lfloor w_i V / p_i \rfloor$, with $p_i$ the price. Stocks the optimiser left unchanged keep exactly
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
| `rebalance_every` / holding period | 21 days (Advisor: 5) | How often to decide; how far ahead $\mu$ and risk look |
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
| `vol_model`, `mean_model` | – | Probabilistic: where volatility/tails and means come from. Empty `vol_model` = the distribution model with the lowest validation NLL (the dashboard pre-selects it too) |

### 11. Known weaknesses of the current method

1. **No market return.** $\mu$ is relative to the average stock, so the optimiser treats the
   market as earning 0%. Compared with cash it under-invests, and badly so for long holding periods.
2. **Corner solutions.** The linear objective gives ~10 stocks at the maximum weight. Results
   depend a lot on `max_weight`, and errors in $\mu$ aren't diversified away.
3. **$\mu$ is taken at face value.** A score of 1.7 is treated as a sure 0.73%, though the IC
   behind it is small and uncertain.
4. **One-shot decisions.** Each rebalance plans only until the next one, and all trading
   happens on one day, so results depend on the luck of that date.
5. **Fixed fees by heuristic.** The pruning in step 6 is good but not exactly optimal.

---

## Part 2 · Other ways to optimise

Ordered roughly by how much they are likely to help, and how easy they are to add here.

### A. Add the market return (equity premium)

*Done in v0.6.1 as `equity_premium` (with $\beta_i = 1$), see section 3.*

**Idea.** Expected return = market + stock-specific part:


$$
\mu_i = \beta_i\, \mathbb E[r_{\text{mkt}}] \cdot \tfrac{h}{252} + IC_h\, \sigma_i\, z_i
$$

with $\mathbb E[r_{\text{mkt}}]$ a setting (e.g. 5–7% a year above cash, from long-run history, or 0
to keep today's behaviour). $\beta_i$ comes from the risk model (its exposure to the first factor).

**Why.** Fixes weakness 1. Stocks then beat cash on average, as they have historically, and the
ranking decides *which* stocks rather than *whether* to invest.

**Cost.** One setting and one line in `Context.market`. The risk limit then decides how much is
invested.

### B. Core-satellite: an index fund plus tilts

**Idea.** Hold SPY (or a world ETF) as the core and let the model tilt away from it: add SPY as an
asset, and replace the volatility limit by a **tracking-error** limit against SPY (e.g. 3–5% a
year):

$$
\max_w\; \alpha^\top (w - w_{\text{SPY}}) - \text{costs}
\quad \text{s.t.}\quad
\operatorname{TE}(w) = \sqrt{(w - w_{\text{SPY}})^\top \Sigma\, (w - w_{\text{SPY}})} \le L_{\text{TE}}
$$

**Why.** What you really want to know is whether you beat the index. With a weak signal, most
of the money belongs in the index (one €1 trade), and only the confident part goes to individual
stocks. Fewer trades, much less risk of lagging the market badly.

**Cost.** Needs the benchmark's prices as a tradable asset, and its exposures in the risk model
(regress SPY on the factors). Medium effort, probably the most useful for a real account.

### C. Mean-variance with risk aversion (instead of only a cap)

**Idea.** The classic Markowitz form, with risk aversion $\gamma$ (and optionally still a cap):

$$
\max_w\; \mu^\top w - \frac{\gamma}{2}\, w^\top \Sigma\, w - \text{costs}
$$

Without constraints the answer is $w^* = \frac{1}{\gamma}\Sigma^{-1}\mu$.

**Why.** The quadratic penalty gives **smooth, diversified** weights: each stock gets weight in
proportion to its expected return per unit of risk, instead of a corner at `max_weight`. Fixes
weakness 2.

**Cost.** Small change in `optimise`; $\gamma$ has to be chosen (e.g. so that average volatility ≈ the
current cap). The repository had this before; it can come back as an option.

### D. Shrink expected returns (Bayesian / Black-Litterman / robust)

**Idea.** Don't trust $\mu$ fully:

* **Shrinkage:** use $\kappa\,\mu$ with $\kappa < 1$ reflecting how uncertain the validation IC is, e.g.
  $\kappa = \overline{IC}^2 / (\overline{IC}^2 + \operatorname{se}(IC)^2)$, or shrink each stock towards the average.
* **Black-Litterman:** start from the market portfolio's implied returns and blend in the model's
  "views" with a confidence that depends on the IC.
* **Robust optimisation:** maximise the *worst case* of $\mu^\top w$ over an uncertainty set around $\mu$.
  With an ellipsoid $\{\tilde\mu : \lVert \Omega^{-1/2}(\tilde\mu - \mu)\rVert \le \kappa\}$ this becomes
  $\max_w\; \mu^\top w - \kappa \lVert \Omega^{1/2} w\rVert_2$: a penalty on bets the model is unsure of.

**Why.** Fixes weakness 3. It reduces turnover and the "10 stocks at 10%" concentration, which
are where estimation error hurts most.

**Cost.** Shrinkage is trivial. Black-Litterman needs market-cap weights (not in the Stooq data).
Robust is one extra term in the objective.

### E. Simple, robust rules (no optimiser)

* **Top-k equal weight:** buy the best $k$ stocks equally (the `top` comparison does this with
  $k$ = 10% of the stocks).
* **Top-k inverse volatility / risk parity:** $w_i \propto 1/\sigma_i$, so each position adds similar risk.
* **Rank-weighted:** $w_i \propto \max(z_i, 0)$.
* **Hierarchical risk parity** (López de Prado, 2016): cluster stocks by correlation, split the
  money between clusters, then within them. Diversified, needs no $\mu$ and no matrix inversion.

**Why.** With a weak signal, simple rules often beat optimisers out of sample (DeMiguel et al.,
2009: "1/N"). They are good **baselines**: an optimiser that can't beat them isn't worth its
complexity.

**Cost.** Easy to add as extra comparisons in the backtest.

### F. Trade less, and smarter

* **No-trade bands:** don't touch a position unless $\lvert w_i - w^*_i\rvert > b$ for a band $b$. Fewer €1 fees for small adjustments.
* **Partial trading towards the aim** (Gârleanu & Pedersen, 2013): with a fading signal and
  costs, the best move is only part of the way towards the ideal portfolio $w^*$ each time:
  $w_{t} = w_{t-1} + a\,(w^*_t - w_{t-1})$, with $0 < a \le 1$ smaller when costs are high and
  larger when the signal fades fast.
* **Fixed fees exactly:** a mixed-integer program with a yes/no variable $y_i$ per trade:
  $-\text{fee}\sum_i y_i$ in the objective and $\lvert w_i - w^0_i\rvert \le y_i$, $y_i \in \{0,1\}$. Exact, but needs a MIP solver (e.g. HiGHS via cvxpy) and is slower.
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

* **Volatility targeting:** invest a share $\min(1,\ \sigma_{\text{target}} / \hat\sigma_t)$, so predicted
  volatility stays at a target (more cash when markets are wild). Historically improves Sharpe ratios for stock
  portfolios (Moreira & Muir, 2017).
* **Drawdown control:** reduce exposure after losses beyond a threshold.
* **Kelly / growth-optimal sizing:** maximise $\mathbb E[\log(1 + w^\top r)] \approx \mu^\top w - \tfrac12 w^\top\Sigma w$,
  i.e. mean-variance with $\gamma = 1$. Practitioners use a *fraction* (½ Kelly) because $\mu$ is uncertain.

### I. Better use of the models

* **IC-weighted blend:** $z_i = \sum_m a_m z_{m,i}$ with $a_m \propto IC_m$ (or $IC_m / s_{IC,m}$) instead of equal weights.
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
