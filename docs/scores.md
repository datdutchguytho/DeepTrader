# Scores, ranks and blends: the maths from prices to expected returns

This document follows one number through the whole lab: from raw prices, through features
and a model, to a **score**, a **rank**, a **blend** of models, and finally an **expected
return** that the optimiser can use. The optimiser itself is explained in
[How the portfolio is optimised](optimisation.md); each model's own equations are in its
model document.

Code: `src/stockml/data/features.py`, `data/dataset.py`, `training/trainer.py`,
`evaluation/metrics.py`, `evaluation/backtest.py`, `portfolio/signals.py`,
`portfolio/selection.py`, `portfolio/advisor.py`.

---

## 1 · Notation

| Symbol | Meaning |
|---|---|
| $t$ | a trading day; everything is known at the **close** of day $t$ |
| $i = 1,\dots,N_t$ | the stocks that have a price on day $t$ |
| $P_{i,t}$, $O_{i,t}$, $H_{i,t}$, $L_{i,t}$, $V_{i,t}$ | close, open, high, low, volume |
| $L$ | lookback: the number of past days a model sees (`lookback`, default 20) |
| $F$, $M$ | number of stock features (9) and market features (7) |
| $s_{i,t}$ | the **score** a model gives stock $i$ on day $t$ (higher = better expected) |
| $r_{i,t+1}$ | the **next-day return**, the thing to predict |

The task, every day: **rank the stocks by $r_{i,t+1}$ using only what is known at the close of
day $t$**. Only the order matters, not the level: "which stocks beat the others tomorrow".

$$
r_{i,t+1} = \frac{P_{i,t+1}}{P_{i,t}} - 1
$$

---

## 2 · Features

With the log return $\ell_{i,t} = \ln P_{i,t} - \ln P_{i,t-1}$, the nine stock features of day $t$ are

$$
\begin{aligned}
\text{ret}_k &= \ln P_{i,t} - \ln P_{i,t-k}, \quad k \in \{1, 5, 20, 60\} \\
\text{vol}_{20} &= \operatorname{sd}\big(\ell_{i,t-19}, \dots, \ell_{i,t}\big) \\
\text{range}_{hl} &= \ln (H_{i,t} / L_{i,t}) \\
\text{ret}_{oc} &= \ln (P_{i,t} / O_{i,t}) \\
\text{volume}_z &= \frac{\ln V_{i,t} - \operatorname{mean}_{20}(\ln V_i)}{\operatorname{sd}_{20}(\ln V_i)} \\
\text{ma\_gap}_{20} &= \frac{P_{i,t}}{\operatorname{mean}(P_{i,t-19}, \dots, P_{i,t})} - 1
\end{aligned}
$$

The market features use the equal-weighted market return $m_t = \frac{1}{N_t}\sum_i \ell_{i,t}$:

$$
\text{mkt\_ret}_k = \sum_{j=0}^{k-1} m_{t-j} \;(k = 1, 5, 20), \qquad
\text{mkt\_vol}_k = \operatorname{sd}(m_{t-k+1},\dots,m_t) \;(k = 5, 20, 60), \qquad
\text{mkt\_dispersion} = \operatorname{sd}_i(\ell_{i,t})
$$

Every window ends at $t$, so no feature uses a price after the close of day $t$
(`tests/test_no_leakage.py` checks this by changing future prices).

### Cross-sectional standardisation

Each stock feature is standardised **across the stocks of the same day**, and clipped:

$$
\tilde x_{i,t} = \operatorname{clip}\!\left(\frac{x_{i,t} - \bar x_t}{\operatorname{sd}_t(x)}, -5, 5\right),
\qquad \bar x_t = \frac{1}{N_t}\sum_{j} x_{j,t}
$$

This removes whatever all stocks share that day (a market rally lifts every $\text{ret}_1$), so
the models see only *relative* information, which is what the ranking task needs.
Market features are instead standardised over time with the **training period's** mean and
standard deviation (also clipped at $\pm 5$), so they keep the information "today is a
volatile day".

### The training label

Models learn the next-day return standardised across stocks, clipped at $\pm 3$:

$$
y_{i,t} = \operatorname{clip}\!\left(\frac{r_{i,t+1} - \bar r_{t+1}}{\operatorname{sd}_t(r_{t+1})}, -3, 3\right)
$$

The clipping keeps a single takeover jump from dominating a day's loss. The distribution
models (🎲) learn instead in **volatility units**, $r_{i,t+1}/\hat\sigma_{i,t}$, with
$\hat\sigma_{i,t}$ the 20-day standard deviation of the stock's returns (floored at 0.2% a day).

### One training example

One example is **one day with all its stocks**:

$$
X_t \in \mathbb R^{N \times L \times F}, \qquad
M_t \in \mathbb R^{L \times M}, \qquad
\text{mask}_t \in \{0,1\}^N, \qquad
y_t \in \mathbb R^N
$$

Per-stock models (LSTM, GRU, LightGBM) process the $N$ rows independently with shared weights;
cross-stock models (attention) use all $N$ together.

---

## 3 · Training the networks

All neural networks share one training loop. With $\hat y_{i,t}$ the network's output and
$\mathcal{I}_t$ the stocks present on day $t$:

**MSE loss** (`loss: mse`, default)

$$
\mathcal L_{\text{MSE}} = \frac{1}{\sum_t \lvert\mathcal I_t\rvert}\sum_t \sum_{i \in \mathcal I_t} \big(\hat y_{i,t} - y_{i,t}\big)^2
$$

**IC loss** (`loss: ic`): minus the average daily correlation, which optimises the ranking directly
and ignores the scale of the output:

$$
\mathcal L_{\text{IC}} = -\frac{1}{B}\sum_{t} \frac{\sum_i (\hat y_{i,t}-\bar{\hat y}_t)(y_{i,t}-\bar y_t)}
{\sqrt{\sum_i (\hat y_{i,t}-\bar{\hat y}_t)^2 \sum_i (y_{i,t}-\bar y_t)^2}}
$$

**Likelihood loss** (distribution models `gru_t`, `factorvae`): the negative log-likelihood of the
realised return under the forecast distribution, see their documents.

**Optimisation**: AdamW with learning rate $\eta$ (`lr`) and weight decay $\lambda$ (`weight_decay`);
the gradient norm is clipped at `grad_clip`; the learning rate is halved when the validation score
has not improved for 2 epochs; training stops after `patience` epochs without improvement, and the
**best** epoch's weights are kept. The validation score is the rank IC (or the loss, `monitor: loss`;
distribution models always use their likelihood).

**MC dropout** (`mc_dropout_samples` $= S > 0$): after training, dropout is switched back on and the
network predicts $S$ times. The spread

$$
u_{i,t} = \operatorname{sd}\big(\hat y^{(1)}_{i,t}, \dots, \hat y^{(S)}_{i,t}\big)
$$

is saved as `score_std`: how unsure the model is about that score (Gal & Ghahramani, 2016).

---

## 4 · What each model's score is

| Model | Score $s_{i,t}$ |
|---|---|
| `random` | a standard normal draw |
| `historical_mean` | the stock's average daily return over the training period |
| `momentum` | $\tilde x$ of $\text{ret}_{20}$ |
| `reversal` | $-\tilde x$ of $\text{ret}_5$ |
| `lightgbm` | the boosted trees' prediction of $y_{i,t}$ |
| `lstm` … `cross_attention_off` | the network's output $\hat y_{i,t}$ |
| `gru_t`, `factorvae` | the forecast mean (location) of the return distribution |
| `ewma_vol`, `garch` | $-\hat\sigma_{i,t}$: calm stocks first (low-volatility anomaly) |
| `chronos`, `kronos` | the forecast return $\hat P_{i,t+1}/P_{i,t} - 1$ (Chronos: the median) |

Scores of different models are in different units. Only their **order** across stocks is compared.

---

## 5 · Is a score any good? Daily correlation with the outcome

All metrics are computed **per day, across stocks**, then averaged over the $T$ days of a period.

**IC** (information coefficient): Pearson correlation of scores and next-day returns,

$$
IC_t = \rho\big(s_{\cdot,t},\, r_{\cdot,t+1}\big)
= \frac{\sum_i (s_{i,t}-\bar s_t)(r_{i,t+1}-\bar r_{t+1})}{\sqrt{\sum_i (s_{i,t}-\bar s_t)^2\,\sum_i (r_{i,t+1}-\bar r_{t+1})^2}}
$$

**Rank IC**: the same on ranks (Spearman), robust to outliers. This is the main metric:

$$
RankIC_t = \rho\big(\operatorname{rank}(s_{\cdot,t}),\, \operatorname{rank}(r_{\cdot,t+1})\big)
$$

**Mean, ICIR and t-statistic** over the period:

$$
\overline{IC} = \frac{1}{T}\sum_t IC_t, \qquad
ICIR = \frac{\overline{IC}}{\operatorname{sd}(IC_t)}, \qquad
t = ICIR \cdot \sqrt{T}
$$

$t \ge 2$ means "unlikely to be luck" for **one** pre-planned test; after trying many models,
ask more (Harvey, Liu & Zhu argue for $t \ge 3$).
How big is good? On real daily data a rank IC of 0.02–0.06 is already useful. The
*fundamental law of active management* (Grinold & Kahn) explains why a small number is worth
something: with breadth $N$ independent bets a day, the information ratio grows like
$IC \cdot \sqrt{N}$.

**Hit rate**: how often a stock above the day's median score also has an above-median return,

$$
\text{hit}_t = \frac{1}{N_t}\sum_i \mathbf 1\Big[\big(s_{i,t} > \operatorname{med}_t(s)\big) = \big(r_{i,t+1} > \operatorname{med}_t(r)\big)\Big]
$$

0.5 is a coin flip.

**Quantile returns**: each day, sort the stocks by score into $Q$ equal groups, and average the
next-day return of each group over all days. A useful model rises steadily from group 1 to $Q$.

**Ranking backtest** (Results page). With $k = \operatorname{round}(N_t \cdot \texttt{top\_frac})$
and $\mathcal T_t$, $\mathcal B_t$ the top and bottom $k$ stocks by score:

$$
w^{LS}_{i,t} = \begin{cases} +\tfrac{0.5}{k} & i \in \mathcal T_t \\ -\tfrac{0.5}{k} & i \in \mathcal B_t \\ 0 & \text{otherwise} \end{cases}
\qquad
w^{LO}_{i,t} = \tfrac{1}{k}\,\mathbf 1[i \in \mathcal T_t]
$$

$$
R_{t+1} = \sum_i w_{i,t}\, r_{i,t+1} - c \cdot \underbrace{\sum_i \lvert w_{i,t} - w_{i,t-1}\rvert}_{\text{turnover}},
\qquad c = \texttt{cost\_bps}/10^4
$$

and from the daily returns $R$ over $T$ days ($252$ trading days a year):

$$
\text{annual return} = \Big(\prod_t (1+R_t)\Big)^{252/T} - 1, \quad
\text{Sharpe} = \frac{\bar R}{\operatorname{sd}(R)}\sqrt{252}, \quad
\text{max DD} = \min_t \Big(\frac{W_t}{\max_{u \le t} W_u} - 1\Big)
$$

with $W_t$ the wealth curve; Calmar = annual return / |max DD|. The distribution metrics (NLL,
CRPS, coverage, PIT, VaR) are in [Evaluation](evaluation.md).

---

## 6 · From scores to ranks: the rank z-score

To combine models, each model's scores are turned into **rank z-scores** every day:

$$
z_{m,i,t} = \frac{q_{m,i,t} - \bar q_t}{\operatorname{sd}_t(q)}, \qquad
q_{m,i,t} = \operatorname{rank}_i\big(s_{m,\cdot,t}\big) \in \{1,\dots,N_t\}
$$

Ranks forget the units and the outliers of each model, so the z-scores of different models can be
averaged. The ranks $1..N$ have mean $\frac{N+1}{2}$ and standard deviation $\approx N/\sqrt{12}$, so
the best stock gets

$$
z_{\max} \approx \frac{(N-1)/2}{N/\sqrt{12}} \approx \sqrt 3 \approx 1.73
$$

and the scores spread evenly between $-1.73$ and $+1.73$, with mean 0 and standard deviation 1,
whatever the model.

**Confidence (optional)**: with MC dropout, a score the model is unsure about is shrunk towards 0,

$$
z_{m,i,t} \leftarrow \frac{z_{m,i,t}}{1 + \big(u_{m,i,t} / \operatorname{sd}_t(s_m)\big)^2}
$$

so a spread as big as the typical difference between stocks halves the score.

---

## 7 · Blending models

The **blend** of a set of models $\mathcal M$ averages their rank z-scores (a model without a score
for a stock counts as 0 for it), optionally smooths over time, and ranks once more:

$$
b_{i,t} = \frac{1}{\lvert\mathcal M\rvert}\sum_{m\in\mathcal M} z_{m,i,t},
\qquad
\tilde b_{i,t} = (1-\alpha)\,\tilde b_{i,t-1} + \alpha\, b_{i,t} \;\;\text{(optional)},
\qquad
z_{i,t} = \operatorname{rankz}_t\big(\tilde b_{\cdot,t}\big)
$$

The smoothing is an exponential average with half-life $H$ days (`halflife`),
$\alpha = 1 - 2^{-1/H}$. A smoother signal changes less from day to day, so it trades less.

**Why blending helps.** If two models each have IC $\overline{IC}$ and their z-scores are
correlated with $\rho$ across stocks, the IC of their average is roughly

$$
IC_{\text{blend}} \approx \frac{2\,\overline{IC}}{\sqrt{2 + 2\rho}}
= \overline{IC}\sqrt{\frac{2}{1+\rho}}
$$

so two equally good but different models ($\rho = 0.5$) give about 15% more IC; two copies of
the same model ($\rho = 1$) give nothing. A **weak** model, on the other hand, pulls the blend
towards its own IC, which is why the selection below exists.

### Automatic selection on the validation period

Using only the **validation** days (the test period is never looked at):

1. **Filter.** Keep model $m$ if its next-day rank IC is significant and its signal does not
   reverse over the holding period of $h$ days:

   $$
   t_m = \frac{\overline{IC}_m}{\operatorname{sd}(IC_{m,t})}\sqrt{T} \;\ge\; t_{\min}\;(=2),
   \qquad
   IC_{h,m} = \sum_{k=0}^{h-1} IC_m(k) > 0
   $$

   where $IC_m(k)$ is the average rank IC of today's score with the return $k+1$ days later.
   (and its IC must be positive at all).
2. **Forward selection.** Start with the kept model with the highest next-day IC. Then repeatedly
   add the model that raises the blend's next-day rank IC most, as long as the new IC is at least
   $(1 + \texttt{min\_gain}) = 1.02$ times the old one. Stop when no model helps enough.
3. If no model passes the filter, the single best model with a positive IC is used, flagged as
   "not significant".

---

## 8 · From the blend to an expected return

A rank says which stock is better, not by how much. The optimiser needs returns in the same units
as risk and costs. **Grinold's rule** (Grinold & Kahn, *Active Portfolio Management*): a stock
$z$ standard deviations above average is expected to beat the average by $IC \cdot z$ of its own
volatility. Over a holding period of $h$ days:

$$
\boxed{\;\mu_i = IC_h \cdot \sigma_i \cdot z_i\;}
\qquad
IC_h = \max\Big(0,\; \sum_{k=0}^{h-1} IC(k)\Big)
$$

* $z_i$: the blend's rank z-score on the decision day;
* $\sigma_i$: the stock's daily volatility (last 60 days, or a distribution model's forecast);
* $IC(k)$: the blend's average rank IC with the return $k+1$ days later, measured on validation days
  whose outcome is known before the end of validation (a lag measured on fewer than 60 days counts
  as 0).

A daily signal fades, so $IC_h$ grows much more slowly than $h \cdot IC(0)$; with
$IC_h \le 0$ all expected returns are 0 and the optimiser only minimises risk. Example:
$IC_h = 0.05$, $\sigma_i = 2\%$, $z_i = 1.7$ give $\mu_i = 0.05 \times 0.02 \times 1.7 = 0.17\%$ over
the period.

$\mu_i$ is a return **relative to the average stock**: the features and labels were
standardised across stocks, so the models know nothing about the direction of the whole market.

What happens next (risk, costs, fees, whole shares, the decision to switch) is in
[How the portfolio is optimised](optimisation.md).

---

## References

* Grinold, R. & Kahn, R. (2000). *Active Portfolio Management* (2nd ed.). McGraw-Hill.
* Gal, Y. & Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.
* Harvey, C., Liu, Y. & Zhu, H. (2016). *… and the Cross-Section of Expected Returns.* Review of Financial Studies 29(1).
* Loshchilov, I. & Hutter, F. (2019). Decoupled weight decay regularization (AdamW). *ICLR*.
