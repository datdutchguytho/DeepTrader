# Cross-stock attention ("history of many stocks → one target")

Code: `src/stockml/models/cross_attention.py` · names: `cross_attention`, `cross_attention_off`

## The idea

Give the model the recent history of many stocks, and let self-attention work out
which of them are informative for the stock you want to predict. If stock A tends to
move a day before stock B (a supplier before its customer, a sector leader before
its followers), the attention from B to A should become large.

Related published models: iTransformer (one token per series, attention across
series), DTML (attention-LSTM + market context + attention across stocks), MASTER
(attention over time and across stocks), and graph models such as HIST that start
from known stock relations. This model is the simplest version that contains the
essential parts, so you can change one thing at a time.

## Architecture

```
stock 1 window (L × F) ─► GRU ─► h_1 ─┐
stock 2 window (L × F) ─► GRU ─► h_2 ─┤   + learned stock embedding e_i (identity)
   ...                                 ├─► K × [LayerNorm → multi-head attention across stocks → +]
stock N window (L × F) ─► GRU ─► h_N ─┘          [LayerNorm → feed-forward             → +]
                                         ─► LayerNorm ─► Linear ─► score_i for every stock i
```

* **GRU encoder (shared weights)** turns each stock's window into one vector. Same as
  the `gru` baseline, so any gain must come from the next step.
* **Stock embedding**: attention compares vectors, and without an identity signal
  the model cannot learn "B listens to A specifically". With an embedding per stock it
  can learn stable links; the GRU part keeps the links input-dependent.
* **Attention across stocks**: row *i* of the attention matrix tells you how much
  stock *i*'s prediction draws on each other stock. The Model Insights page plots it,
  and on synthetic data marks the true leader → follower links.

## The maths

**1 · Encode each stock** with a shared GRU (equations in [LSTM and GRU](lstm_gru.md)) over its
$L$ days of features, and add a learned identity vector $e_i \in \mathbb R^d$:

$$
h^{(0)}_i = \operatorname{GRU}\big(x_{i,t-L+1}, \dots, x_{i,t}\big) + e_i \qquad (d = \texttt{hidden\_size})
$$

**2 · Attention across stocks.** Stack the $N$ vectors as rows of $H \in \mathbb R^{N\times d}$. One
attention head $a$ with $d_a = d / n_{\text{heads}}$ computes

$$
Q = H W^Q_a,\quad K = H W^K_a,\quad V = H W^V_a, \qquad
A_a = \operatorname{softmax}\!\Big(\frac{Q K^\top}{\sqrt{d_a}}\Big) \in \mathbb R^{N \times N}
$$

$A_{a,ij}$ is how much stock $i$ draws on stock $j$; each row sums to 1, and stocks without data that
day get weight 0 (padding mask). The heads' outputs $A_a V$ are concatenated and mixed by $W^O$:

$$
\operatorname{MHA}(H) = \big[A_1V_1, \dots, A_{n_h}V_{n_h}\big]\, W^O
$$

Each of the $K$ (`n_layers`) blocks is a pre-norm Transformer block:

$$
\begin{aligned}
H' &= H + \operatorname{dropout}\big(\operatorname{MHA}(\operatorname{LN}(H))\big)\\
H'' &= H' + \operatorname{dropout}\Big(W_2\, \operatorname{dropout}\big(\operatorname{GELU}(W_1 \operatorname{LN}(H') + b_1)\big) + b_2\Big)
\end{aligned}
$$

with LayerNorm $\operatorname{LN}$ and a feed-forward network twice as wide as $d$.

**3 · Score** every stock from its updated vector:

$$
s_{i,t} = w^\top \operatorname{LN}\big(h^{(K)}_i\big) + b
$$

The Model Insights heatmap shows $\bar A = \frac{1}{n_h}\sum_a A_a$ of the last block.

**Ablation.** `cross_attention_off` skips step 2: $s_{i,t} = w^\top \operatorname{LN}(h^{(0)}_i) + b$.
Same encoder, same embedding, same training; the difference between the two is the value of
looking across stocks.

**Cost.** The attention matrix has $N^2$ entries per head and day: memory grows like
$B \cdot n_h \cdot N^2$ (batch size $B$). The Train page warns when this gets large.

## Design decisions and why

1. **Every stock is a target, not just one.** Training on one target stock gives about
   250 examples per year, far too few. Predicting all N stocks of a day at once
   multiplies the training signal by N, while attention still lets each stock draw on
   all others. To study one stock, read its score and its attention row.
2. **No same-day leakage.** All inputs end at the close of day t and the label is the
   return from t to t+1. If B's day-(t+1) return were in A's input, attention would
   learn same-day co-movement (very strong, useless in practice). The lead–lag heatmap
   on the Data page shows how much genuinely *predictive* cross-stock structure exists.
3. **Built-in ablation.** `cross_attention_off` is the same network with the
   attention switched off (it becomes a GRU + stock embedding). The difference between
   the two runs is the value of looking across stocks, and nothing else.
4. **Small by default.** One attention layer, 64 hidden units. Noisy data punishes size.

## What happened on the synthetic market

The synthetic market plants a lead–lag effect: in each sector one leader's
idiosyncratic move is followed the next day by the other stocks (strength `lead_strength`),
plus a weak reversal effect. A model that knew the true links exactly would reach a
test rank IC of about 0.16 at strength 0.25 and higher at 0.4.

| lead_strength | `cross_attention` test rank IC | per-stock models (GRU, LSTM, LightGBM) | reversal rule |
|---|---|---|---|
| 0.25 | ≈ 0.035 (did **not** find the links) | ≈ 0.04 | ≈ 0.045 |
| 0.40 | ≈ 0.21 | ≈ 0.04 | ≈ 0.04 |
| 0.60 | ≈ 0.32 | ≈ 0.04 | ≈ 0.04 |

*(Single runs with 40 epochs and patience 12, 850 training days, 40 stocks. Exact values
vary by seed; run them yourself.)*

In the full run of `configs/synthetic.yaml` (strength 0.4), the other attention models
did **not** find the links either: iTransformer ≈ 0.023, DTML ≈ 0.041, MASTER ≈ 0.028,
versus 0.21 for `cross_attention` and 0.037 for `cross_attention_off`. Likely reasons:

* **MASTER has no notion of stock identity.** Its attention compares feature vectors
  only, so it can learn "stocks that look like X follow stocks that look like Y" but not
  "SYN05 follows SYN01". The planted links are fixed identities, which favours a model
  with a stock embedding. Real lead–lag effects are a mix of both kinds.
* **iTransformer over-fits** through its large flatten-and-project layer (training loss
  falls fast while validation loss rises), before the attention finds the links.
* **DTML** has per-stock scale/shift parameters but no additive identity vector before
  the attention; adding one is a small change worth testing.

These are observations from one seed and default hyper-parameters, not verdicts on
the published models, which were tuned for other data (Chinese and US equities with
features like Alpha158).

Lessons:

* The mechanism works: when the links are found, the attention puts most of its weight
  on the true leaders (see the heatmap), and the gain over the per-stock models is large.
* **There is a threshold.** Below a certain signal-to-noise ratio *for the amount of
  data available*, the attention never locks on, and the model falls back to what
  per-stock models learn. Real lead–lag effects between large US stocks are much weaker
  than 0.25 in this setup. Expect them to be hard to learn from a few years of daily data.
  More data (more stocks, intraday bars, longer history) or prior structure (sector
  or supply-chain graphs, as in HIST) helps.
* The links are found late in training (validation IC jumps after many flat epochs),
  so early stopping needs patience.

## Ideas to try next

* Use the IC loss (`train.loss: ic`). Similar results here, sometimes more stable.
* Add the market context (as in DTML) or the market-guided feature gate (as in MASTER).
* Restrict attention to known neighbours (same sector) as a prior, then relax it.
* Attend over (stock, day) pairs instead of stocks, so lags longer than one day can
  be linked (MASTER does this in two steps).
* Use intraday data: lead–lag effects are stronger at short horizons.

## Hyper-parameters

`hidden_size` (64), `n_heads` (4), `n_layers` (1), `dropout` (0.1),
`use_cross_attention` (true), `use_stock_embedding` (true).

## References

* Lo, A. & MacKinlay, A. C. (1990). *When Are Contrarian Profits Due to Stock Market Overreaction?* Review of Financial Studies 3(2). (Large stocks lead small stocks.)
* Cohen, L. & Frazzini, A. (2008). *Economic Links and Predictable Returns.* Journal of Finance 63(4). (Customer news predicts supplier returns.)
* Liu, Y. et al. (2024). *iTransformer.* ICLR 2024. arXiv:2310.06625.
* Yoo, J. et al. (2021). *DTML.* KDD 2021.
* Li, T. et al. (2024). *MASTER.* AAAI 2024. arXiv:2312.15235.
* Xu, W. et al. (2021). *HIST.* arXiv:2110.13716.
