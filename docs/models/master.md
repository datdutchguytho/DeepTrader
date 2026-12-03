# MASTER: Market-Guided Stock Transformer

Code: `src/stockml/models/master.py` · name: `master`

Li, T., Liu, Z., Shen, Y., Wang, X., Chen, H. & Huang, S. (2024). *MASTER: Market-Guided
Stock Transformer for Stock Price Forecasting.* AAAI 2024. arXiv:2312.15235.
Official code: <https://github.com/SJTU-DMTai/MASTER>

## Two observations behind the design

1. **Stock correlations are momentary and cross-time.** Which stocks move together
   changes from day to day, and B's move on Monday can relate to A's move on Wednesday.
   One fixed correlation matrix, or attention only on the final day, misses this.
2. **Feature usefulness depends on the market.** Momentum helps in calm trends and
   hurts in sell-offs. Rather than learning one fixed weighting, let the current
   market state decide which features to emphasise.

## Architecture

```
market state m (day t) ─► Linear ─► softmax(· / temperature) × F ─► gate α (F weights, mean 1)

stock features x (N × L × F) × α
   ─► Linear(F → d) + positional encoding
   ─► intra-stock attention: for each stock, attention across its L days
   ─► inter-stock attention: for each day k, attention across the N stocks
   ─► temporal aggregation: λ_k = softmax(z_k · W z_L), e = Σ_k λ_k z_k
   ─► Linear ─► score
```

* **Gating** multiplies each feature by a weight chosen by today's market features;
  the factor $F$ keeps the average weight at 1. The temperature (5) keeps weights from
  becoming too extreme.
* **Intra-stock** first: each day's vector of a stock then summarises that stock's
  recent past, so the following inter-stock step can link "B several days ago" to
  "A today" (cross-time correlation).
* **Inter-stock** at every day of the window, not only the last one.
* **Temporal aggregation** uses the latest day as the query to pool the window.

## The maths

**1 · Market-guided gate.** From the market features of the last day $m_t \in \mathbb R^M$, a weight per
feature, averaging 1 (temperature $\theta$ = `gate_temperature`, 5):

$$
g = F \cdot \operatorname{softmax}\!\Big(\frac{W_g m_t + b_g}{\theta}\Big) \in \mathbb R^F,
\qquad \tilde x_{i,\tau} = g \odot x_{i,\tau}
$$

**2 · Embed** each day with a linear layer and the sinusoidal position code $p_\tau$
(Vaswani et al., 2017): $z^{(0)}_{i,\tau} = W \tilde x_{i,\tau} + b + p_\tau$, with

$$
p_{\tau, 2k} = \sin\!\big(\tau / 10000^{2k/d}\big), \qquad p_{\tau, 2k+1} = \cos\!\big(\tau / 10000^{2k/d}\big)
$$

**3 · Intra-stock attention**: for each stock, a Transformer block over its $L$ days
(`t_heads` heads), so each day's vector summarises the stock's recent past:
$z^{(1)}_{i,\cdot} = \operatorname{Block}_{\text{time}}\big(z^{(0)}_{i,\cdot}\big)$.

**4 · Inter-stock attention**: for each day $\tau$, a block across the $N$ stocks (`s_heads` heads):
$z^{(2)}_{\cdot,\tau} = \operatorname{Block}_{\text{stocks}}\big(z^{(1)}_{\cdot,\tau}\big)$.
Because step 3 already mixed time, stock $i$ on day $\tau$ can relate to what stock $j$ did on
earlier days (cross-time correlation).

**5 · Temporal aggregation** with the last day as query, and the score:

$$
\lambda_{i,\tau} = \operatorname{softmax}_\tau\big(z^{(2)\top}_{i,\tau}\, W_\lambda\, z^{(2)}_{i,t}\big),
\qquad
e_i = \sum_\tau \lambda_{i,\tau}\, z^{(2)}_{i,\tau},
\qquad
s_{i,t} = w^\top e_i + b
$$

The blocks are the pre-norm blocks of [Cross-stock attention](cross_attention.md). Memory grows like
$B\,(N L^2 + L N^2)$, the most of all models here.

## Differences from the official implementation

* The paper's market state uses index returns and volumes over several windows
  (for CSI300/CSI800); here the 7 market features of this repo are used.
* Official defaults: `d_model` 256, lookback 8 days, 158 Alpha158 features, high
  dropout. Defaults here are smaller (`d_model` 64, lookback 20) to train on a CPU.
* Same regression target and loss as the other models.

## Cost

The most expensive model here: attention over L days for N stocks plus attention
over N stocks for L days, per sample. Reduce `lookback` (8 as in the paper) or
`d_model` if it is slow.

## What to look at in the dashboard

* **Model Insights → feature gate**: the average weight the market state gives each feature.
* **Attention between stocks** (averaged over the window days) and **attention over time** (λ).

## Reported results (for orientation)

The paper evaluates on Chinese CSI300 and CSI800 stocks (Qlib data) and reports
higher IC, rank IC and portfolio returns than LSTM, GRU, Transformer, GAT, DTML and
HIST baselines. Those numbers come from a different market and feature set, so
compare models *within* this repo's runs rather than with the paper's tables.

## References

* MASTER paper and code (above).
* Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS 2017. arXiv:1706.03762.
