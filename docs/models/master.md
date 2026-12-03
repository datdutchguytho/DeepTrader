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
  the ×F keeps the average weight at 1. The temperature (5) keeps weights from
  becoming too extreme.
* **Intra-stock** first: each day's vector of a stock then summarises that stock's
  recent past, so the following inter-stock step can link "B several days ago" to
  "A today" (cross-time correlation).
* **Inter-stock** at every day of the window, not only the last one.
* **Temporal aggregation** uses the latest day as the query to pool the window.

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
