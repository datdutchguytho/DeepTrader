# DTML: Data-axis Transformer with Multi-Level contexts

Code: `src/stockml/models/dtml.py` · name: `dtml`

Yoo, J., Soun, Y., Park, Y. & Kang, U. (2021). *Accurate Multivariate Stock Movement
Prediction via Data-Axis Transformer with Multi-Level Contexts.* KDD 2021, pp. 2037–2045.
<https://doi.org/10.1145/3447548.3467297>

## The question DTML asks

"How can we efficiently correlate multiple stocks?" Earlier approaches used fixed
graphs (same industry, supply chain). DTML learns **asymmetric and dynamic**
correlations end to end: A can matter for B without B mattering for A, and the
weights change every day with the inputs.

## Architecture (three stages)

```
1. time-axis attention, per stock
   features ─► Linear+tanh ─► LSTM ─► states h_1..h_L
   weights α_k = softmax(h_k · h_L)          (similarity of each day to today)
   context_i = Σ_k α_k h_k
   context normalisation: z-score, then learned scale & shift per stock

2. multi-level context
   market series ─► (same kind of attention-LSTM) ─► market context
   h_i = context_i + β · market context       (β = market_weight, default 0.1)

3. data-axis attention, across stocks
   A = MultiHeadAttention(h, h, h)            (N × N weights per head)
   h'_i = tanh(h_i + MLP(h_i + A_i))  ─► Linear ─► score_i
```

### Why each part

* **Attention-LSTM** (cf. Qin et al., 2017, DA-RNN): instead of keeping only the last
  state, earlier days that resemble today get more weight. This helps when a pattern
  from a few days ago is what matters.
* **Context normalisation** puts all stocks' summaries on a comparable scale before
  they are compared by attention; the per-stock scale and shift keep stock identity.
* **Multi-level context**: a stock's behaviour depends on the market regime. Adding
  the market summary to every stock lets the cross-stock attention compare stocks
  *given* the market state.
* **Data-axis attention**: the learned correlation step. It is the same mechanism as
  iTransformer's, but applied to richer per-stock summaries.

## The maths

**1 · Attention-LSTM per stock.** A feature layer and an LSTM read the window; the last state is the
query of an attention over the days:

$$
h_\tau = \operatorname{LSTM}\big(\tanh(W x_{i,\tau} + b)\big), \qquad
\alpha_\tau = \frac{\exp(h_\tau^\top h_t)}{\sum_{\tau'} \exp(h_{\tau'}^\top h_t)}, \qquad
c_i = \sum_{\tau=t-L+1}^{t} \alpha_\tau\, h_\tau
$$

**Context normalisation** across the $d$ hidden units of each stock, with a learned scale $\gamma_i$
and shift $\delta_i$ per stock (this keeps the stock's identity):

$$
\hat c_i = \gamma_i \odot \frac{c_i - \operatorname{mean}(c_i)}{\operatorname{sd}(c_i) + 10^{-6}} + \delta_i
$$

**2 · Multi-level context.** The same kind of attention-LSTM reads the $M$ market features and gives
$c^{\text{mkt}}$; it is added to every stock with weight $\beta$ (`market_weight`, 0.1):

$$
h_i = \hat c_i + \beta\, c^{\text{mkt}}
$$

**3 · Data-axis attention** across stocks, then a residual MLP:

$$
\tilde h_i = \operatorname{MHA}(h, h, h)_i, \qquad
h'_i = \tanh\Big(h_i + \operatorname{MLP}\big(h_i + \tilde h_i\big)\Big), \qquad
s_{i,t} = w^\top \operatorname{dropout}(h'_i) + b
$$

with $\operatorname{MLP}(v) = W_2 \operatorname{ReLU}(W_1 v + b_1) + b_2$ (4× wider in the middle). The
Model Insights page shows the $N\times N$ attention and the average $\alpha_\tau$.

## Differences from the paper

* The paper classifies up/down movements; here it regresses the standardised
  next-day return, like every other model in the repo.
* The paper uses a market index (e.g. S&P 500); here the equal-weighted average of
  the universe plus volatility features serves as the market series.

## What to look at in the dashboard

* **Model Insights → Attention between stocks**: the N × N data-axis attention.
* **Model Insights → Attention over time**: the average α over the lookback days.

## Hyper-parameters

`hidden_size` (64), `n_heads` (4), `dropout` (0.1), `market_weight` $\beta$ (0.1).

## References

* Yoo, J. et al. (2021). DTML, KDD 2021 (above). A third-party Keras implementation: <https://github.com/narijeong/multivariate-stock-prediction>
* Qin, Y. et al. (2017). *A Dual-Stage Attention-Based Recurrent Neural Network for Time Series Prediction.* IJCAI 2017. arXiv:1704.02971.
