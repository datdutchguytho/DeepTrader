# iTransformer

Code: `src/stockml/models/itransformer.py` · name: `itransformer`

Liu, Y. et al. (2024). *iTransformer: Inverted Transformers Are Effective for Time
Series Forecasting.* ICLR 2024. arXiv:2310.06625 · <https://github.com/thuml/iTransformer>

## The idea: invert the Transformer

A standard Transformer for time series makes one **token per time step** (all
variables on day t) and lets time steps attend to each other. The iTransformer
paper argues this is a poor fit: a single time step carries little information, and
mixing unrelated variables into one token blurs them. It therefore **inverts** the roles:

* one **token per variable** (here: per stock), embedding that variable's whole history;
* self-attention runs **across variables**, so it learns which series inform which;
* the feed-forward network works on each token separately and models its own dynamics.

## Architecture in this repo

```
stock i: window (L days × F features) ──flatten──► Linear ──► token_i (d_model)
                                                             + stock embedding_i (optional)
[token_1, ..., token_N] ──► K × [LayerNorm → multi-head attention across stocks → + ]
                                [LayerNorm → feed-forward                       → + ]
                       ──► LayerNorm ──► Linear ──► score_i
```

* Missing stocks are masked out of the attention (`padding_mask`).
* **Stock embedding**: the original model is permutation-equivariant (it does not
  know which variable a token is). For stocks, identity matters ("AAPL leads its
  suppliers"), so a learned embedding per stock is added by default
  (`use_stock_embedding: false` gives the original behaviour).

## The maths

**Inverted tokens.** Stock $i$'s whole window $X_i \in \mathbb R^{L\times F}$ is flattened into one
vector and projected to a token, plus an optional identity embedding $e_i$:

$$
h^{(0)}_i = \operatorname{dropout}\big(W_{\text{emb}} \operatorname{vec}(X_i) + b_{\text{emb}}\big) + e_i,
\qquad W_{\text{emb}} \in \mathbb R^{d \times LF}
$$

**Attention across stocks.** $K$ (`n_layers`) pre-norm Transformer blocks over the $N$ tokens,
exactly as in [Cross-stock attention](cross_attention.md):

$$
A = \operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_a}}\Big) \in \mathbb R^{N\times N}, \qquad
H' = H + \operatorname{MHA}(\operatorname{LN} H), \qquad H'' = H' + \operatorname{FFN}(\operatorname{LN} H')
$$

**Score**: $s_{i,t} = w^\top \operatorname{LN}\big(h^{(K)}_i\big) + b$.

The difference with `cross_attention` is the first step: a linear map of the raw window instead of
a GRU. It has $L \cdot F \cdot d$ weights ($20 \times 9 \times 64 = 11{,}520$ by default), which is why it
can over-fit quickly; the original model has no $e_i$ (`use_stock_embedding: false`).

## Why it fits the problem

The attention matrix is directly a learned "which stock is informative for which"
map, which is the question behind the cross-stock idea. In the 2026 TSFM benchmark
by Noguer i Alonso & Pereira Franklin, a supervised iTransformer was the one locally
trained baseline that beat the pretrained foundation models on some assets.

## Caveats

* The flattening layer has $L \times F \times d$ weights, which is a lot for noisy data.
  On the synthetic market iTransformer over-fits quickly (training loss falls while
  validation loss rises); early stopping keeps the best epoch. Use small `d_model`,
  1 layer, and more dropout on real data.
* With $N$ stocks the attention costs $O(N^2)$ per day: fine for hundreds of stocks.

## Hyper-parameters

`d_model` (64), `n_heads` (4), `n_layers` (2), `dropout` (0.1), `use_stock_embedding` (true).

## References

* Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L. & Long, M. (2024). *iTransformer.* ICLR 2024. arXiv:2310.06625.
* Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS 2017. arXiv:1706.03762.
* Noguer i Alonso, M. & Pereira Franklin, R. (2026). *Pretrained Time-Series Foundation Models for Financial Return Forecasting.* arXiv:2606.27100.
