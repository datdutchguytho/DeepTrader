# LSTM and GRU (recurrent networks)

Code: `src/stockml/models/rnn.py` · names: `lstm`, `gru`

## Architecture

```
for every stock separately (same weights for all stocks):

  day t-L+1   day t-L+2   ...   day t
  features ─► [cell] ─► [cell] ─► ... ─► [cell] ─► hidden state h_t ─► dropout ─► Linear ─► score
                 memory is passed from day to day
```

* An **LSTM** cell keeps a memory vector and three gates (input, forget, output)
  that decide what to write, keep and read at each step (Hochreiter & Schmidhuber, 1997).
* A **GRU** merges these into two gates (update, reset): fewer parameters, often
  equally good on short sequences (Cho et al., 2014).
* Shapes: input `(B, N, L, F)` is reshaped to `(B·N, L, F)`, so every stock-day is a
  training sample; the hidden state after the last day is mapped to a score.

## The reference study: Fischer & Krauss (2018)

| | Fischer & Krauss | This repo |
|---|---|---|
| universe | S&P 500 constituents, 1992–2015 | your choice |
| input | 240 standardised daily returns (1 feature) | 9 features × L days (default 20) |
| network | 1 LSTM layer, 25 units, dropout | 1 layer, 64 units (configurable) |
| target | "beats tomorrow's median stock" (classification) | standardised next-day return (regression) |
| training | rolling windows: 750 days train, 250 days trade | one chronological split |

Their headline: 0.46% per day and a Sharpe ratio of 5.8 **before costs**, beating
random forests, a plain deep network and logistic regression. But the outperformance
was clear from 1992 to 2009, and from 2010 onwards excess returns hovered around
zero after costs. The stocks it picked showed high volatility and a short-term
reversal profile, and a simple reversal rule explained part of the returns.

Two lessons built into this repo: compare against `reversal`, and look at rolling
performance over time.

## Why recurrent networks struggle with raw returns

* Daily returns have very little serial correlation, so there is little long-range
  temporal structure for the memory to exploit.
* They see one stock at a time, so they cannot learn cross-stock effects (lead–lag,
  sector spill-overs). On the synthetic market they find reversal but not lead–lag.
* Where they shine: summarising slow-moving *state* series. Chen, Pelger & Zhu use an
  LSTM to compress ~100 macroeconomic series into a few hidden "economic state"
  variables that condition a cross-sectional model. In this repo DTML uses an
  attention-LSTM as its per-stock encoder, and `cross_attention` uses a GRU.

## Hyper-parameters

`hidden_size` (64), `num_layers` (1), `dropout` (0.1), `cell` (`lstm`/`gru`).
On real data, smaller networks (16–32 units) with more dropout usually generalise better.

## References

* Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation 9(8).
* Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* arXiv:1406.1078.
* Fischer, T. & Krauss, C. (2018). *Deep learning with long short-term memory networks for financial market predictions.* EJOR 270(2). <https://econpapers.repec.org/RePEc:eee:ejores:v:270:y:2018:i:2:p:654-669>
* Chen, L., Pelger, M. & Zhu, J. (2024). *Deep Learning in Asset Pricing.* Management Science. arXiv:1904.00745.
