# All models at a glance

Every model answers the same question: on day $t$, give each stock $i$ a score $s_{i,t}$ so that
stocks with a higher score tend to have a higher return from the close of $t$ to the close of $t+1$.
How scores become ranks, blends and expected returns is in
[Scores, ranks and blends](../scores.md).

## The 18 models

| Model | Family | Looks across stocks? | Trained? | Score | Also a distribution? | Document |
|---|---|---|---|---|---|---|
| `random` | baseline | no | no | random number | no | [Baselines](baselines.md) |
| `historical_mean` | baseline | no | average only | mean training return | no | [Baselines](baselines.md) |
| `momentum` | baseline | no | no | 20-day return | no | [Baselines](baselines.md) |
| `reversal` | baseline | no | no | minus 5-day return | no | [Baselines](baselines.md) |
| `lightgbm` | boosted trees | only via standardised features | yes | predicted return | no | [LightGBM](lightgbm.md) |
| `lstm` | recurrent net | no | yes | network output | no | [LSTM and GRU](lstm_gru.md) |
| `gru` | recurrent net | no | yes | network output | no | [LSTM and GRU](lstm_gru.md) |
| `itransformer` | Transformer | yes: attention | yes | network output | no | [iTransformer](itransformer.md) |
| `dtml` | attention-LSTM + Transformer | yes: attention + market context | yes | network output | no | [DTML](dtml.md) |
| `master` | Transformer | yes: over time and stocks, market gate | yes | network output | no | [MASTER](master.md) |
| `cross_attention` | GRU + Transformer | yes: attention | yes | network output | no | [Cross-stock attention](cross_attention.md) |
| `cross_attention_off` | GRU (ablation) | no | yes | network output | no | [Cross-stock attention](cross_attention.md) |
| `gru_t` | distributional net | no (sees the market) | yes, likelihood | forecast mean | Student-t | [Student-t GRU](gru_t.md) |
| `factorvae` | factor model (VAE) | yes: factors + attention | yes, likelihood + KL | forecast mean | normal, with factor covariance | [FactorVAE](factorvae.md) |
| `ewma_vol` | volatility | no | no (fits tail only) | $-\sigma$ | Student-t | [Volatility models](volatility.md) |
| `garch` | volatility | no | per stock | $-\sigma$ | Student-t | [Volatility models](volatility.md) |
| `chronos` | foundation model | no | no (zero-shot) | forecast return | normal (from quantiles) | [Pretrained models](pretrained.md) |
| `kronos` | foundation model | no | no (zero-shot) | forecast return | no | [Pretrained models](pretrained.md) |

## Inputs

| | Stock features $X \in \mathbb R^{N\times L\times 9}$ | Market features $M \in \mathbb R^{L \times 7}$ | Prices |
|---|---|---|---|
| baselines | one feature on day $t$ | | |
| `lightgbm` | 5 lags of the 9 features | | |
| `lstm`, `gru`, `cross_attention(_off)`, `itransformer` | ✓ | | |
| `dtml`, `master`, `gru_t` | ✓ | ✓ | |
| `factorvae` | ✓ | | |
| `ewma_vol`, `garch` | | | daily returns |
| `chronos` | | | close prices |
| `kronos` | | | open, high, low, close, volume |

## How the families relate

$$
\underbrace{\text{per-stock models}}_{\text{lstm, gru, lightgbm}}
\;\xrightarrow{\;+\,\text{identity } e_i\;}\;
\texttt{cross\_attention\_off}
\;\xrightarrow{\;+\,\text{attention across stocks}\;}\;
\texttt{cross\_attention}
$$

Each arrow adds one ingredient, so the gain of each step can be measured in the same run.
iTransformer, DTML and MASTER are published variants of the last step with different encoders
(a linear map, an attention-LSTM with market context, attention over time with a market gate).
`gru_t` and `factorvae` replace the single score by a whole return distribution, which the
**probabilistic** optimiser uses for risk; `ewma_vol` and `garch` are their classical benchmarks.

## Setting the hyper-parameters

Use the **Models** page of the dashboard: every model's settings with explanations, defaults
and ranges, presets, checks, and per-model training settings (for example a smaller
`batch_size` only for MASTER). Settings added in 0.4.0:

| Setting | Models | What it does |
|---|---|---|
| `ff_mult` | itransformer, master, cross_attention | width of the feed-forward layer in each attention block, as a multiple of the model width (default 2) |
| `encoder_layers` | cross_attention(_off) | GRU layers in the per-stock encoder |
| `num_layers` | gru_t, factorvae | stacked GRU layers |
| `lr_decay_factor`, `lr_decay_patience` | all neural networks | the learning rate is multiplied by the factor after this many epochs without a better validation score (before: fixed at 0.5 and 2) |
| `num_leaves`, `max_depth`, `min_data_in_leaf`, `feature_fraction`, `bagging_fraction`, `lambda_l1`, `lambda_l2`, `min_gain_to_split`, `learning_rate`, `objective` | lightgbm | the tree settings (these were accepted before, now they are listed and explained) |

With more than one layer, a GRU also applies `dropout` between its layers.

Tune on the validation period only, and change few settings at a time: with daily returns, a
setting that wins on validation by a small margin has usually just fitted the noise.

## Which to run first

* **Always**: `random` and `reversal` in the same run. Below `random`'s confidence band a model has
  shown nothing; below `reversal` it has probably only re-learned reversal.
* **Strong and cheap**: `lightgbm`.
* **Cross-stock effects**: `cross_attention` with `cross_attention_off` as the control.
* **Risk** for the probabilistic optimiser: `garch` (classical) and `gru_t` or `factorvae`.
* **Slow** on a CPU: `master` (memory grows with $N L^2 + L N^2$), `kronos`, `chronos`. Limit their
  `max_days` or the number of stocks.
