# Evaluation: how the models are scored

## Ranking metrics (`src/stockml/evaluation/metrics.py`)

All metrics are computed **per day across stocks**, then averaged over days.

| Metric | Definition | How to read it |
|---|---|---|
| **IC** | Pearson correlation of scores and next-day returns | sensitive to outliers |
| **Rank IC** | Spearman (rank) correlation | the main metric; 0.02–0.06 is good on real daily data |
| **ICIR** | mean(IC) / std(IC) | consistency; like a daily Sharpe ratio of the signal |
| **t-stat** | mean / std × √days | > 2 ≈ "unlikely to be luck" for *one* pre-planned test |
| **Hit rate** | P(score above median ⇔ return above median) | 0.50 = coin flip |
| **IC per stock** | correlation over time, per stock | noisy; shows where a model works |

Why ranking and not accuracy or MSE? A model can have almost the same MSE as
predicting zero and still rank stocks usefully. Daily returns are mostly noise, so
the MSE of even a good model barely moves (look at the loss curves: validation loss
stays close to 1.0, which is the variance of a standardised target).

## Backtest (`src/stockml/evaluation/backtest.py`)

* **Long-short**: each day, long the top `top_frac` of stocks by score and short the
  bottom `top_frac`, equal weights, 50% gross on each side. This isolates ranking skill
  from the market direction.
* **Long-only**: buy the top `top_frac`, compared with the equal-weight market.
* **Costs**: `cost_bps` per unit of turnover (one-way). A daily-rebalanced strategy
  often turns over 50–150% per day, so 5 bps can wipe out a weak signal. The
  "gross vs net" chart on the Results page shows this.
* **Quantile returns**: stocks are split into Q groups by score each day. A useful
  model shows monotonically rising returns from Q1 to QQ.

Reported per strategy: annualised return and volatility, Sharpe ratio, maximum
drawdown, Calmar ratio, share of winning days.

## A protocol that avoids fooling yourself

1. **Fix the split dates in advance** (see `configs/us_stocks.yaml`) and leave an embargo.
2. **Tune on validation only.** The dashboard shows validation results too (sidebar).
3. **Compare against baselines in the same run**: `random` shows what luck looks like
   for your data size; `reversal` shows what a one-line rule achieves.
4. **Check the validation-vs-test scatter.** Models far below the diagonal over-fit.
5. **Check stability**: rolling rank IC, monthly heatmap, cumulative IC.
6. **Ablate.** For cross-stock models, run `cross_attention` and `cross_attention_off`
   (identical except for the attention). The difference is the value of looking
   across stocks.
7. **Repeat with different seeds** (`train.seed`) before trusting small differences:
   neural networks on noisy data vary noticeably between seeds.
8. **Be careful with t-stats after many trials.** Harvey, Liu & Zhu (2016) argue that
   after decades of factor mining a new signal should clear t > 3.

## References

* Grinold, R. & Kahn, R. (2000). *Active Portfolio Management* (2nd ed.). McGraw-Hill. (IC and the "fundamental law of active management".)
* Harvey, C., Liu, Y. & Zhu, H. (2016). *… and the Cross-Section of Expected Returns.* Review of Financial Studies 29(1).
* Bailey, D. & López de Prado, M. (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio Management 40(5).
* Qlib benchmark metric definitions: <https://github.com/microsoft/qlib/tree/main/examples/benchmarks>
