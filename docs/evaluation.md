# Evaluation: how the models are scored

## Ranking metrics (`src/stockml/evaluation/metrics.py`)

All metrics are computed **per day across stocks**, then averaged over the $T$ days of a period.
With $s_{i,t}$ the score and $r_{i,t+1}$ the next-day return:

| Metric | Definition | How to read it |
|---|---|---|
| **IC** | $IC_t = \rho\big(s_{\cdot,t}, r_{\cdot,t+1}\big)$, Pearson | sensitive to outliers |
| **Rank IC** | $\rho\big(\operatorname{rank} s_{\cdot,t}, \operatorname{rank} r_{\cdot,t+1}\big)$, Spearman | the main metric; 0.02–0.06 is good on real daily data |
| **ICIR** | $\overline{IC} / \operatorname{sd}(IC_t)$ | consistency; like a daily Sharpe ratio of the signal |
| **t-stat** | $\overline{IC} / \operatorname{sd}(IC_t) \cdot \sqrt{T}$ | $> 2$ ≈ "unlikely to be luck" for *one* pre-planned test |
| **Hit rate** | share of stocks with $s > \operatorname{med}(s) \Leftrightarrow r > \operatorname{med}(r)$ | 0.50 = coin flip |
| **IC per stock** | $\rho\big(s_{i,\cdot}, r_{i,\cdot+1}\big)$ over time, per stock | noisy; shows where a model works |

The full definitions, with formulas, are in [Scores, ranks and blends](scores.md).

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

### What the costs are, exactly

* **Turnover** on day $t$: $\sum_i \lvert w_{i,t} - w_{i,t-1}\rvert$, the share of the portfolio
  bought plus the share sold. Replacing the whole long book costs 2 (sell 100%, buy 100%).
* **Cost** on day $t$: $\text{turnover}_t \times \texttt{cost\_bps} / 10^4$, subtracted from that day's return.
  With 5 bps and a turnover of 1.0 per day that is 0.05% a day, about 12.6% a year.
* `cost_bps` stands for the half spread plus commission paid on each trade. Typical
  values: 1–5 bps for mega caps, 10–30 for small caps. Not modelled: market impact
  (large orders move the price), borrow fees for shorts, taxes.
* The ranking backtest uses $w_{t-1}$ = yesterday's *target* weights (no drift); the
  Strategy Backtest page lets weights drift with prices and charges the trade needed
  to get back to the target.
* **Gross** results ignore costs, **net** results include them. The gap between them is
  usually larger than the differences between models.

Reported per strategy: annualised return and volatility, Sharpe ratio, maximum
drawdown, Calmar ratio, share of winning days.

## Distribution metrics (`src/stockml/evaluation/probabilistic.py`)

Models that predict a whole distribution (`ewma_vol`, `garch`, `gru_t`, `factorvae`,
`chronos`) are also scored on how well that distribution matches what happened. These
scores are shown on the **Distributions** page.

With $F_{i,t}$ the forecast CDF, $f_{i,t}$ its density and $y = r_{i,t+1}$ what happened:

$$
\text{NLL} = -\log f_{i,t}(y), \qquad
\text{CRPS} = \int_{-\infty}^{\infty} \big(F_{i,t}(x) - \mathbf 1[x \ge y]\big)^2 dx, \qquad
\text{PIT} = F_{i,t}(y)
$$

For a normal forecast $\mathcal N(\mu, \sigma^2)$, with $z = (y-\mu)/\sigma$, $\varphi$ and $\Phi$ the standard
normal density and CDF, the CRPS has a closed form (Gneiting & Raftery, 2007); the Student-t has one too:

$$
\text{CRPS} = \sigma\Big(z\,\big(2\Phi(z) - 1\big) + 2\varphi(z) - \tfrac{1}{\sqrt\pi}\Big)
$$

A forecast is **calibrated** when the PIT values are uniform on $[0, 1]$: then a central interval of
level $c$ ($\lvert \text{PIT} - 0.5\rvert \le c/2$) contains the return a share $c$ of the time, and the
return falls below the predicted 5% quantile ($\text{PIT} < 0.05$) on 5% of days.

| Metric | Definition | How to read it |
|---|---|---|
| **NLL** | −log p(actual return), averaged | lower is better; a *proper* score: honesty is optimal |
| **CRPS** | distance between the predicted CDF and the actual return (closed form for normal / Student-t) | lower is better; in return units, less sensitive to the tails than NLL |
| **Coverage** | share of returns inside the 50/80/90/98% central interval | should equal the level; below = too confident |
| **PIT** | predicted CDF at the actual return | histogram should be flat; ∪-shape = too narrow, ∩-shape = too wide |
| **VaR 5% / 1% exceedances** | share of days with a return below the predicted 5% / 1% quantile | should be 5% / 1% (Kupiec, 1995) |
| **Volatility rank IC** | rank correlation of predicted std and $\lvert r \rvert$ across stocks | does the model know *which* stocks will move most? |

A model can rank returns badly and still forecast risk well (GARCH), and the reverse.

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
   after decades of factor mining a new signal should clear $t > 3$.

## References

* Gneiting, T., Raftery, A. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102.
* Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *J. Derivatives* 3.

* Grinold, R. & Kahn, R. (2000). *Active Portfolio Management* (2nd ed.). McGraw-Hill. (IC and the "fundamental law of active management".)
* Harvey, C., Liu, Y. & Zhu, H. (2016). *… and the Cross-Section of Expected Returns.* Review of Financial Studies 29(1).
* Bailey, D. & López de Prado, M. (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio Management 40(5).
* Qlib benchmark metric definitions: <https://github.com/microsoft/qlib/tree/main/examples/benchmarks>
