# Baselines

Code: `src/stockml/models/baselines.py`

A model is only interesting if it beats simple rules **on the same data, in the same
run**. Four baselines are included; all need no training (except `historical_mean`,
which computes one average per stock).

| Name | Score for stock i on day t | Why it is here |
|---|---|---|
| `random` | random number | Shows what pure luck looks like for your number of days and stocks. Any model whose confidence interval overlaps `random`'s has shown nothing. |
| `historical_mean` | average daily return of stock i over the training period | The cross-sectional version of the "historical average" benchmark that market-timing models famously fail to beat (Goyal & Welch, 2008). |
| `momentum` | `ret_20` (return over the last 20 days) | Winners keep winning (Jegadeesh & Titman, 1993). Classic momentum uses 12-month returns skipping the last month; at a 1-day horizon short-term momentum is usually *negative*, which is why it often loses here. |
| `reversal` | `−ret_5` (minus the 5-day return) | Short-term losers bounce back (Jegadeesh, 1990; Lehmann, 1990). Fischer & Krauss (2018) found that much of their LSTM's profit was explained by this one rule. If a deep model does not beat `reversal`, it has probably just re-learned it. |

## Reading the results

* On the **synthetic** market, `reversal` captures the planted reversal effect; only
  models that look across stocks can capture the planted lead–lag effect on top.
* On **real** data, `reversal` often has a positive rank IC before costs but turns
  over a lot, so costs eat much of it. Compare "gross vs net" on the Results page.

## References

* Jegadeesh, N. (1990). *Evidence of Predictable Behavior of Security Returns.* Journal of Finance 45(3).
* Lehmann, B. (1990). *Fads, Martingales, and Market Efficiency.* Quarterly Journal of Economics 105(1).
* Jegadeesh, N. & Titman, S. (1993). *Returns to Buying Winners and Selling Losers.* Journal of Finance 48(1).
* Goyal, A. & Welch, I. (2008). *A Comprehensive Look at the Empirical Performance of Equity Premium Prediction.* Review of Financial Studies 21(4).
* Fischer, T. & Krauss, C. (2018). *Deep learning with long short-term memory networks for financial market predictions.* European Journal of Operational Research 270(2). <https://econpapers.repec.org/RePEc:eee:ejores:v:270:y:2018:i:2:p:654-669>
