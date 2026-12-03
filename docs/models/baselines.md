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

## The maths

With $\tilde x$ the cross-sectionally standardised features (see
[Scores, ranks and blends](../scores.md)), the scores are:

$$
\begin{aligned}
s^{\text{random}}_{i,t} &\sim \mathcal N(0, 1) \\
s^{\text{historical\_mean}}_{i,t} &= \frac{1}{\lvert\mathcal D_{\text{train}}(i)\rvert}\sum_{u \in \mathcal D_{\text{train}}(i)} r_{i,u+1} \\
s^{\text{momentum}}_{i,t} &= \tilde x^{\,\text{ret}_{20}}_{i,t}, \qquad \text{ret}_{20} = \ln P_{i,t} - \ln P_{i,t-20} \\
s^{\text{reversal}}_{i,t} &= -\,\tilde x^{\,\text{ret}_{5}}_{i,t}, \qquad \text{ret}_{5} = \ln P_{i,t} - \ln P_{i,t-5}
\end{aligned}
$$

$\mathcal D_{\text{train}}(i)$ are the training days on which stock $i$ has a price. Nothing else is
fitted. `random`'s rank IC has mean 0 and standard deviation $\approx 1/\sqrt{N}$ per day, so its
confidence interval shows how big a "lucky" IC can be for your number of stocks and days.
A slower momentum: `momentum: {feature: ret_60}`.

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
