# Volatility models: EWMA and GARCH

Code: `src/stockml/models/volatility.py` · names: `ewma_vol`, `garch`

These two models do not try to predict the *direction* of tomorrow's return. They
predict its **spread**: a full distribution (Student-t) for every stock and day.
They are the classical benchmarks for the probabilistic networks (`gru_t`, `factorvae`):
a network that cannot beat GARCH on the negative log-likelihood has learned nothing
useful about risk.

## EWMA (RiskMetrics, 1996)

```
σ²_t = λ · σ²_{t-1} + (1 − λ) · r²_{t-1}        λ = 0.94 (J.P. Morgan's daily value)
```

* One line, no fitting: yesterday's variance, nudged towards yesterday's squared return.
* Tails: returns divided by σ are fitted with a Student-t on the training period
  (`fit_student_df`), so the 1% VaR is not as optimistic as a normal distribution's.

## GARCH(1,1) with Student-t shocks (Bollerslev, 1986)

```
σ²_t = ω + α · r²_{t-1} + β · σ²_{t-1}
```

* Unlike EWMA, the variance reverts to a long-run level ω / (1 − α − β).
* Fitted **per stock** on the training period with the `arch` package (maximum
  likelihood); the parameters are then frozen and the filter is run forward through
  validation and test, so there is no look-ahead.
* Stocks with fewer than 250 training days, or whose fit fails, fall back to EWMA.
* The fitted parameters per stock are saved to `runs/<exp>/garch/fitted.json`.

## What they score

The ranking metrics (rank IC, backtest) need a score. Both models use **−σ**: low
predicted volatility = high score. This is the *low-volatility anomaly* (Ang et al.,
2006; Frazzini & Pedersen, 2014): low-risk stocks have historically earned about as
much as high-risk ones. Do not expect a large IC; the point of these models is the
distribution, scored on the **Distributions** page.

## References

* J.P. Morgan/Reuters (1996). *RiskMetrics – Technical Document*, 4th ed.
* Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *J. Econometrics* 31.
* Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices
  and rates of return (GARCH-t). *Rev. Economics and Statistics* 69.
* Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The cross-section of volatility and expected
  returns. *J. Finance* 61.
* Frazzini, A., Pedersen, L. (2014). Betting against beta. *J. Financial Economics* 111.
