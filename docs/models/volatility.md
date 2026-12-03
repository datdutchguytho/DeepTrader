# Volatility models: EWMA and GARCH

Code: `src/stockml/models/volatility.py` · names: `ewma_vol`, `garch`

These two models do not try to predict the *direction* of tomorrow's return. They
predict its **spread**: a full distribution (Student-t) for every stock and day.
They are the classical benchmarks for the probabilistic networks (`gru_t`, `factorvae`):
a network that cannot beat GARCH on the negative log-likelihood has learned nothing
useful about risk.

## EWMA (RiskMetrics, 1996)

$\sigma^2_t = \lambda\,\sigma^2_{t-1} + (1-\lambda)\, r^2_{t-1}$ with $\lambda = 0.94$ (J.P. Morgan's daily value).

* One line, no fitting: yesterday's variance, nudged towards yesterday's squared return.
* Tails: returns divided by σ are fitted with a Student-t on the training period
  (`fit_student_df`), so the 1% VaR is not as optimistic as a normal distribution's.

## GARCH(1,1) with Student-t shocks (Bollerslev, 1986)

$\sigma^2_t = \omega + \alpha\, \varepsilon^2_{t-1} + \beta\, \sigma^2_{t-1}$, with $\varepsilon$ the return minus its mean.

* Unlike EWMA, the variance reverts to a long-run level $\omega / (1 - \alpha - \beta)$.
* Fitted **per stock** on the training period with the `arch` package (maximum
  likelihood); the parameters are then frozen and the filter is run forward through
  validation and test, so there is no look-ahead.
* Stocks with fewer than 250 training days, or whose fit fails, fall back to EWMA.
* The fitted parameters per stock are saved to `runs/<exp>/garch/fitted.json`.

## What they score

The ranking metrics (rank IC, backtest) need a score. Both models use $-\sigma$: low
predicted volatility = high score. This is the *low-volatility anomaly* (Ang et al.,
2006; Frazzini & Pedersen, 2014): low-risk stocks have historically earned about as
much as high-risk ones. Do not expect a large IC; the point of these models is the
distribution, scored on the **Distributions** page.

## The maths

Let $r_{i,t}$ be the return from $t-1$ to $t$ and $\sigma^2_{i,t}$ the variance **forecast for the
return from $t$ to $t+1$**, known at the close of $t$.

**EWMA** (RiskMetrics), started at the training-period variance:

$$
\sigma^2_{i,t} = \lambda\, \sigma^2_{i,t-1} + (1-\lambda)\, r_{i,t}^2, \qquad \lambda = 0.94
$$

A day without a price keeps the previous forecast. The weights of past squared returns decay like
$(1-\lambda)\lambda^k$: half-life $\ln 2 / -\ln\lambda \approx 11$ days.

**GARCH(1,1)-t** per stock, fitted by maximum likelihood on the training period (returns in percent):

$$
r_{i,t} = \mu_i + \varepsilon_{i,t}, \qquad
\sigma^2_{i,t} = \omega_i + \alpha_i\, \varepsilon_{i,t}^2 + \beta_i\, \sigma^2_{i,t-1}, \qquad
\varepsilon_{i,t+1} = \sigma_{i,t}\, \eta_{i,t+1}, \quad \eta \sim t_{\nu_i}\text{ (unit variance)}
$$

with $\omega_i > 0$, $\alpha_i, \beta_i \ge 0$ and $\alpha_i + \beta_i < 1$, so the variance reverts to
$\bar\sigma^2_i = \omega_i / (1 - \alpha_i - \beta_i)$. A missing day uses the expected value
$\mathbb E[\varepsilon^2] = \sigma^2$: $\sigma^2_{i,t} = \omega_i + (\alpha_i + \beta_i)\sigma^2_{i,t-1}$.
Stocks with fewer than 250 training days, or a fit that breaks these conditions, keep EWMA.

**Tails.** For EWMA, one tail parameter $\nu$ for all stocks maximises the Student-t likelihood of the
training returns divided by their forecast volatility; GARCH has its own $\nu_i$ per stock. A Student-t
with standard deviation $\sigma$ has scale $\sigma\sqrt{(\nu-2)/\nu}$.

**Forecast and score.**

$$
r_{i,t+1} \sim \mu_i + \sigma_{i,t}\sqrt{\tfrac{\nu-2}{\nu}}\; t_\nu, \qquad
s_{i,t} = -\sigma_{i,t}
$$

(EWMA: $\mu_i = 0$; $\sigma_{i,t} \ge 0.1\%$ a day.)

## References

* J.P. Morgan/Reuters (1996). *RiskMetrics – Technical Document*, 4th ed.
* Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *J. Econometrics* 31.
* Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices
  and rates of return (GARCH-t). *Rev. Economics and Statistics* 69.
* Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The cross-section of volatility and expected
  returns. *J. Finance* 61.
* Frazzini, A., Pedersen, L. (2014). Betting against beta. *J. Financial Economics* 111.
