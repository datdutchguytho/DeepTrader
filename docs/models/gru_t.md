# Student-t GRU (DeepAR-style)

Code: `src/stockml/models/distributional.py` · name: `gru_t`

## Idea

An ordinary network outputs one number per stock. This one outputs the three
parameters of a **Student-t distribution** for tomorrow's return, and is trained to
make the actual return as likely as possible (maximum likelihood), like Amazon's
DeepAR (Salinas et al., 2020).

```
for every stock (same weights):
  20 days × features ─┐
                      ├─► GRU ─► h ─► Linear ─► loc            (expected return, small)
  20 days × market ───┘              ─► softplus ─► scale      (spread)
                                     ─► 2.5 + softplus ─► df   (tail thickness)
```

* **Units.** The network works in "volatility units": the target is the next-day return
  divided by the stock's 20-day volatility. That keeps the outputs near 1 for every
  stock; `distribution()` multiplies back to return units.
* **Loss.** `predictive_nll`: the negative log-likelihood of the Student-t. A wide
  prediction is not penalised much when it misses, but it is penalised on every day for
  being wide, so the network has to learn *when* to be confident.
* **Tails.** `df` is learned per stock and day, with a floor of 2.5 so the variance exists.
  Low df = fat tails (more crash risk than a normal distribution).
* **Score.** The ranking score is `loc`, so rank IC and backtests still work.
* Validation and early stopping use the NLL, not the rank IC.

## The maths

**Inputs.** For each stock, its features and the market features of the same days go through one
GRU: $h_i = \operatorname{dropout}\big(\operatorname{GRU}([x_{i,\tau}; m_\tau]_{\tau=t-L+1}^{t})\big)$.

**Three heads** give a Student-t distribution in volatility units:

$$
\mu_i = 0.1\,(w_\mu^\top h_i + b_\mu), \qquad
s_i = \operatorname{softplus}(w_s^\top h_i + b_s) + 10^{-3}, \qquad
\nu_i = 2.5 + \operatorname{softplus}(w_\nu^\top h_i + b_\nu)
$$

with $\operatorname{softplus}(x) = \ln(1 + e^x)$. The 0.1 keeps the mean forecast small, as daily means are;
$\nu > 2.5$ keeps the variance finite.

**Loss**: the negative log-likelihood of the realised return $y_i = r_{i,t+1}/\hat\sigma_{i,t}$ (clipped at $\pm 20$):

$$
-\log p(y_i) = -\log\Gamma\!\Big(\frac{\nu_i+1}{2}\Big) + \log\Gamma\!\Big(\frac{\nu_i}{2}\Big)
+ \frac12\log(\nu_i \pi) + \log s_i
+ \frac{\nu_i+1}{2}\log\!\Big(1 + \frac{1}{\nu_i}\Big(\frac{y_i - \mu_i}{s_i}\Big)^2\Big)
$$

averaged over all stocks and days. The $\log s_i$ term punishes being wide on every day; the last
term punishes misses, less so when the tails are fat (small $\nu$).

**Back to returns.** Location and scale are multiplied by $\hat\sigma_{i,t}$; the standard deviation is

$$
\operatorname{sd}(r_{i,t+1}) = \hat\sigma_{i,t}\, s_i \sqrt{\frac{\nu_i}{\nu_i - 2}}
$$

The ranking score is $\hat\sigma_{i,t}\,\mu_i$.

## Compared with MC dropout

MC dropout (`training.mc_dropout_samples` in the config) gives *model* uncertainty:
how much the network's opinion changes when parts of it are switched off. The Student-t
head gives *data* uncertainty: how noisy tomorrow's return is, even for a perfect model.
For risk (VaR, position sizing) the second is what you need; the first is a confidence
for the score and is used by the portfolio's `confidence` option.

## References

* Salinas, D., Flunkert, V., Gasthaus, J., Januschowski, T. (2020). DeepAR: probabilistic
  forecasting with autoregressive recurrent networks. *Int. J. Forecasting* 36.
* Gal, Y., Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.
* Gneiting, T., Raftery, A. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102.
