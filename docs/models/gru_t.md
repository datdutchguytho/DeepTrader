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
