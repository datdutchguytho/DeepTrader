# FactorVAE

Code: `src/stockml/models/factorvae.py` · name: `factorvae`

Duan, Wang, Xiong, Liu, Huang & Li (AAAI 2022): *FactorVAE: A probabilistic dynamic
factor model based on variational autoencoder for predicting cross-sectional stock returns.*

## Idea

Stock returns are mostly explained by a few shared **factors** (the market, sectors,
value, momentum ...). FactorVAE learns these factors and their distribution:

```
r_i = α_i + β_i · z + ε_i       z ~ N(μ_z, σ_z²)  (K latent factors)
```

```
20 days × features ─► GRU per stock ─► e_i ─┬─► decoder: α_i (mean, std), β_i (K loadings)
                                            │
     training only:  tomorrow's returns r ──┼─► posterior encoder: e + r ─► portfolios ─► z | r
                                            │
     at prediction:                         └─► prior: K attention heads over stocks ─► z (no r!)
```

* **Posterior (teacher).** During training an encoder that *sees tomorrow's returns*
  builds `n_portfolios` learned portfolios and infers which factor values explain them.
* **Prior (student).** A predictor that only sees the past learns to forecast the same
  factor distribution, using one attention head per factor over all stocks.
* **Loss.** Likelihood of the returns under the posterior factors + KL(posterior ‖ prior),
  divided by the number of stocks (`kl_weight` scales it).
* **Prediction.** Only the prior is used, so tomorrow's returns are never needed
  (`tests/test_pipeline.py` checks this).

## Output

The predicted return distribution is normal with

```
mean     = α + β · μ_z
variance = β² σ_z²  (shared factor risk)  +  σ_α²  (stock-specific risk)
```

and the model also saves the two risk parts separately (`test_risk_extras.npz`). The
portfolio optimiser can use them directly as its risk model (`risk_model: factorvae`), so
correlations between stocks come from the learned factors.

## Differences from the paper

* Same 20-day GRU feature extractor as the other networks, in volatility units.
* The paper evaluates on Chinese A-shares with Alpha158 features; here it is your data
  with the shared feature set.
* No separate "prior loss" weight schedule; `kl_weight` is constant.

## References

* Duan, Y. et al. (2022). FactorVAE. *AAAI* 36. Code: github.com/ytliu74/FactorVAE (unofficial).
* Kingma, D., Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
* Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: IPCA. *J. Financial Economics* 134.
