# FactorVAE

Code: `src/stockml/models/factorvae.py` · name: `factorvae`

Duan, Wang, Xiong, Liu, Huang & Li (AAAI 2022): *FactorVAE: A probabilistic dynamic
factor model based on variational autoencoder for predicting cross-sectional stock returns.*

## Idea

Stock returns are mostly explained by a few shared **factors** (the market, sectors,
value, momentum ...). FactorVAE learns these factors and their distribution:

$$
r_i = \alpha_i + \beta_i^\top z + \varepsilon_i, \qquad z \sim \mathcal N(\mu_z, \operatorname{diag}\sigma_z^2) \quad (K \text{ latent factors})
$$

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
* **Loss.** Likelihood of the returns under the posterior factors + $\operatorname{KL}(\text{posterior} \Vert \text{prior})$,
  divided by the number of stocks (`kl_weight` scales it).
* **Prediction.** Only the prior is used, so tomorrow's returns are never needed
  (`tests/test_pipeline.py` checks this).

## Output

The predicted return distribution is normal with

$$
\text{mean} = \mu_\alpha + \beta^\top \mu_z, \qquad
\text{variance} = \underbrace{\textstyle\sum_k \beta_k^2 \sigma_{z,k}^2}_{\text{shared factor risk}} + \underbrace{\sigma_\alpha^2}_{\text{stock-specific risk}}
$$

and the model also saves the two risk parts separately (`test_risk_extras.npz`). The
portfolio optimiser can use them directly as its risk model (`risk_model: factorvae`), so
correlations between stocks come from the learned factors.

## The maths

Everything is in volatility units: $y_i = r_{i,t+1} / \hat\sigma_{i,t}$ (clipped at $\pm 20$).

**Feature extractor.** A GRU reads each stock's window: $e_i = \operatorname{dropout}\big(\operatorname{GRU}(\operatorname{LeakyReLU}(W x_{i,\cdot}))\big) \in \mathbb R^H$.

**Factor decoder.** $K$ factors $z \in \mathbb R^K$ drive all stocks:

$$
y_i = \alpha_i + \beta_i^\top z, \qquad
\alpha_i \sim \mathcal N\big(\mu_{\alpha,i}, \sigma_{\alpha,i}^2\big), \qquad
z \sim \mathcal N\big(\mu_z, \operatorname{diag}\sigma_z^2\big)
$$

with $\mu_{\alpha,i}$, $\sigma_{\alpha,i} = \operatorname{softplus}(\cdot) + 10^{-3}$ and $\beta_i \in \mathbb R^K$ small networks of $e_i$.
Given the factor distribution, each stock's return is normal:

$$
y_i \mid \mu_z, \sigma_z \;\sim\; \mathcal N\Big(\mu_{\alpha,i} + \beta_i^\top \mu_z,\;\; \sigma_{\alpha,i}^2 + \sum_k \beta_{ik}^2 \sigma_{z,k}^2\Big)
$$

**Posterior (training only, sees tomorrow).** $P$ (`n_portfolios`) learned portfolios with
weights $a_{ip} = \operatorname{softmax}_i(W_a e_i)$ earn $\bar y_p = \sum_i a_{ip}\, y_i$; from these
$\mu^{\text{post}}_z = W_\mu \bar y + b$ and $\sigma^{\text{post}}_z = \operatorname{softplus}(W_\sigma \bar y + b) + 10^{-3}$.

**Prior (prediction, no future).** One attention head per factor $k$ over the stocks, with a learned
query $q_k$:

$$
\omega_{ki} = \operatorname{softmax}_i\Big(\frac{q_k^\top W_K e_i}{\sqrt H}\Big), \qquad
v_k = \sum_i \omega_{ki}\, W_V e_i, \qquad
\big(\mu^{\text{prior}}_{z,k},\, \sigma^{\text{prior}}_{z,k}\big) = \text{MLP}(v_k)
$$

**Loss** (per day): the likelihood of the returns under the posterior factors, plus how far the
prior is from the posterior, per stock:

$$
\mathcal L = -\frac{1}{N}\sum_i \log \mathcal N\big(y_i;\, \mu^{\text{post}}_i, \sigma^{\text{post}}_i\big)
\;+\; \frac{\kappa}{N} \sum_k \operatorname{KL}\Big(\mathcal N(\mu^{\text{post}}_{z,k}, \sigma^{\text{post}2}_{z,k}) \,\Big\Vert\, \mathcal N(\mu^{\text{prior}}_{z,k}, \sigma^{\text{prior}2}_{z,k})\Big)
$$

with $\kappa$ = `kl_weight` and, for normals,
$\operatorname{KL}(\mathcal N_1 \Vert \mathcal N_2) = \ln\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1-\mu_2)^2}{2\sigma_2^2} - \frac12$.

**Prediction** uses the prior. Back in return units (times $\hat\sigma_i$):

$$
\text{score}_i = \hat\sigma_i\big(\mu_{\alpha,i} + \beta_i^\top \mu^{\text{prior}}_z\big), \qquad
B_{ik} = \hat\sigma_i\, \beta_{ik}\, \sigma^{\text{prior}}_{z,k}, \qquad
d_i = \hat\sigma_i^2\, \sigma_{\alpha,i}^2
$$

so the covariance of the stocks is $\Sigma = B B^\top + \operatorname{diag}(d)$: the factor exposures $B$ and
specific variances $d$ that the optimiser uses with `risk_model: factorvae`.

## Differences from the paper

* Same 20-day GRU feature extractor as the other networks, in volatility units.
* The paper evaluates on Chinese A-shares with Alpha158 features; here it is your data
  with the shared feature set.
* No separate "prior loss" weight schedule; `kl_weight` is constant.

## References

* Duan, Y. et al. (2022). FactorVAE. *AAAI* 36. Code: github.com/ytliu74/FactorVAE (unofficial).
* Kingma, D., Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
* Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: IPCA. *J. Financial Economics* 134.
