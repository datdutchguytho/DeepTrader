# LightGBM (gradient-boosted trees)

Code: `src/stockml/models/lightgbm_model.py` · name: `lightgbm`

## Architecture

```
one row per (day, stock):
  [9 features today, 9 features 1 day ago, 2 days ago, 4 days ago, 9 days ago]  (45 columns)
        │
        ▼
  sum of up to 1000 small regression trees, each fitting the errors of the previous ones
        │
        ▼
  predicted standardised next-day return
```

* **Boosting**: tree $k$ is fit to the residuals of trees $1 \dots k-1$, with a small learning
  rate (0.02) so each tree contributes a little.
* **Regularisation**: at least 200 rows per leaf, 80% feature and row subsampling,
  L2 penalty. Financial data is noisy, so leaves must average many observations.
* **Early stopping** on validation loss (50 rounds without improvement).

## The maths

**Inputs.** One row per stock and day: the 9 standardised features at lags $\ell \in \{0,1,2,4,9\}$,

$$
\mathbf v_{i,t} = \big[\tilde x_{i,t},\, \tilde x_{i,t-1},\, \tilde x_{i,t-2},\, \tilde x_{i,t-4},\, \tilde x_{i,t-9}\big] \in \mathbb R^{45},
\qquad \text{target } y_{i,t}
$$

**Boosting.** The prediction is a sum of regression trees $f_k$, each fit to what the previous ones
got wrong, scaled by the learning rate $\eta = 0.02$:

$$
F_K(\mathbf v) = \sum_{k=1}^{K} \eta\, f_k(\mathbf v), \qquad
f_k = \arg\min_f \sum_{(i,t)} \big(y_{i,t} - F_{k-1}(\mathbf v_{i,t}) - f(\mathbf v_{i,t})\big)^2 + \lambda \sum_{\text{leaves}} w_\ell^2
$$

For squared error, the residual $y - F_{k-1}$ is the negative gradient, hence "gradient boosting".
Each tree has at most 31 leaves with at least 200 rows each; a leaf's value is the shrunk average
$w_\ell = \sum_{\ell} g / (n_\ell + \lambda)$ of the residuals $g$ in it ($\lambda$ = `lambda_l2` = 1).
Each tree sees a random 80% of the rows and 80% of the columns.

**Stopping.** $K$ is the round with the lowest validation MSE (at most 1000, stop after 50 rounds
without improvement). **Score**: $s_{i,t} = F_K(\mathbf v_{i,t})$.

**Feature importance** (Model Insights) is the total reduction of the loss by all splits on a column
("gain").

## Why it is here

Gradient-boosted trees are the strongest "classical" model on tabular features.
Gu, Kelly & Xiu (2020) found trees and neural networks the best performers for
cross-sectional US returns, both gaining from *non-linear interactions* between
predictors (e.g. reversal behaves differently in high- and low-volatility stocks).
A 2026 benchmark on cross-sectional prediction still describes XGBoost and LightGBM
as the current empirical state of the art among its baselines, and LightGBM is a
standard baseline in Qlib.

## Limitations

* Each row is one stock on one day: **trees cannot look at other stocks** except
  through features that are already relative (ours are standardised across stocks).
  On the synthetic market it can learn reversal but not the lead–lag links.
* Lags are hand-picked; the model does not learn temporal patterns by itself.

## What to look at in the dashboard

* **Monitor page**: train vs validation loss per 10 boosting rounds.
* **Model Insights**: feature importance (gain), per lagged feature and summed over lags.

## References

* Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
* Friedman, J. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics 29(5).
* Gu, S., Kelly, B. & Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning.* Review of Financial Studies 33(5).
* Qlib LightGBM benchmark configs: <https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM>
