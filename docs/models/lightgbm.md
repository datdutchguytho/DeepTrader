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

* **Boosting**: tree k is fit to the residuals of trees 1…k−1, with a small learning
  rate (0.02) so each tree contributes a little.
* **Regularisation**: at least 200 rows per leaf, 80% feature and row subsampling,
  L2 penalty. Financial data is noisy, so leaves must average many observations.
* **Early stopping** on validation loss (50 rounds without improvement).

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

* **Training page**: train vs validation loss per 10 boosting rounds.
* **Model Insights**: feature importance (gain), per lagged feature and summed over lags.

## References

* Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
* Friedman, J. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics 29(5).
* Gu, S., Kelly, B. & Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning.* Review of Financial Studies 33(5).
* Qlib LightGBM benchmark configs: <https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM>
