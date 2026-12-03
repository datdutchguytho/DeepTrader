"""Choose portfolio weights: expected return versus risk versus trading costs.

Mean-variance optimisation (Markowitz 1952) with trading costs, solved with ``cvxpy``::

    maximise    alpha' w  -  risk_aversion * w' Cov w  -  cost / holding_days * |w - w_now|
    subject to  long_only : w >= 0, sum(w) = 1, w <= max_weight
                long_short: sum(w) = 0, sum(|w|) <= gross_exposure, |w| <= max_weight

* ``alpha`` are daily expected returns (see ``signals``) and ``Cov`` comes from a factor
  model (see ``risk``), so ``w' Cov w = |X' w|^2 + sum(idio * w^2)``.
* The cost term charges every trade once, spread over the days the position will be
  held (``holding_days`` = days until the next rebalance). A trade is only worth making
  if the extra expected return over the holding period beats its cost, which is what
  stops the optimiser from chasing every small change in the signal.
* ``max_weight`` keeps the portfolio diversified even when the risk model is wrong.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from stockml.portfolio.risk import RiskModel


def optimise(alpha: np.ndarray, risk: RiskModel, current: np.ndarray, style: str, max_weight: float,
             risk_aversion: float, cost: float, holding_days: int, gross_exposure: float = 2.0) -> np.ndarray:
    """Optimal weights for the stocks in ``risk.tickers`` (all arrays in that order)."""
    n = len(alpha)
    w = cp.Variable(n)
    factor_risk = cp.sum_squares(risk.exposures.T @ w)
    own_risk = cp.sum(cp.multiply(risk.idio, cp.square(w)))
    trading = cp.norm1(w - current)
    objective = cp.Maximize(alpha @ w - risk_aversion * (factor_risk + own_risk) - cost / holding_days * trading)

    if style == "long_only":
        constraints = [w >= 0, cp.sum(w) == 1, w <= max_weight]
    else:
        constraints = [cp.sum(w) == 0, cp.norm1(w) <= gross_exposure, cp.abs(w) <= max_weight]

    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        problem.solve()  # any installed solver
    if w.value is None:
        raise RuntimeError(f"The optimiser found no solution ({problem.status}). Try a larger max_weight.")
    weights = np.asarray(w.value).ravel()
    weights[np.abs(weights) < 1e-6] = 0.0
    return weights
