"""Turn model scores into an optimised portfolio, and backtest it.

    python -m stockml.portfolio --exp-dir runs/<experiment> --name blend --models lightgbm gru
    (or use the dashboard's Portfolio page)

The steps, each in its own module:

1. ``signals``   - blend the scores of several models into one signal and turn it into
                   expected returns (Grinold's rule: alpha = IC x volatility x score).
2. ``risk``      - estimate how stocks move together: a statistical factor model from
                   past returns (PCA), or FactorVAE's learned factors.
3. ``optimizer`` - choose weights that trade off expected return, risk and trading costs,
                   within limits (long-only or market-neutral, maximum weight per stock).
4. ``backtest``  - replay the test period day by day, rebalancing every few days, and
                   compare with simple portfolios built from the same signal.

None of this is investment advice: the backtest ignores short-selling fees, market
impact of large trades, and companies that disappeared from the data.
"""
