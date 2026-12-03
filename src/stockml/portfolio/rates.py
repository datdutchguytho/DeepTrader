"""Interest on cash.

Some brokers pay interest on cash that is not invested. Trade Republic, for example, pays
the ECB deposit facility rate on all cash (accrued daily, paid out monthly); it did not pass
on the negative rates of 2014-2022 and paid nothing then.

``cash_interest``:
  * ``none``  : cash earns nothing;
  * ``fixed`` : ``cash_rate`` per year, every day;
  * ``ecb``   : the ECB deposit facility rate in force that day, never below 0.

Rates change after this table was written: add new decisions at the end of ``ECB_DEPOSIT_RATE``
(date it takes effect, rate per year).
"""

from __future__ import annotations

import pandas as pd

# ECB deposit facility rate, from the date each change took effect.
ECB_DEPOSIT_RATE = [
    ("1999-01-01", 0.0200), ("2008-10-15", 0.0275), ("2008-11-12", 0.0225), ("2008-12-10", 0.0200),
    ("2009-01-21", 0.0100), ("2009-03-11", 0.0050), ("2009-04-08", 0.0025), ("2011-04-13", 0.0050),
    ("2011-07-13", 0.0075), ("2011-11-09", 0.0050), ("2011-12-14", 0.0025), ("2012-07-11", 0.0000),
    ("2014-06-11", -0.0010), ("2014-09-10", -0.0020), ("2015-12-09", -0.0030), ("2016-03-16", -0.0040),
    ("2019-09-18", -0.0050), ("2022-07-27", 0.0000), ("2022-09-14", 0.0075), ("2022-11-02", 0.0150),
    ("2022-12-21", 0.0200), ("2023-02-08", 0.0250), ("2023-03-22", 0.0300), ("2023-05-10", 0.0325),
    ("2023-06-21", 0.0350), ("2023-08-02", 0.0375), ("2023-09-20", 0.0400), ("2024-06-12", 0.0375),
    ("2024-09-18", 0.0350), ("2024-10-23", 0.0325), ("2024-12-18", 0.0300), ("2025-02-05", 0.0275),
    ("2025-03-12", 0.0250), ("2025-04-23", 0.0225), ("2025-06-11", 0.0200), ("2026-06-17", 0.0225),
    ("2026-09-16", 0.0250),
]

# Broker presets for the forms: proportional cost (spread), fixed fee, interest on cash.
BROKERS = {
    "Trade Republic": {"cost_bps": 10.0, "fee_per_trade": 1.0, "cash_interest": "ecb",
                       "home_currency": "EUR", "fx_cost_bps": 0.0,
                       "note": "€1 per order (external settlement cost), no commission; the spread of the "
                               "trading venue is the proportional cost (~0.05-0.2% for large US stocks, "
                               "more for small ones); cash earns the ECB deposit rate, paid monthly. "
                               "US stocks are bought in euros, so the dollar's swings are part of your risk."},
    "Custom": {},
}


def ecb_rate(dates) -> pd.Series:
    """ECB deposit facility rate in force on each date (per year)."""
    table = pd.Series([r for _, r in ECB_DEPOSIT_RATE], index=pd.to_datetime([d for d, _ in ECB_DEPOSIT_RATE]))
    dates = pd.DatetimeIndex(dates)
    return pd.Series(table.reindex(table.index.union(dates)).ffill().reindex(dates).to_numpy(), index=dates)


def cash_rates(dates, mode: str = "none", fixed: float = 0.0) -> pd.Series:
    """Annual interest rate on cash for each date."""
    dates = pd.DatetimeIndex(dates)
    if mode == "ecb":
        return ecb_rate(dates).clip(lower=0.0)
    if mode == "fixed":
        return pd.Series(float(fixed), index=dates)
    if mode == "none":
        return pd.Series(0.0, index=dates)
    raise ValueError(f"cash_interest must be none, fixed or ecb, not {mode!r}")


def current_rate(mode: str = "ecb", fixed: float = 0.0) -> float:
    return float(cash_rates([pd.Timestamp.today().normalize()], mode, fixed).iloc[0])
