"""Named lists of tickers.

These are *today's* large companies. Using them for a backtest that starts in
2010 introduces survivorship bias: you only test on firms that turned out to be
winners. That is fine for comparing models against each other, but it inflates
absolute returns. See docs/data.md for bias-free alternatives.
"""

US_LARGE_CAP_50 = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "BRK-B", "JPM", "JNJ", "V",
    "PG", "UNH", "HD", "MA", "XOM", "CVX", "PFE", "KO", "PEP", "MRK",
    "ABBV", "BAC", "WMT", "COST", "DIS", "CSCO", "ORCL", "INTC", "ADBE", "CRM",
    "NFLX", "T", "VZ", "NKE", "MCD", "ABT", "TMO", "DHR", "LLY", "MDT",
    "HON", "UPS", "CAT", "GS", "MS", "IBM", "QCOM", "TXN", "AMGN", "LIN",
]

DOW_30 = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
    "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK",
    "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V", "VZ", "WMT",
]

# Sector ETFs: few series, very liquid, no survivorship problem.
US_SECTOR_ETFS = [
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC",
]

UNIVERSES = {
    "us_large_cap_50": US_LARGE_CAP_50,
    "dow_30": DOW_30,
    "us_sector_etfs": US_SECTOR_ETFS,
}


def get_universe(name: str) -> list[str]:
    try:
        return list(UNIVERSES[name])
    except KeyError:
        raise ValueError(f"Unknown universe '{name}'. Choose from {sorted(UNIVERSES)}") from None
