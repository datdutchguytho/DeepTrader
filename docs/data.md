# Data: what to use and what to watch out for

## Start with the synthetic market

`configs/synthetic.yaml` generates a market with effects you control
(`src/stockml/data/synthetic.py`):

* **Factor structure**: each stock follows the market (beta 0.7–1.3) and its sector.
  This is same-day co-movement. It is *not* predictable, but it makes the data look real.
* **Lead–lag**: in each sector one "leader" moves first, and the other stocks follow
  its idiosyncratic move one day later (`lead_strength`).
* **Short-term reversal**: each stock gives back part of yesterday's idiosyncratic move.
* Volatility regimes, fat-ish tails, and two stocks that "list" later (missing data).

Because the true leader → follower links are known, the dashboard can overlay them
on the learned attention maps. **If a model cannot find a planted effect here, it will
not find subtler ones in real data.** Set `lead_strength: 0` to check that models then
find *nothing* beyond the reversal effect: that is a good test for leakage bugs.

## Real data, from easiest to most rigorous

| Source | Cost | Coverage | Bias-free? | How to use here |
|---|---|---|---|---|
| **Yahoo Finance** via `yfinance` | free | global daily OHLCV, adjusted | ❌ survivorship (only today's tickers) | `configs/us_stocks.yaml` |
| **Stooq** bulk zip (`d_us_txt.zip`) | free | thousands of US stocks & ETFs, offline | ❌ mostly listed stocks | Data page → *Import Stooq zip*, `configs/large_universe.yaml` |
| **Qlib China A-share data** (CSI300/CSI500, Alpha158/Alpha360) | free | 2008–2020 daily | ✅ index membership handled | the dataset MASTER, HIST and Qlib's benchmark use. Best for comparing with published numbers |
| **Tiingo / Polygon / EODHD / Alpha Vantage** | free tier – paid | US & global, includes delisted tickers on paid plans | ✅ with delisted | CSV → `source: csv` |
| **CRSP via WRDS** | institutional | full US history incl. delistings | ✅ | the academic standard (Gu, Kelly & Xiu use it) |

### Recommended path

1. **Synthetic**: check that everything works and the attention models find the planted links.
2. **Yahoo, `us_large_cap_50` or `dow_30`**: real noise, quick to download. Compare
   models *against each other*, and expect absolute returns to be inflated by survivorship.
3. **Stooq, the ~1000 most traded US stocks** (`configs/large_universe.yaml`): many more
   stocks per day make the rank IC far less noisy, and smaller stocks are where daily
   effects such as reversal are strongest. See "Large universes" below.
4. **Qlib CSI300** (`python scripts/get_data.py qlib_data --region cn` in the Qlib repo):
   compare against published numbers (see `models/pretrained.md` for reference values).
5. **Survivorship-free US data** before believing any absolute performance number.

### Large universes (Stooq)

The importer reads the zip in two passes (low memory) and keeps the `top` stocks by
**median daily dollar volume over the first year** of the chosen period, among stocks
trading above `min_price` (5 dollars). Measuring liquidity only in that first year means the
selection uses no future information. Stocks that list later are not included, and
Stooq mostly lacks delisted companies, so survivorship bias remains. One-day moves
above 60% are reported in the import log: they can be real or unadjusted splits.

**Fewer stocks than requested?** `top` is a maximum. A stock only qualifies if it has
prices from the start date on (first bar within two weeks of it, 90% of the first
year present), a median price above `min_price`, and is still in Stooq's file (Stooq
drops most delisted companies). With an early start such as 2005, that can leave fewer
than 1000. The import log and the *Your datasets* tab show how many files each rule
removed; a later start date or a lower minimum price gives more stocks. A ticker found
in two folders is counted once (the more traded file is kept).

With ~1000 stocks on a laptop CPU (measured per batch of 8 days, forward + backward):
GRU ≈ 1.2 s, LSTM ≈ 2 s, DTML ≈ 1.4 s, cross_attention ≈ 2 s, iTransformer ≈ 3 s.
MASTER needs about 10 GB at batch size 8, so use `batch_size: 2` for it. LightGBM needs
about 2 GB. The dashboard shows the 60 most traded / most attended stocks in its heatmaps.

### CSV format

```
date,ticker,open,high,low,close,volume
2015-01-02,AAPL,27.85,27.86,26.84,27.33,212818400
...
```

Prices must be adjusted for splits and dividends, or the features will see fake
jumps. Missing days are allowed; a stock is masked out on days it has no data.

## Traps that make backtests look better than reality

1. **Look-ahead bias.** Using information on day t that was only known later.
   Examples: features computed with prices from t+1, normalising with statistics
   of the whole sample, or (in cross-stock models) letting stock A's input include
   stock B's return on the *same* day as the label. Here every feature ends at the
   close of t, market features are standardised with training statistics only, and
   `tests/test_no_leakage.py` checks that changing future prices does not change
   past features.
2. **Survivorship bias.** Today's large caps are the winners of the past. Trading
   them since 2010 tests a universe you could not have picked in 2010. The lab measures
   it: the Data page (Explore) and every backtest say whether any stock stops trading
   before the data ends. *Only survivors* means absolute returns are inflated; judge a
   portfolio against equal weight of the same stocks (same bias) and an index. When a held
   stock does stop trading, the backtest sells it at its last price plus the **delisting
   return** (`delisting_return`, default −30%, after Shumway 1997; 0 for takeovers) instead
   of keeping it at its last price forever. The equal-weight and top comparisons take the
   same loss.
3. **Execution assumptions.** The label is close-to-close: you assume you can trade at
   the same close you used to compute the signal. In reality you would trade the next
   open or later. Increase `cost_bps` to be conservative.
4. **Data snooping.** Every model, feature and hyper-parameter you try on the test
   period makes the best result more likely to be luck. Tune on validation; look at test once.
5. **Non-stationarity.** Relationships change (e.g. the LSTM edge in Fischer & Krauss
   disappeared after 2010). Look at the rolling IC on the Results page, not only the average.

## Features

| Stock feature | Meaning |
|---|---|
| `ret_1`, `ret_5`, `ret_20`, `ret_60` | log return over 1, 5, 20, 60 days |
| `vol_20` | 20-day volatility |
| `range_hl` | log(high/low): intraday range |
| `ret_oc` | log(close/open): intraday move |
| `volume_z` | today's log volume vs its 20-day average |
| `ma_gap_20` | distance to the 20-day moving average |

| Market feature | Meaning |
|---|---|
| `mkt_ret_1/5/20` | equal-weight market return over 1/5/20 days |
| `mkt_vol_5/20/60` | market volatility over 5/20/60 days |
| `mkt_dispersion` | how differently stocks moved today |

This is the `basic` set (`feature_set: basic`, the default).

### Extended set (`feature_set: extended`)

Adds the characteristics that hold up best in the asset-pricing literature (Gu, Kelly &
Xiu 2020 rank momentum, liquidity and volatility among the strongest), learned sectors and
the market's regime:

| Stock feature | Meaning | Source |
|---|---|---|
| `mom_12_1` | return over 12 months, skipping the last month | Jegadeesh & Titman (1993) |
| `high_52w` | distance to the 52-week high | George & Hwang (2004) |
| `max_ret_20` | largest daily return of the last 20 days (lottery stocks) | Bali, Cakici & Whitelaw (2011) |
| `beta_60` | market beta over 60 days | Frazzini & Pedersen (2014) |
| `idio_vol_60` | volatility not explained by the market | Ang et al. (2006) |
| `illiq_20` | Amihud illiquidity: \|return\| per traded money | Amihud (2002) |
| `peer_ret_20` | 20-day return of the stock's peer group | Moskowitz & Grinblatt (1999) |
| `rel_ret_5`, `rel_ret_20` | return minus its peer group's | |

| Market (regime) feature | Meaning |
|---|---|
| `mkt_drawdown` | distance below the 252-day high |
| `mkt_trend` | above/below the 200-day average |
| `mkt_vol_ratio` | 20-day vs 120-day volatility (turbulence rising) |
| `mkt_corr` | how much stocks move together |
| `mkt_breadth` | share of stocks above their 50-day average |

**Peer groups (learned sectors).** No sector classification is needed: every 63 days the
stocks are clustered (k-means on the main components of their correlations over the last
250 days, `peer_groups` groups). Each day uses the latest grouping made on or before it, so
no future data is used (`tests/test_pipeline.py` checks this, and that the groups recover
the synthetic sectors). Group numbers are arbitrary; features compare a stock only with its
current group.

Features with a long window (12 months) are missing for the first year; there they count
as the day's average (0 after standardising) rather than removing the stock.

Qlib's Alpha158 (158 hand-crafted features) or Alpha360 (the raw last 60 days of
OHLCV/VWAP) are larger sets still; adding features is done in
`src/stockml/data/features.py`.

## References

* Amihud, Y. (2002). Illiquidity and stock returns. *Journal of Financial Markets* 5(1).
* Ang, A., Hodrick, R., Xing, Y. & Zhang, X. (2006). The cross-section of volatility and expected returns. *Journal of Finance* 61(1).
* Bali, T., Cakici, N. & Whitelaw, R. (2011). Maxing out: stocks as lotteries. *Journal of Financial Economics* 99(2).
* Frazzini, A. & Pedersen, L. H. (2014). Betting against beta. *Journal of Financial Economics* 111(1).
* George, T. & Hwang, C.-Y. (2004). The 52-week high and momentum investing. *Journal of Finance* 59(5).
* Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance* 48(1).
* Moskowitz, T. & Grinblatt, M. (1999). Do industries explain momentum? *Journal of Finance* 54(4).

* Goyal, A. & Welch, I. (2008). *A Comprehensive Look at the Empirical Performance of Equity Premium Prediction.* Review of Financial Studies 21(4).
* Goyal, A., Welch, I. & Zafirov, A. (2024). *A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction.* Review of Financial Studies 37(11).
* Gu, S., Kelly, B. & Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning.* Review of Financial Studies 33(5). <https://www.nber.org/papers/w25398>
* Yang, X. et al. (2020). *Qlib: An AI-oriented Quantitative Investment Platform.* arXiv:2009.11189. <https://github.com/microsoft/qlib>
