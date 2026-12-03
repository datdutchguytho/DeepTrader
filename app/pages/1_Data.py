"""Explore the price data the models were trained on."""

import numpy as np
import pandas as pd
import streamlit as st

from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import frame, page_setup, pick_experiment, show
from stockml.data import features as feat

page_setup("Data", "🗂️")
exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

prices = frame(exp_dir / "prices.parquet")
info = loaders.read_json(exp_dir / "data.json", {})
wide = feat.to_wide(prices)
close = wide["close"]
returns = close.pct_change(fill_method=None)
tickers = list(close.columns)

# ---------------------------------------------------------------- single stock --
st.subheader("One stock")
ticker = st.selectbox("Stock", tickers)
show(charts.candlestick(prices, ticker))

left, right = st.columns(2)
with left:
    show(charts.return_histogram(returns[ticker], f"{ticker}: daily returns"))
with right:
    vol = returns.rolling(60).std() * np.sqrt(252)
    market_vol = returns.mean(axis=1).rolling(60).std() * np.sqrt(252)
    show(charts.lines({ticker: vol[ticker], "market": market_vol},
                      "Rolling 60-day volatility (annualised)", "volatility", percent=True))

# --------------------------------------------------------------- many stocks --
st.subheader("All stocks")
chosen = st.multiselect("Compare", tickers, default=tickers[:5], max_selections=8)
if chosen:
    show(charts.normalised_prices(close, chosen))

order = st.radio("Order stocks in heatmaps", ["clustered", "alphabetical"], horizontal=True)
corr = returns.corr()
if order == "clustered":
    from scipy.cluster.hierarchy import leaves_list, linkage
    leaves = leaves_list(linkage(np.nan_to_num(corr.values), "average"))
    corr = corr.iloc[leaves, leaves]
show(charts.correlation_heatmap(corr, "Same-day correlation of daily returns (co-movement, NOT predictive)"))

# Lead-lag: does stock A's return yesterday correlate with stock B's return today?
# Remove the market first so the matrix is not dominated by the common factor.
excess = returns.sub(returns.mean(axis=1), axis=0)
yesterday = excess.shift(1)
lead_lag = pd.DataFrame(
    {follower: yesterday.corrwith(excess[follower]) for follower in corr.index}, index=corr.index
).loc[corr.index, corr.index]
values = lead_lag.to_numpy(copy=True)
np.fill_diagonal(values, np.nan)  # a stock "leading itself" is just autocorrelation
lead_lag = pd.DataFrame(values, index=lead_lag.index, columns=lead_lag.columns)
show(charts.correlation_heatmap(
    lead_lag, "Lead-lag: corr(row stock's excess return yesterday, column stock's excess return today)",
    x_title="follower (today)", y_title="leader (yesterday)",
))
st.caption("This is the predictable cross-stock structure that the attention models try to learn. "
           "In real markets these values are tiny (|corr| < 0.05) and unstable; in the synthetic market "
           "the planted leaders show up as bright rows.")

left, right = st.columns(2)
with left:
    lags = range(1, 11)
    acf = pd.Series({f"lag {k}": excess.apply(lambda s: s.autocorr(k)).mean() for k in lags})
    show(charts.bar(acf, "Average autocorrelation of excess returns (negative lag 1 = reversal)",
                    y_title="autocorrelation", signed=True))
with right:
    label = returns.shift(-1)
    table = {}
    for name, values in feat.stock_features(wide).items():
        daily = [values.loc[d].corr(label.loc[d], method="spearman") for d in values.index[::5]]
        table[name] = np.nanmean(daily)
    show(charts.bar(pd.Series(table).sort_values(), "Each feature on its own: average daily rank IC "
                    "with next-day return", x_title="rank IC", horizontal=True, signed=True))

availability = close.notna().astype(int).resample("ME").mean()
show(charts.go.Figure(charts.go.Heatmap(
    z=availability.T.values, x=availability.index, y=availability.columns,
    colorscale=[[0, "#efefef"], [1, charts.SERIES[0]]], showscale=False,
    hovertemplate="%{y} %{x|%b %Y}: %{z:.0%} of days<extra></extra>",
)).update_layout(title="Data availability per month (grey = missing)", height=max(300, 14 * len(tickers))))

with st.expander("Features the models receive"):
    st.table(pd.DataFrame({"description": {**feat.STOCK_FEATURES, **feat.MARKET_FEATURES}}))
    st.caption("Stock features are standardised across stocks every day. Market features are "
               "standardised with training-period statistics.")
if info.get("metadata", {}).get("leaders"):
    with st.expander("Ground truth of the synthetic market"):
        st.json(info["metadata"])
