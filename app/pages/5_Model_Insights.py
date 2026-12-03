"""Look inside the models: attention between stocks, attention over time,
MASTER's feature gate, LightGBM's feature importance."""

import numpy as np
import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import page_setup, pick_experiment, show

page_setup("Model Insights", "🔍")
exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

info = loaders.read_json(exp_dir / "data.json", {})
tickers = info.get("tickers", [])
truth = info.get("metadata", {}).get("leaders")

with_insights = [m for m in loaders.model_runs(exp_dir) if loaders.load_insights(exp_dir / m)]
if not with_insights:
    st.info("No model in this experiment saved interpretability data yet.")
    st.stop()
# Open on the first model that has a stock-to-stock attention map, if any.
has_attention = [m for m in with_insights if "stock_attention" in loaders.load_insights(exp_dir / m)]
default = with_insights.index(has_attention[-1]) if has_attention else 0
model = st.sidebar.selectbox("Model", with_insights, index=default)
insights = loaders.load_insights(exp_dir / model)
st.caption("All attention values are averaged over every day of the test period.")

# ------------------------------------------------------------- stock attention --
if "stock_attention" in insights:
    attention = insights["stock_attention"]
    st.header("Attention between stocks")
    show_truth = bool(truth) and st.checkbox("Mark the planted lead-lag links (synthetic data)", value=True)
    if len(tickers) > 60:  # 1000 x 1000 is unreadable: keep the 60 stocks that receive the most attention
        keep = np.sort(np.argsort(attention.sum(axis=0))[-60:])
        st.caption(f"Showing the 60 stocks that receive the most attention (of {len(tickers)}).")
        show(charts.attention_heatmap(attention[np.ix_(keep, keep)], [tickers[i] for i in keep],
                                      f"{model}: row = target stock, column = stock it looks at",
                                      truth if show_truth else None))
    else:
        show(charts.attention_heatmap(attention, tickers, f"{model}: row = target stock, column = stock it looks at",
                                      truth if show_truth else None))
    uniform = 1 / len(tickers)
    st.caption(f"With no preference every weight would be {uniform:.3f}. Bright columns are stocks that many "
               "others look at. On real data, check whether those links make economic sense "
               "(same sector, supplier/customer) or only reflect noise.")

    left, right = st.columns(2)
    with left:
        target = st.selectbox("Target stock", tickers)
        row = pd.Series(attention[tickers.index(target)], index=tickers).drop(target).nlargest(15)
        show(charts.bar(row.sort_values(), f"To predict {target}, the model looks most at ...",
                        x_title="attention weight", horizontal=True))
    with right:
        received = pd.Series(attention.sum(axis=0), index=tickers).nlargest(15).sort_values()
        show(charts.bar(received, "Most-attended stocks overall (sum of each column)",
                        x_title="total attention received", horizontal=True))

    if truth:
        leaders = list(truth)
        followers = [f for fs in truth.values() for f in fs]
        on_links = np.mean([attention[tickers.index(f), tickers.index(l)]
                            for l, fs in truth.items() for f in fs])
        others = attention.copy()
        for l, fs in truth.items():
            for f in fs:
                others[tickers.index(f), tickers.index(l)] = np.nan
        st.metric("Average weight on true leader → follower links vs all other pairs",
                  f"{on_links:.3f}", f"{on_links / np.nanmean(others):.1f}× the average of other pairs",
                  delta_color="off")

# ---------------------------------------------------------- temporal attention --
if "temporal_attention" in insights:
    st.header("Attention over time")
    show(charts.temporal_weights(insights["temporal_attention"], model))
    st.caption("Which days in the lookback window the model relies on. Weight concentrated on 't' "
               "means mostly the latest day matters (typical for reversal-type signals).")

# --------------------------------------------------------------- feature gate --
if "feature_gate" in insights:
    st.header("MASTER's market-guided feature gate")
    gate = pd.Series(insights["feature_gate"], index=info.get("stock_features"))
    show(charts.bar(gate.sort_values(), "Average feature scaling chosen by the market state "
                    "(1 = neutral)", x_title="scale", horizontal=True))

# ---------------------------------------------------------- feature importance --
if "feature_importance" in insights:
    st.header("LightGBM feature importance")
    importance = pd.Series(insights["feature_importance"], index=insights["feature_importance_names"])
    top = (importance / importance.sum()).nlargest(20).sort_values()
    show(charts.bar(top, "Share of total gain from each feature (top 20)", x_title="share of gain",
                    horizontal=True, fmt=".0%"))
    by_feature = importance.groupby(lambda n: n.rsplit("_lag", 1)[0]).sum()
    show(charts.bar((by_feature / by_feature.sum()).sort_values(), "Importance summed over lags",
                    x_title="share of gain", horizontal=True, fmt=".0%"))
