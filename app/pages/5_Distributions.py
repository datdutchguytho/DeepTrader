"""Risk models: how good are the forecast *distributions* (not just the rankings)?"""

import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)
from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import frame, page_setup, pick_experiment, show

page_setup("Distributions", "🎲", "Models that forecast a whole distribution of tomorrow's return: "
                                  "centre, spread and tails. Judged here as risk models.")
exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()
split = st.sidebar.radio("Period", ["test", "valid"], format_func=lambda s: {"test": "test (out-of-sample)",
                                                                             "valid": "validation"}[s])
board = loaders.distribution_leaderboard(exp_dir, split)
if board.empty:
    st.info("No distribution models in this experiment. Add `ewma_vol`, `garch`, `gru_t` or `factorvae` "
            "to the models (see `configs/probabilistic.yaml`), or choose another experiment.")
    st.stop()
models = st.sidebar.multiselect("Models", board["Model"].tolist(), default=board["Model"].tolist())
board = board[board["Model"].isin(models)]

# ------------------------------------------------------------------ leaderboard --
st.subheader("1 · Scores")
percent = {c: st.column_config.NumberColumn(format="percent") for c in
           ["50% interval holds", "90% interval holds", "Below 5% VaR", "Below 1% VaR", "Predicted std", "Realised std"]}
st.dataframe(board, hide_index=True, width="stretch", column_config={
    **percent,
    "NLL": st.column_config.NumberColumn(format="%.4f", help="Average surprise; lower is better."),
    "CRPS (bps)": st.column_config.NumberColumn(format="%.2f", help="Average distance between forecast and "
                                                                    "outcome in basis points; lower is better."),
    "Vol rank IC": st.column_config.NumberColumn(format="%.3f", help="Does the model know which stocks will move "
                                                                     "most? Rank correlation of predicted spread "
                                                                     "and actual move size, per day."),
    "Vol rank IC t-stat": st.column_config.NumberColumn(format="%.1f"),
    "Tail df (median)": st.column_config.NumberColumn(format="%.1f", help="Small = fat tails; inf = normal."),
})
st.caption("**Good risk model**: lowest NLL and CRPS, intervals that hold what they promise (50% → 50%, "
           "90% → 90%), about 5% and 1% of returns below the 5% and 1% VaR, and a high volatility rank IC. "
           "EWMA is the baseline: a model that cannot beat it adds nothing.")

coverage = {m: frame(exp_dir / m / f"{split}_dist_coverage.parquet") for m in models}
pits = {m: frame(exp_dir / m / f"{split}_dist_pit.parquet") for m in models}
daily = {m: frame(exp_dir / m / f"{split}_dist_daily.parquet") for m in models}

# ------------------------------------------------------------------ calibration --
st.subheader("2 · Calibration")
left, right = st.columns(2)
with left:
    show(charts.calibration_curve(coverage))
with right:
    show(charts.pit_histograms(pits))
st.caption("Left: points below the diagonal mean the intervals are too narrow (over-confident). Right: if the "
           "model were perfectly calibrated, each bar would be 1.")

# ------------------------------------------------------------------- over time --
st.subheader("3 · Over time")
show(charts.volatility_over_time(daily))
left, right = st.columns(2)
with left:
    show(charts.var_exceedances(daily, "var5"))
with right:
    show(charts.var_exceedances(daily, "var1"))
st.caption("A good risk model widens its forecast *before* turbulent periods and keeps VaR breaches near the "
           "target. Clusters of breaches mean it reacts too slowly.")

# ----------------------------------------------------------------- one stock --
st.subheader("4 · One stock")
left, right = st.columns(2)
model = left.selectbox("Model", models, key="fan_model")
forecasts = frame(exp_dir / model / f"{split}_distribution.parquet")
ticker = right.selectbox("Stock", sorted(forecasts["ticker"].unique()), key="fan_ticker")
show(charts.fan_chart(forecasts, ticker, model))
