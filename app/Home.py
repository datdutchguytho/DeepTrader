"""DeepTrader dashboard. Start with:  streamlit run app/Home.py"""

import streamlit as st

from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import frame, page_setup, pick_experiment, show

page_setup("DeepTrader")
st.caption("Compare machine-learning models that rank stocks by their expected next-day return.")

exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

config = loaders.read_json(exp_dir / "config.json", {})
info = loaders.read_json(exp_dir / "data.json", {})

# ----------------------------------------------------------------- experiment facts --
cols = st.columns(5)
cols[0].metric("Data source", config.get("data", {}).get("source", "?"))
cols[1].metric("Stocks", len(info.get("tickers", [])))
cols[2].metric("Lookback (days)", info.get("lookback", "?"))
for col, split in zip(cols[3:], ["train", "test"]):
    start, end, days = info.get("splits", {}).get(split, ["?", "?", 0])
    col.metric(f"{split.title()} period", f"{days} days", f"{start} → {end}", delta_color="off")

# ---------------------------------------------------------------------- run status --
st.subheader("Runs")
status = loaders.run_status(exp_dir)
st.dataframe(
    status, hide_index=True, width="stretch",
    column_config={
        "progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=1),
        "elapsed_s": st.column_config.NumberColumn("time (s)", format="%.0f"),
    },
)

# --------------------------------------------------------------------- leaderboard --
board = loaders.leaderboard(exp_dir, "test")
if board.empty:
    st.info("No finished models yet. Watch progress on the **Training** page.")
    st.stop()

st.subheader("Test-period leaderboard")
st.dataframe(
    board, hide_index=True, width="stretch",
    column_config={
        "Rank IC": st.column_config.NumberColumn(format="%.4f"),
        "IC": st.column_config.NumberColumn(format="%.4f"),
        "Rank IC t-stat": st.column_config.NumberColumn(format="%.1f"),
        "Rank ICIR": st.column_config.NumberColumn(format="%.3f"),
        "Hit rate": st.column_config.NumberColumn(format="%.3f"),
        "L/S Sharpe (net)": st.column_config.NumberColumn(format="%.2f"),
        "L/S Sharpe (gross)": st.column_config.NumberColumn(format="%.2f"),
        "Long-only Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "L/S return (net)": st.column_config.NumberColumn(format="percent"),
        "L/S max drawdown": st.column_config.NumberColumn(format="percent"),
        "Daily turnover": st.column_config.NumberColumn(format="%.2f"),
        "Train time (s)": st.column_config.NumberColumn(format="%.0f"),
    },
)
st.caption(
    "**Rank IC**: average daily correlation between the model's ranking and the realised ranking of "
    "next-day returns. **t-stat** above ~2 is unlikely to be luck for one pre-planned test (less so after "
    "trying many models). **L/S**: daily long the top / short the bottom stocks, after "
    f"{config.get('backtest', {}).get('cost_bps', '?')} bps costs."
)

daily = {m: frame(exp_dir / m / "test_daily_ic.parquet") for m in board["Model"]}
backtests = {m: frame(exp_dir / m / "test_backtest.parquet") for m in board["Model"]}
left, right = st.columns(2)
with left:
    show(charts.ic_leaderboard(board, daily))
with right:
    show(charts.cumulative_returns(backtests, "long_short_net", "Long-short strategy after costs (test period)"))

st.markdown(
    "**Pages:** **Data** explores the prices · **Training** starts runs and shows live curves · "
    "**Results** compares models in depth · **Model Insights** shows what the models attend to · "
    "**Model Docs** explains each architecture."
)
