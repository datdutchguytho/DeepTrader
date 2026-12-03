"""DeepTrader dashboard. Start with:  streamlit run app/Home.py"""

import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import RUNS_DIR, STAGE_ICONS, frame, page_setup, pick_experiment, show, status_table

page_setup("DeepTrader", "📈", "Compare machine-learning models that rank stocks by their expected "
                             "next-day return.")

# ---------------------------------------------------------------- workflow --
steps = [column for _ in range(3) for column in st.columns(3)]
for column, (page, icon, title, text) in zip(steps, [
    ("pages/1_Data.py", "🗂️", "1 · Data", "Download prices, upload a CSV or generate a synthetic market."),
    ("pages/2_Models.py", "⚙️", "Models", "Every model's hyper-parameters, explained, with presets and checks."),
    ("pages/2_Train.py", "🏋️", "2 · Train", "Pick a dataset, models and settings; start an experiment."),
    ("pages/3_Monitor.py", "📡", "3 · Monitor", "Live progress, losses and the log while it trains."),
    ("pages/4_Results.py", "🏁", "4 · Results", "Compare models: IC, backtests, attention, and more."),
    ("pages/5_Distributions.py", "🎲", "5 · Distributions", "Risk forecasts: calibration, VaR, volatility."),
    ("pages/6_Strategy_Backtest.py", "💼", "6 · Strategy Backtest", "How the Trade Advisor's decisions would have done: money, costs, interest, vs SPY."),
    ("pages/7_Trade_Advisor.py", "🧮", "7 · Trade Advisor", "What to buy and sell now for your budget, costs and holdings."),
]):
    with column.container(border=True):
        st.page_link(page, label=f"**{title}**", icon=icon)
        st.caption(text)

# ------------------------------------------------------------- experiments --
st.subheader("Experiments")
experiments = loaders.list_experiments(RUNS_DIR)
if not experiments:
    st.info("No experiments yet. Start with **1 · Data**, or for a 1-minute check of the installation go to "
            "**2 · Train**, choose `quick_test.yaml` and press Start.")
    st.stop()
rows = []
for path in experiments:
    state = loaders.experiment_state(path)
    config = loaders.read_json(path / "config.json", {}).get("data", {})
    rows.append({"experiment": path.name, "stage": f"{STAGE_ICONS.get(state['stage'], '')} {state['stage']}",
                 "data": config.get("dataset") or config.get("source", ""),
                 "models": f"{state.get('done', 0)}/{state.get('total', '?')}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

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
status_table(loaders.run_status(exp_dir))

# --------------------------------------------------------------------- leaderboard --
board = loaders.leaderboard(exp_dir, "test")
if board.empty:
    st.info("No finished models yet. Watch progress on the **Monitor** page.")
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

st.markdown("More: **Results** compares models in depth · **Model Insights** shows what the models attend "
            "to · **Model Docs** explains each architecture and every setting.")
