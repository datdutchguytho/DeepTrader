"""Compare finished models: ranking quality, backtests, stability over time."""

import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import frame, page_setup, pick_experiment, pick_models, show

page_setup("Results", "🏁")
exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

models = pick_models(exp_dir)
periods = {"test": "test (out-of-sample)", "valid": "validation"}
if loaders.has_walk_forward(exp_dir):
    periods = {"walk_forward": "walk-forward (all test periods)", **periods}
split = st.sidebar.radio("Period", list(periods), format_func=periods.get,
                         help="Walk-forward: every model was retrained on earlier periods and tested on the "
                              "period after each; together one long out-of-sample test (Docs → Walk-forward).")
window = st.sidebar.slider("Rolling window (days)", 20, 250, 60, step=10)
if not models:
    st.info("No finished models selected.")
    st.stop()


if split == "walk_forward":
    missing = [m for m in models if not (exp_dir / m / "walk_forward_daily_ic.parquet").exists()]
    if missing:
        st.caption(f"Not tested walk-forward (left out): {', '.join(missing)}")
    models = [m for m in models if m not in missing]


def load(table: str) -> dict[str, pd.DataFrame]:
    return {m: frame(exp_dir / m / f"{split}_{table}.parquet") for m in models}


daily, backtests, quantiles = load("daily_ic"), load("backtest"), load("quantiles")
board = loaders.leaderboard(exp_dir, split)
board = board[board["Model"].isin(models)]

# ------------------------------------------------------------- ranking quality --
st.header("1 · Ranking quality")
st.dataframe(board, hide_index=True, width="stretch")
if len(board) > 1:
    from stockml.portfolio.overfitting import expected_best_tstat
    n_all = len(loaders.leaderboard(exp_dir, split))
    st.caption(f"**{n_all} models compared.** With that many, the best rank-IC t-stat expected from models with "
               f"no skill at all is about **{expected_best_tstat(n_all):.1f}**: picking the best model is itself a "
               "test. A winner well above that, and positive in most walk-forward periods, is more convincing.")
if split == "walk_forward":
    folds = loaders.walk_forward_folds(exp_dir, models)
    if not folds.empty:
        st.markdown("**Skill per test period** (each fold trained only on the days before it)")
        show(charts.fold_ic(folds))
        positive = folds.groupby("model")["rank_ic"].apply(lambda s: f"{(s > 0).sum()}/{len(s)}")
        st.caption("Periods with a positive rank IC: " + ", ".join(f"{m} {v}" for m, v in positive.items())
                   + ". A model that only works in one period probably got lucky there.")
        with st.expander("Folds in detail"):
            st.dataframe(folds, hide_index=True, width="stretch", column_config={
                "rank_ic": st.column_config.NumberColumn("Rank IC", format="%+.4f"),
                "rank_ic_tstat": st.column_config.NumberColumn("t-stat", format="%.1f"),
                "ic": st.column_config.NumberColumn("IC", format="%+.4f"),
                "hit_rate": st.column_config.NumberColumn("Hit rate", format="%.3f"),
                "long_short_net_sharpe": st.column_config.NumberColumn("L/S Sharpe (net)", format="%.2f"),
                "long_short_net_annual_return": st.column_config.NumberColumn("L/S return (net)",
                                                                              format="percent")})
left, right = st.columns(2)
with left:
    show(charts.ic_leaderboard(board, daily))
    st.caption("Bars whose interval crosses 0 show no evidence of skill.")
with right:
    show(charts.ic_distributions(daily))
show(charts.rolling_metric({m: d["rank_ic"] for m, d in daily.items()}, window,
                           f"Rolling {window}-day mean rank IC: is the skill stable over time?", "rank IC"))
show(charts.lines({m: d["rank_ic"].cumsum() for m, d in daily.items()},
                  "Cumulative rank IC: steady upward slope = consistent signal", "cumulative rank IC"))
left, right = st.columns(2)
with left:
    show(charts.quantile_bars(quantiles))
    st.caption("A useful model's bars rise from Q1 to the last quantile.")
with right:
    valid_board, test_board = loaders.leaderboard(exp_dir, "valid"), loaders.leaderboard(exp_dir, "test")
    show(charts.valid_vs_test(valid_board[valid_board["Model"].isin(models)],
                              test_board[test_board["Model"].isin(models)]))

# ----------------------------------------------------------------- backtests --
st.header("2 · Simple trading backtest")
column = st.radio("Strategy", ["long_short_net", "long_short_gross", "long_only_net"], horizontal=True,
                  format_func=lambda c: {"long_short_net": "long-short after costs",
                                         "long_short_gross": "long-short before costs",
                                         "long_only_net": "long-only top stocks after costs"}[c])
show(charts.cumulative_returns(backtests, column, "Cumulative return", include_market=(column == "long_only_net")))
left, right = st.columns(2)
with left:
    show(charts.drawdowns(backtests, column))
with right:
    rolling_sharpe = {m: bt[column].rolling(window).mean() / bt[column].rolling(window).std() * 252 ** 0.5
                      for m, bt in backtests.items()}
    show(charts.lines(rolling_sharpe, f"Rolling {window}-day Sharpe ratio", "Sharpe ratio"))
show(charts.rolling_metric({m: bt["turnover"] for m, bt in backtests.items()}, 20,
                           "Turnover: fraction of the portfolio traded per day (20-day average)", "turnover"))
st.caption("Backtests are simplified: equal weights, daily rebalancing at the close, a flat cost per trade, "
           "no shorting fees or market impact. Use them to compare models, not as expected profits.")

# ----------------------------------------------------------- one model in depth --
st.header("3 · One model in depth")
model = st.selectbox("Model", models)
left, right = st.columns(2)
with left:
    show(charts.gross_vs_net(backtests[model], model))
with right:
    show(charts.quantile_wealth(quantiles[model], model))
show(charts.monthly_heatmap(daily[model]["rank_ic"], model))

if split == "walk_forward":
    predictions = frame(exp_dir / model / "walk_forward_predictions.parquet")
else:
    predictions = frame(exp_dir / model / "predictions.parquet")
    predictions = predictions[predictions["split"] == split]
left, right = st.columns(2)
with left:
    show(charts.score_scatter(predictions, model))
with right:
    stock_ic = frame(exp_dir / model / f"{split}_stock_ic.parquet")["ic"].sort_values()
    if len(stock_ic) > 60:  # with many stocks: the 30 worst and 30 best
        st.caption(f"Showing the 30 lowest and 30 highest of {len(stock_ic)} stocks.")
        stock_ic = pd.concat([stock_ic.head(30), stock_ic.tail(30)])
    show(charts.bar(stock_ic, f"{model}: correlation of score and return per stock (noisy)",
                    x_title="IC over time", horizontal=True, signed=True))

st.download_button("Download predictions (CSV)", predictions.to_csv(index=False),
                   file_name=f"{model}_{split}_predictions.csv", mime="text/csv")
