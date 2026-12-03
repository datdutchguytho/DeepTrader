"""What to hold now: the best portfolio for a budget, costs and your current holdings."""

from dataclasses import fields

import numpy as np
import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)
from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import page_setup, pick_experiment, show
from stockml.portfolio import advisor
from stockml.portfolio.advisor import AdvisorSettings
from stockml.portfolio.rates import BROKERS, current_rate
from stockml.portfolio.selection import select_models

page_setup("Trade Advisor", "🧮", "What to buy and sell now: the best portfolio from the newest forecasts for "
                                 "your budget, trading costs and current holdings, and whether switching is worth "
                                 "it. Test how this advice would have done on the Strategy Backtest page. A "
                                 "research tool, not investment advice.")
exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

status = loaders.run_status(exp_dir)
done = status[status["state"] == "done"]["model"].tolist() if not status.empty else []
distribution_models = [m for m in done if (exp_dir / m / "test_distribution.parquet").exists()]
rankers = [m for m in done if m not in ("ewma_vol", "garch", "random")]
if not rankers:
    st.info("This experiment has no finished ranking models yet.")
    st.stop()
spec = {f.name: f.metadata.get("help", "") for f in fields(AdvisorSettings)}
defaults = AdvisorSettings()

# ------------------------------------------------------------------ 1 · forecasts --
st.subheader("1 · Forecasts")
st.session_state["advisor_models"] = [m for m in st.session_state.get("advisor_models", []) if m in rankers] \
    or [m for m in ("lightgbm", "gru", "cross_attention") if m in rankers] or rankers[:1]
c = st.columns([4, 1])
with c[1]:
    st.write("")
    if st.button("✨ Choose automatically", help="Pick the blend on the validation period: drop models without "
                                                "significant skill (t-stat < 2), then add models one by one only "
                                                "while they improve the blend's IC. Uses all ranking models."):
        with st.spinner("Measuring each model on the validation period ..."):
            result = select_models(exp_dir, rankers, horizon=int(st.session_state.get("advisor_horizon",
                                                                                         defaults.horizon_days)))
        st.session_state["advisor_selection"] = result
        if result["selected"]:
            st.session_state["advisor_models"] = result["selected"]
        st.rerun()
models = c[0].multiselect("Models to blend", rankers, help=spec["models"], key="advisor_models")
if "advisor_selection" in st.session_state:
    result = st.session_state["advisor_selection"]
    with st.expander(f"Automatic choice: {', '.join(result['selected']) or 'no model with skill'}"):
        st.dataframe(result["table"], hide_index=True, width="stretch", column_config={
            "ic": st.column_config.NumberColumn("IC next day", format="%+.4f"),
            "t_stat": st.column_config.NumberColumn("t-stat", format="%.1f"),
            "ic_ir": st.column_config.NumberColumn("IC / std", format="%.2f"),
            "holding_ic": st.column_config.NumberColumn("IC over holding period", format="%.3f"),
            "skill": st.column_config.CheckboxColumn("Passes filter"),
            "selected": st.column_config.CheckboxColumn("In blend"),
            "decision": st.column_config.TextColumn("Decision", width="large"),
        })
if not models:
    st.stop()
dates, live = advisor.decision_dates(exp_dir, models)
if not dates:
    st.error("These models have no forecasts in common.")
    st.stop()
date = st.select_slider("Decision date", options=dates, value=dates[-1],
                        format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"),
                        help="The newest date is what you would act on now. Earlier dates show what the "
                             "Trade Advisor would have said then.")
if date == dates[-1] and live:
    st.success(f"Forecasts for the newest day in the data ({pd.Timestamp(date).date()}): trades would be "
               "made at the next open.")
else:
    st.warning(f"This is the last *test* day ({pd.Timestamp(dates[-1]).date()}), not the newest day in the data. "
               "Experiments trained with this version also forecast the newest day: update the dataset "
               "(Data page) and train again to get advice for tomorrow.")

# --------------------------------------------------------------------- 2 · method --
st.subheader("2 · Method")
left, right = st.columns(2)
left.markdown("**Deterministic** (any model)  \n"
              "Scores → expected returns via *IC × volatility × score*; volatility and co-movement from "
              "past returns; outcomes assumed normal. Risk limit: **volatility**.")
right.markdown("**Probabilistic** (needs a distribution model)  \n"
               "Volatility and fat tails per stock from a model such as GARCH, optionally FactorVAE's "
               "factors; thousands of outcomes are simulated. Risk limit: **CVaR**, the average loss in the "
               "worst 5% of outcomes, which sees crash risk that volatility misses.")
method = st.radio("Method", ["deterministic", "probabilistic"], horizontal=True, help=spec["method"],
                  index=0 if not distribution_models else 1, label_visibility="collapsed")
vol_model, mean_model, risk_model = "", "", "pca"
if method == "probabilistic":
    if not distribution_models:
        st.error("No distribution model in this experiment. Train e.g. `garch` or `gru_t` "
                 "(configs/probabilistic.yaml).")
        st.stop()
    c = st.columns(3)
    vol_model = c[0].selectbox("Volatility and tails from", distribution_models, help=spec["vol_model"],
                               index=distribution_models.index("garch") if "garch" in distribution_models else 0)
    mean_options = ["blended scores"] + [m for m in distribution_models if m in ("gru_t", "factorvae", "chronos")]
    mean_model = c[1].selectbox("Expected returns from", mean_options, help=spec["mean_model"])
    mean_model = "" if mean_model == "blended scores" else mean_model
    risk_model = c[2].selectbox("Co-movement from", ["pca", *(["factorvae"] if "factorvae" in done else [])],
                                help=spec["risk_model"])

# ------------------------------------------------------------- 3 · money & costs --
st.subheader("3 · Money, costs and limits")
broker = st.selectbox("Broker (fills in costs and interest)", list(BROKERS), key="broker")
preset = BROKERS[broker]
if preset.get("note"):
    st.caption(preset["note"])
c = st.columns(4)
budget = c[0].number_input("New cash to invest", 0.0, 1e9, 10_000.0, step=1000.0, help=spec["budget"])
cost_bps = c[1].number_input("Cost per trade (bps of value)", 0.0, 200.0, float(preset.get("cost_bps", defaults.cost_bps)),
                             help=spec["cost_bps"])
fee = c[2].number_input("Fixed fee per trade", 0.0, 100.0, float(preset.get("fee_per_trade", 1.0)),
                        help=spec["fee_per_trade"])
horizon = c[3].number_input("Holding period (trading days)", 1, 60, defaults.horizon_days, help=spec["horizon_days"],
                             key="advisor_horizon")
c = st.columns(4)
if method == "deterministic":
    max_vol = c[0].number_input("Max volatility (annual)", 0.01, 1.0, defaults.max_volatility, format="%.2f",
                                help=spec["max_volatility"])
    max_cvar = defaults.max_cvar
else:
    max_cvar = c[0].number_input(f"Max loss in worst 5% over {horizon} days", 0.002, 0.5, defaults.max_cvar,
                                 format="%.3f", help=spec["max_cvar"])
    max_vol = defaults.max_volatility
max_weight = c[1].number_input("Max weight per stock", 0.01, 1.0, defaults.max_weight, format="%.2f",
                               help=spec["max_weight"])
candidates = c[2].number_input("Stocks considered", 10, 2000, defaults.candidates, step=50, help=spec["candidates"])
min_trade = c[3].number_input("Skip trades below", 0.0, 1e6, 0.0, step=50.0, help=spec["min_trade"])
c = st.columns(4)
default_rate = current_rate("ecb") if preset.get("cash_interest") == "ecb" else 0.0
cash_rate = c[3].number_input("Interest on cash (% per year)", 0.0, 20.0, round(default_rate * 100, 2), step=0.25,
                              help=spec["cash_rate"] + ". Cash must be beaten: a stock is only bought if its "
                                   "expected return is above this.") / 100
allow_cash = c[0].checkbox("Allow cash", True, help=spec["allow_cash"])
whole_shares = c[1].checkbox("Whole shares", True, help=spec["whole_shares"])
confidence = c[2].checkbox("MC-dropout confidence", False, help=spec["confidence"])

# ------------------------------------------------------------ 4 · current holdings --
st.subheader("4 · Current portfolio (optional)")
st.caption("Number of shares per ticker. Leave empty to start from cash. Tickers must match the dataset.")
upload = st.file_uploader("…or upload a CSV with columns `ticker, shares`", type="csv")
start = pd.DataFrame({"ticker": pd.Series(dtype=str), "shares": pd.Series(dtype=float)})
if upload is not None:
    start = pd.read_csv(upload)
    start.columns = [c.strip().lower() for c in start.columns]
    start = start[["ticker", "shares"]]
holdings_table = st.data_editor(start, num_rows="dynamic", width="stretch", key=f"holdings_{upload is not None}",
                                column_config={"ticker": st.column_config.TextColumn("Ticker"),
                                               "shares": st.column_config.NumberColumn("Shares", min_value=0.0)})
holdings = {str(t).strip().upper(): float(q) for t, q in zip(holdings_table["ticker"], holdings_table["shares"])
            if isinstance(t, str) and t.strip() and pd.notna(q) and q > 0}

settings = AdvisorSettings(
    models=models, method=method, budget=budget, cost_bps=cost_bps, fee_per_trade=fee, horizon_days=int(horizon),
    max_volatility=max_vol, max_cvar=max_cvar, max_weight=max_weight, allow_cash=allow_cash, cash_rate=cash_rate,
    whole_shares=whole_shares, candidates=int(candidates), vol_model=vol_model, mean_model=mean_model,
    risk_model=risk_model, confidence=confidence, min_trade=min_trade)

if st.button("🧮 Optimise", type="primary"):
    with st.spinner("Simulating outcomes and optimising ..."):
        try:
            st.session_state["advice"] = (advisor.advise(exp_dir, settings, holdings, date), settings, holdings)
        except Exception as error:  # show it on the page
            st.session_state.pop("advice", None)
            st.error(f"{type(error).__name__}: {error}")

# -------------------------------------------------------------------- results --
if "advice" not in st.session_state:
    st.stop()
result, used, used_holdings = st.session_state["advice"]
st.divider()
st.subheader("Advice")
if used != settings or used_holdings != holdings:
    st.caption("⚠️ The settings changed since this result: press Optimise again.")
(st.success if result["switch"] else st.info)(result["verdict"])
c = st.columns(4)
c[0].metric("Money in total", f"{result['capital']:,.0f}")
c[1].metric("Current holdings", f"{result['held_value']:,.0f}")
c[2].metric("Decision date", str(pd.Timestamp(result["date"]).date()))
c[3].metric("Stocks considered", len(result["market"].tickers))
for note in result["market"].notes:
    st.caption(f"• {note}")
chosen_row = result["choices"].set_index("choice").loc[result["chosen"]]
if chosen_row["cash"] > 0.1 * result["capital"]:
    st.caption(f"• {chosen_row['cash'] / result['capital']:.0%} stays in cash: buying more is not expected to pay "
               "for the fixed fees and costs over the holding period, or would break the risk limit. Lower the "
               "fee, lengthen the holding period or raise the risk limit to invest more.")

table = result["choices"].copy()
table.insert(0, " ", np.where(table["recommended"], "⭐", ""))
st.dataframe(table.drop(columns=["recommended"]), hide_index=True, width="stretch", column_config={
    "choice": "Choice",
    "expected_profit": st.column_config.NumberColumn("Expected profit (after costs)", format="%.2f"),
    "expected_return": st.column_config.NumberColumn("Expected return", format="percent"),
    "volatility": st.column_config.NumberColumn("Volatility (period)", format="percent"),
    "var_5": st.column_config.NumberColumn("VaR 5%", format="percent", help="loss exceeded in 5% of outcomes"),
    "cvar_5": st.column_config.NumberColumn("CVaR 5%", format="percent", help="average loss in the worst 5%"),
    "trading_cost": st.column_config.NumberColumn("Trading costs", format="%.2f"),
    "trades": "Trades", "positions": "Positions",
    "cash": st.column_config.NumberColumn("Cash left", format="%.2f"),
    "chance_beats_holding": st.column_config.NumberColumn("Beats not switching", format="percent",
                                                          help="share of simulated outcomes in which this choice "
                                                               "ends with more money than not switching"),
})

left, right = st.columns(2)
with left:
    show(charts.profit_distributions(result["scenarios_pnl"], used.horizon_days))
with right:
    show(charts.weights_comparison(result["trades"]))

st.subheader(f"Orders for: {result['chosen']}")
trades = result["trades"]
orders = trades[trades["action"] != "keep"][["ticker", "action", "trade_shares", "price", "trade_value",
                                             "current_shares", "target_shares", "target_weight"]]
if orders.empty:
    st.write("No trades.")
else:
    st.dataframe(orders, hide_index=True, width="stretch", column_config={
        "trade_shares": st.column_config.NumberColumn("Shares to trade", format="%+.2f"),
        "price": st.column_config.NumberColumn("Last close", format="%.2f"),
        "trade_value": st.column_config.NumberColumn("Value", format="%+,.2f"),
        "target_weight": st.column_config.NumberColumn("Weight after", format="percent"),
    })
    st.download_button("Download orders (CSV)", orders.to_csv(index=False), "orders.csv", "text/csv")
    st.caption("Prices are the last close in the dataset; actual fills will differ.")

with st.expander("Inputs per stock: score, expected return, volatility"):
    st.dataframe(trades[["ticker", "score", "expected_return", "daily_volatility", "current_weight",
                         "target_weight", "ideal_weight"]], hide_index=True, width="stretch", column_config={
        "expected_return": st.column_config.NumberColumn(f"Expected return ({used.horizon_days} days)",
                                                         format="percent"),
        "daily_volatility": st.column_config.NumberColumn("Daily volatility", format="percent"),
        "current_weight": st.column_config.NumberColumn("Current", format="percent"),
        "target_weight": st.column_config.NumberColumn("Recommended", format="percent"),
        "ideal_weight": st.column_config.NumberColumn("Ideal", format="percent"),
    })

if st.checkbox("Show the efficient frontier (runs the optimiser 6 more times)"):
    with st.spinner("Computing the frontier ..."):
        points = advisor.frontier(exp_dir, used, used_holdings, result["date"])
    if points.empty:
        st.info("No feasible points.")
    else:
        show(charts.efficient_frontier(points, result["choices"],
                                       "volatility" if used.method == "deterministic" else "cvar_5"))
