"""Paper trading: the Trade Advisor's advice followed with pretend money, day by day."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml.dashboard import charts
from stockml.dashboard.ui import page_setup, show
from stockml.portfolio import paper

page_setup("Paper Trading", "📒", "The Trade Advisor's advice followed with pretend money from the day you start: "
                                 "an honest out-of-sample record. Not investment advice.")

names = paper.list_portfolios()
if not names:
    st.info("No paper portfolios yet. On the **Trade Advisor** page, press *Optimise*, then *Start paper trading* "
            "at the bottom.")
    st.stop()
current = st.session_state.get("paper_selected")
name = st.selectbox("Paper portfolio", names, index=names.index(current) if current in names else 0)
st.session_state["paper_selected"] = name
log = paper.record(name)
info, state, values, ledger, decisions = (log["settings"], log["state"], log["values"], log["ledger"],
                                          log["decisions"])
s = info["settings"]
st.caption(f"Models {', '.join(s['models'])} ({s.get('blend_weights', 'equal')} weights) · {s['method']} · "
           f"decides every {s['horizon_days']} trading days · costs {s['cost_bps']} bps + {s['fee_per_trade']:g} "
           f"per trade · experiment {info['experiment'].split('/')[-1]}"
           + (" (or its newest retrain)" if info.get("follow_newest") else "") + f" · started {info['created'][:10]}")

c = st.columns([1, 1, 3])
if c[0].button("▶ Update now", type="primary", width="stretch",
               help="Mark to market up to the newest day in the data, and decide if a decision is due."):
    with st.spinner("Updating ..."):
        try:
            report = paper.step(name)
            st.toast(f"Marked {report['marked']} day(s). " + (f"Decided: {report['decided']['verdict']}"
                                                              if report["decided"] else report.get("note", "")))
        except Exception as error:  # show it, keep the page
            st.error(f"{type(error).__name__}: {error}")
    st.rerun()
if c[1].button("Decide now", width="stretch", help="Make a decision on the newest forecast, even if not due."):
    with st.spinner("Deciding ..."):
        paper.step(name, force=True)
    st.rerun()
c[2].caption("New days only appear after the dataset is updated and the models retrained; the daily command "
             "below does all three.")

# ----------------------------------------------------------------- numbers --
if not values.empty:
    start, now = float(info["money"]), float(values["value"].iloc[-1])
    m = st.columns(4)
    m[0].metric("Value", f"{now:,.0f}", delta=f"{now / start - 1:+.2%} since start")
    m[1].metric("Cash", f"{state['cash']:,.0f}")
    m[2].metric("Positions", len(state["shares"]))
    m[3].metric("Days tracked", len(values), help=f"{values.index.min().date()} → {values.index.max().date()}")
    if len(values) > 1:
        fig = go.Figure(go.Scatter(x=values.index, y=values["value"], mode="lines", name="value",
                                   line=dict(color="#191919", width=2)))
        for day in pd.to_datetime(decisions["date"]) if not decisions.empty else []:
            fig.add_vline(x=day, line=dict(color=charts.GREYS[2], width=1, dash="dot"))
        show(charts.layout(fig, "Value of the paper portfolio (dotted: decisions)", yaxis_title="value"))
    else:
        st.caption("The value chart appears once there is more than one day of data since the start.")

# -------------------------------------------------------------- decisions --
if not decisions.empty:
    st.markdown("#### Decisions: what was expected, what happened")
    shown = decisions.assign(date=pd.to_datetime(decisions["date"]).dt.date)
    st.dataframe(shown[["date", "trades", "costs", "positions", "p_profit", "q05", "q50", "q95", "realised",
                        "closed", "verdict"]], hide_index=True, width="stretch", column_config={
        "costs": st.column_config.NumberColumn("Costs", format="%.2f"),
        "p_profit": st.column_config.NumberColumn("Chance of profit", format="percent"),
        "q05": st.column_config.NumberColumn("5% worst", format="percent"),
        "q50": st.column_config.NumberColumn("Median", format="percent"),
        "q95": st.column_config.NumberColumn("5% best", format="percent"),
        "realised": st.column_config.NumberColumn("Happened", format="percent",
                                                  help="return from the decision to the next one (or until now)"),
        "closed": st.column_config.CheckboxColumn("Period over"),
        "verdict": st.column_config.TextColumn("Advice", width="large")})
    done = decisions[decisions["closed"]] if "closed" in decisions else decisions.iloc[:0]
    if len(done) >= 5:
        inside = ((done["realised"] >= done["q05"]) & (done["realised"] <= done["q95"])).mean()
        st.caption(f"{len(done)} finished periods: profitable {(done['realised'] > 0).mean():.0%} (predicted "
                   f"{done['p_profit'].mean():.0%} on average); {inside:.0%} inside the predicted 5-95% range "
                   "(should be ~90%).")

if state["shares"]:
    with st.expander(f"Holdings ({len(state['shares'])})"):
        st.dataframe(pd.DataFrame(sorted(state["shares"].items()), columns=["ticker", "shares"]), hide_index=True)
if not ledger.empty:
    with st.expander(f"All trades ({len(ledger)})"):
        st.dataframe(ledger.iloc[::-1], hide_index=True, width="stretch", column_config={
            "shares": st.column_config.NumberColumn(format="%+.0f"),
            "price": st.column_config.NumberColumn(format="%.2f"),
            "value": st.column_config.NumberColumn(format="%+,.2f")})

# ----------------------------------------------------------------- schedule --
st.markdown("#### Run it every day")
st.caption("After each US close: download new prices (Yahoo datasets), retrain the models on them, then mark to "
           "market and decide. Add this line to your crontab (`crontab -e`) on the computer that holds the lab; "
           "it runs on weekdays at 23:30 your time. On Windows, use the Task Scheduler with the same command.")
st.code(f"30 23 * * 1-5  cd {paper.PAPER_DIR.resolve().parents[1]} && {__import__('sys').executable} -m stockml.daily "
        f"--paper {name} --update --retrain >> data/paper/daily.log 2>&1", language="bash")
st.caption("Without `--retrain` it only marks to market and decides on the forecasts already there; without "
           "`--update` it uses the prices already saved. Docs → Strategy Backtest → Paper trading.")
