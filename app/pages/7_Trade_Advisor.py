"""What to hold now: the best portfolio for a budget, costs and your current holdings."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)
from stockml.dashboard import charts, loaders
from stockml.dashboard import ui
from stockml.dashboard.ui import page_setup, pick_experiment, show
from stockml.portfolio import advisor, broker_import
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
ranked_distribution, distribution_nll = loaders.distribution_models_by_validation(exp_dir)
distribution_models = [m for m in ranked_distribution if m in done] + \
    [m for m in done if m not in ranked_distribution and (exp_dir / m / "test_distribution.parquet").exists()]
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
blend_weights = "equal"
if len(models) > 1:
    weighting = {"equal": "equally", "ic": "by skill on the validation period"}
    blend_weights = st.radio("Weigh the models", list(weighting), format_func=weighting.get, horizontal=True,
                             index=1, key="advisor_blend_weights", help=spec["blend_weights"])
    if blend_weights == "ic":
        from stockml.portfolio.selection import ic_weights

        @st.cache_data(show_spinner="Measuring the models on the validation period ...")
        def cached_weights(path: str, chosen: tuple, horizon: int):
            return ic_weights(Path(path), list(chosen), horizon)

        found = cached_weights(str(exp_dir), tuple(models),
                               int(st.session_state.get("advisor_horizon", defaults.horizon_days)))
        st.caption("Weights: " + ", ".join(f"**{m}** {w:.0%}" for m, w in sorted(
            found["weights"].items(), key=lambda kv: -kv[1])) + ". " + found["note"])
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
    vol_model = c[0].selectbox("Volatility and tails from", distribution_models,
                               format_func=lambda m: ui.distribution_label(m, distribution_nll, distribution_models),
                               help=spec["vol_model"] + ". " + ui.DISTRIBUTION_CHOICE_HELP)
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
if method == "probabilistic" and candidates > 500:
    st.caption(f"⏳ {int(candidates):,} stocks with the probabilistic method: *Optimise* may take "
               f"{max(1, round(2.5 * (candidates / 200) ** 1.75 * 8 / 60))} minutes or more. 200 is usually "
               "enough: the portfolio is picked from the best-ranked stocks anyway.")
c = st.columns(4)
default_rate = current_rate("ecb") if preset.get("cash_interest") == "ecb" else 0.0
cash_rate = c[3].number_input("Interest on cash (% per year)", 0.0, 20.0, round(default_rate * 100, 2), step=0.25,
                              help=spec["cash_rate"] + ". Cash must be beaten: a stock is only bought if its "
                                   "expected return is above this.") / 100
allow_cash = c[0].checkbox("Allow cash", True, help=spec["allow_cash"])
whole_shares = c[1].checkbox("Whole shares", True, help=spec["whole_shares"])
confidence = c[2].checkbox("MC-dropout confidence", False, help=spec["confidence"])
home_currency, fx_cost = ui.currency_controls(st.columns(4), preset, spec["home_currency"], spec["fx_cost_bps"],
                                              key=f"advisor_{broker}")
equity_premium, premium_rate, max_cash = ui.growth_controls(st.columns(4), spec["equity_premium"],
                                                            spec["premium_rate"], spec["max_cash"], "advisor")

# ------------------------------------------------------------ 4 · current holdings --
st.subheader("4 · Current portfolio (optional)")
universe = set(advisor.prices_wide(exp_dir).columns)
EMPTY = pd.DataFrame({"ticker": pd.Series(dtype=str), "shares": pd.Series(dtype=float),
                      "name": pd.Series(dtype=str)})
if "advisor_holdings" not in st.session_state:
    st.session_state["advisor_holdings"], st.session_state["advisor_holdings_version"] = EMPTY, 0

typed, imported = st.tabs(["✏️ Holdings", "📥 Import from Trade Republic (or another broker)"])
with imported:
    st.caption("In the Trade Republic app: **Profile → Account statements → Transaction export**, choose the "
               "whole period, download the CSV (an Excel copy of it works too). Positions are worked out from "
               "the buys and sells. Other brokers' files work if they have an ISIN or ticker column and a "
               "quantity column (and optionally buy/sell and date), or are a plain list of positions.")
    upload = st.file_uploader("Transaction export or list of positions", type=["csv", "xlsx", "xls"],
                              key="advisor_import_file")
    if upload is not None:
        try:
            rows, summary = broker_import.read_transactions(upload.getvalue(), upload.name)
        except Exception as error:  # show it on the page
            st.error(f"Could not read {upload.name}: {error}")
            rows = None
        if rows is not None:
            held = broker_import.positions(rows)
            first, last = summary["first"], summary["last"]
            period = f", {first:%d %b %Y} → {last:%d %b %Y}" if pd.notna(first) else ""
            st.caption(f"{summary['rows']} rows read as {summary['mode']} ({summary['trades']} buys and sells"
                       f"{period}) → {len(held)} positions. Recognised columns: "
                       + ", ".join(f"{k} = `{v}`" for k, v in summary["columns"].items()))
            cash = broker_import.cash_estimate(rows)
            if cash is not None:
                st.caption(f"Cash in the account, estimated from all bookings: **{cash:,.2f}**. Check it against "
                           "the app and enter it as *New cash to invest* above if you want it invested.")
            lookups = st.session_state.setdefault("advisor_figi", {})
            guesses = broker_import.guess_tickers(held["isin"].tolist(), universe)
            table = held[["isin", "name", "shares"]].copy()
            table["ticker"] = [held["ticker"].iloc[i] or guesses.get(isin, lookups.get(isin, ("", "")))[0]
                               for i, isin in enumerate(held["isin"])]
            crypto = held["asset_class"].str.upper().eq("CRYPTO") & (held["isin"] == "")
            table.loc[crypto, "ticker"] = table.loc[crypto, "ticker"] + "-USD"    # Yahoo's crypto symbols
            table["ticker"] = table["ticker"].str.upper()
            table["status"] = table["ticker"].map(broker_import.classify(table["ticker"].tolist(), universe))
            st.write("Check the tickers. **In the dataset** = the models forecast it and the advisor may trade it. "
                     "**Outside** (ETFs, other markets, crypto) = kept as is, but counted in your money and the "
                     "risk once its prices are saved. Tickers are Yahoo Finance symbols (`EUNL.DE`, `VWCE.DE`, "
                     "`AAPL`); clear the ticker to leave a position out.")
            edited = st.data_editor(table, hide_index=True, width="stretch", key=f"import_{upload.name}",
                                    disabled=["isin", "name", "shares", "status"], column_config={
                                        "shares": st.column_config.NumberColumn("Shares", format="%.4f"),
                                        "ticker": st.column_config.TextColumn("Ticker (editable)")})
            missing = [i for i, t in zip(edited["isin"], edited["ticker"]) if i and not str(t).strip()]
            c = st.columns(3)
            if missing and c[0].button(f"🔎 Look up {len(missing)} missing ticker(s) online",
                                       help="Asks OpenFIGI (free, by Bloomberg) which tickers belong to the "
                                            "ISINs. Prefers a ticker in the dataset, then a US listing, then "
                                            "European exchanges."):
                try:
                    with st.spinner("Asking OpenFIGI ..."):
                        found = broker_import.openfigi(missing, universe)
                    lookups.update(found)
                    st.toast(f"Found {len(found)} of {len(missing)}.")
                    st.session_state.pop(f"import_{upload.name}", None)
                    st.rerun()
                except Exception as error:  # no internet, rate limit
                    st.error(f"Lookup failed: {error}")
            if c[1].button("✅ Use these holdings", type="primary"):
                use = edited[edited["ticker"].astype(str).str.strip() != ""]
                broker_import.save_map(use.assign(note=use["name"])[["isin", "ticker", "note"]])
                st.session_state["advisor_holdings"] = use[["ticker", "shares", "name"]].reset_index(drop=True)
                st.session_state["advisor_holdings_version"] += 1
                st.toast("Holdings replaced; the ISIN → ticker choices are saved for next time.")
                st.rerun()

with typed:
    st.caption("Number of shares per ticker; leave empty to start from cash. Tickers in the dataset can be "
               "traded. Others (an ETF like `EUNL.DE`) are kept as they are once their prices are saved below.")
    holdings_table = st.data_editor(
        st.session_state["advisor_holdings"], num_rows="dynamic", width="stretch", hide_index=True,
        key=f"holdings_{st.session_state['advisor_holdings_version']}",
        column_config={"ticker": st.column_config.TextColumn("Ticker"),
                       "shares": st.column_config.NumberColumn("Shares", min_value=0.0, format="%.4f"),
                       "name": st.column_config.TextColumn("Name (optional)")})
holdings = {str(t).strip().upper(): float(q) for t, q in zip(holdings_table["ticker"], holdings_table["shares"])
            if isinstance(t, str) and t.strip() and pd.notna(q) and q > 0}
status_of = broker_import.classify(list(holdings), universe)
outside = [t for t, state in status_of.items() if state.startswith("outside")]
without_prices = [t for t in outside if status_of[t] == "outside, no prices yet"]
if outside:
    with typed:
        st.caption(f"In the dataset: {sum(v == 'in the dataset' for v in status_of.values())} · outside: "
                   + ", ".join(f"{t} ({'prices saved' if t not in without_prices else 'no prices yet'})"
                               for t in outside))
        if without_prices and st.button(f"⬇️ Fetch prices for {', '.join(without_prices)} (Yahoo Finance)",
                                        help="Daily prices adjusted for dividends, converted to the dataset's "
                                             "currency (USD), saved with the benchmarks. Needs internet."):
            with st.spinner("Downloading ..."):
                st.session_state["advisor_fetch_report"] = broker_import.fetch_prices(without_prices)
            st.rerun()
with typed:
    for ticker, message in st.session_state.pop("advisor_fetch_report", {}).items():
        (st.success if message.startswith("ok") else st.error)(f"{ticker}: {message}")

settings = AdvisorSettings(
    models=models, method=method, budget=budget, cost_bps=cost_bps, fee_per_trade=fee, horizon_days=int(horizon),
    max_volatility=max_vol, max_cvar=max_cvar, max_weight=max_weight, allow_cash=allow_cash, cash_rate=cash_rate,
    max_cash=max_cash, equity_premium=equity_premium, premium_rate=premium_rate, whole_shares=whole_shares, candidates=int(candidates),
    home_currency=home_currency, fx_cost_bps=fx_cost, vol_model=vol_model, mean_model=mean_model,
    risk_model=risk_model, confidence=confidence, min_trade=min_trade, blend_weights=blend_weights)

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

# ------------------------------------------------------------- profit outlook --
st.subheader("Outlook: how likely is a profit?")
st.caption("The recommended portfolio bought now and **held without trading** for the chosen period, simulated "
           f"{used.scenarios:,} times. Each stock's expected return is the advice's; the spread, fat tails and "
           "co-movement come from the risk model chosen below. "
           "Costs are paid at the start; cash earns interest.")
periods = {"1 week": 5, "2 weeks": 10, "1 month": 21, "3 months": 63, "6 months": 126}
drift_per_year = (1 + result.get("market_drift", 0.0)) ** 252 - 1
c = st.columns([5, 4])
period = c[0].segmented_control("Period", list(periods), default="1 month", key="outlook_period") or "1 month"
own_risk = "the advice's own (normal, no fat tails)" if used.method == "deterministic" else \
    f"the advice's own ({used.vol_model})"
risk_options = ([m for m in distribution_models if m != used.vol_model] if used.method == "deterministic" else []) \
    + [own_risk]
if used.method == "deterministic" and "garch" in risk_options:
    risk_options.insert(0, risk_options.pop(risk_options.index("garch")))
risk_source = c[1].selectbox("Risk and tails from", risk_options, key="outlook_risk",
                             help="Where the spread and the fat tails of the simulation come from. The "
                                  "deterministic method uses normal shocks, which make crashes too rare; a "
                                  "distribution model (GARCH, gru_t, ...) gives each stock its own volatility "
                                  "and tail thickness, and bad days hit many stocks together.")
drift_modes = {"history": f"the stocks' long-run average ({drift_per_year:+.1%} / year)",
               "none": "none: only the models' edge"}
c2 = st.columns([5, 4])
in_advice = getattr(used, "equity_premium", "none") != "none"
if in_advice:   # the advice's expected returns already include the growth: don't add it twice
    premium_year = result["market"].premium * 252
    drift_modes = {"none": f"as in the advice ({used.equity_premium}: {premium_year:+.1%} / year)"}
drift_mode = c2[0].selectbox("Market growth assumed", list(drift_modes), format_func=drift_modes.get,
                            disabled=in_advice, key="outlook_drift_fixed" if in_advice else "outlook_drift",
                            help="The models only rank stocks against each other, so their forecast says nothing "
                                 "about whether the market as a whole goes up. 'Long-run average' adds the "
                                 "average daily return of these stocks in the data (an equal-weight portfolio, "
                                 "up to the decision date); a dataset of today's large companies overstates it "
                                 "(the ones that failed are missing). 'None' is the cautious view.")
objects = result.get("choice_objects", {})
names = [result["chosen"]] + [n for n in ("do nothing", "keep holdings, invest new cash")
                              if n in objects and n != result["chosen"]]
compare = c2[1].multiselect("Compare with", names[1:], default=names[1:2], key="outlook_compare") \
    if len(names) > 1 else []
days = periods[period]
cache_key = (id(result), days, drift_mode, tuple(compare), risk_source)
if objects and st.session_state.get("outlook_key") != cache_key:
    with st.spinner(f"Simulating {used.scenarios:,} paths over {days} days ..."):
        try:
            outlook_market = advisor.outlook_market(exp_dir, used, result, used_holdings,
                                                    "" if risk_source == own_risk else risk_source)
        except Exception as error:  # e.g. the model has no forecast for this date
            st.warning(f"Could not use {risk_source} ({error}); the advice's own risk is used.")
            outlook_market = result["market"]
        st.session_state["outlook_market_notes"] = outlook_market.notes if outlook_market is not \
            result["market"] else []
        st.session_state["outlook"] = advisor.outlook(
            outlook_market, {n: objects[n] for n in [result["chosen"], *compare]}, result["capital"], days,
            used.horizon_days, n=used.scenarios, seed=used.seed + 1,
            drift=result.get("market_drift", 0.0) if drift_mode == "history" else 0.0, cash_rate=used.cash_rate)
        st.session_state["outlook_key"] = cache_key
if not objects:
    st.info("Press Optimise again to see the outlook (this result was made by an older version).")
else:
    view = st.session_state["outlook"]
    main = view["pnl"][result["chosen"]]
    final = main[:, -1]
    capital = result["capital"]
    c = st.columns(5)
    c[0].metric(f"Chance of profit in {period}", f"{np.mean(final > 0):.0%}")
    c[1].metric("Expected profit", f"{final.mean():+,.0f}", f"{final.mean() / capital:+.2%}", delta_color="off")
    c[2].metric("Median (half do better)", f"{np.median(final):+,.0f}", f"{np.median(final) / capital:+.2%}",
                delta_color="off")
    worst = np.quantile(final, 0.05)
    c[3].metric("5% worst case", f"{worst:+,.0f}", f"{worst / capital:+.2%}", delta_color="off",
                help="In 1 of 20 outcomes the result is this bad or worse.")
    c[4].metric("Chance of losing > 10%", f"{np.mean(final < -0.1 * capital):.1%}")
    left, right = st.columns(2)
    with left:
        show(charts.profit_density({n: v[:, -1] for n, v in view["pnl"].items()}, period))
    with right:
        show(charts.profit_chance(view["day"], view["pnl"]))
    show(charts.profit_fan(view["day"], main, result["chosen"]))
    source = st.session_state.get("outlook_market_notes") or []
    st.caption("Risk of this outlook: " + ("; ".join(source) if source else own_risk)
               + (". ⚠️ Normal shocks: the worst cases are too mild." if not source and used.method ==
                  "deterministic" else "."))
    st.caption(f"The models' forecast covers {used.horizon_days} trading days (your holding period); it is "
               "spread over those days and assumed to be used up after them, so a longer period adds only "
               "risk and the assumed market growth. In reality you would rebalance in between. One simulation "
               "is only as good as its inputs: the expected returns come from the validation IC, the risk from "
               "the risk model above.")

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

# ------------------------------------------------------------- paper trading --
st.divider()
st.markdown("#### 📒 Paper-trade these settings")
st.caption("Follow this advice with pretend money from today on: every new day of data is marked to market and "
           "a decision is made every holding period, on the newest forecast only. It's an honest out-of-sample "
           "record. See it on the **Paper Trading** page.")
from stockml.portfolio import paper as paper_book  # noqa: E402

c = st.columns([2, 1, 1])
paper_name = c[0].text_input("Name", f"{'_'.join(used.models)[:30]}_{used.method[:4]}", key="paper_name")
paper_money = c[1].number_input("Start with", 100.0, 1e9, float(used.budget or 10_000), step=1000.0,
                                key="paper_money")
with c[2]:
    st.write("")
    if st.button("Start paper trading", width="stretch", disabled=not paper_name.strip()):
        try:
            paper_book.create(paper_name.strip(), exp_dir, used, paper_money)
            report = paper_book.step(paper_name.strip(), exp_dir)
            st.session_state["paper_selected"] = paper_name.strip()
            st.success(f"Started '{paper_name.strip()}': {report['decided']['verdict'] if report['decided'] else ''}")
        except (FileExistsError, ValueError, RuntimeError) as error:
            st.error(str(error))
