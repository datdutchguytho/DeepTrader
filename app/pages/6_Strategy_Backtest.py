"""Strategy Backtest: replay the Trade Advisor's decisions over a past period, in money."""

from dataclasses import fields

import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)
from stockml import jobs
from stockml.dashboard import charts, loaders
from stockml.timefmt import format_duration
from stockml.data import benchmarks as bench
from stockml.dashboard.ui import frame, page_setup, pick_experiment, scale_picker, show
from stockml.portfolio.backtest import write_progress
from stockml.portfolio.config import PortfolioConfig
from stockml.portfolio.rates import BROKERS

page_setup("Strategy Backtest", "💼", "How would the Trade Advisor's decisions have done in the past? Starts with "
                                     "your money, follows its advice on every rebalance day, pays the costs. Not "
                                     "investment advice.")
exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

status = loaders.run_status(exp_dir)
done = status[status["state"] == "done"]["model"].tolist() if not status.empty else []
if not done:
    st.info("This experiment has no finished models yet.")
    st.stop()
with_distribution = loaders.distribution_leaderboard(exp_dir, "test")
with_distribution = with_distribution["Model"].tolist() if not with_distribution.empty else []
has_factorvae = (exp_dir / "factorvae" / "test_risk_extras.npz").exists()
rankers = [m for m in done if m not in ("ewma_vol", "garch")]


def launch(cfg: PortfolioConfig) -> None:
    """Start the backtest in the background; its progress shows under the button and on the Results tab."""
    out = exp_dir / "portfolios" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    for old in ("summary.json", "error.txt"):
        (out / old).unlink(missing_ok=True)
    write_progress(out, "starting", 0, 1)
    jobs.launch(["-m", "stockml.portfolio", "--exp-dir", str(exp_dir), *cfg.to_cli()], out / "run.log")
    st.session_state["selected_portfolio"] = cfg.name
    st.session_state["running_portfolio"] = cfg.name


@st.fragment(run_every=2)
def progress_of(name: str, where: str) -> None:
    """Progress bar + last log lines, refreshed every 2 seconds; reloads the page when done."""
    out = exp_dir / "portfolios" / name
    progress = loaders.read_json(out / "progress.json", {})
    state = progress.get("state", "starting")
    if state == "done":
        if st.session_state.get("running_portfolio") == name:
            st.session_state.pop("running_portfolio")
            st.rerun(scope="app")            # show the results
        if where == "form":
            st.success(f"**{name}** is done: see the **Results** tab.")
        return
    if state == "failed":
        st.error((out / "error.txt").read_text() if (out / "error.txt").exists() else "Failed; see the log.")
        st.session_state.pop("running_portfolio", None)
    else:
        done_, total = progress.get("done", 0), max(progress.get("total", 1), 1)
        label = progress.get("label", "")
        text = ("Preparing: loading forecasts and risk models ..." if state in ("starting", "preparing") else
                f"**{name}**: decision {done_}/{total}" + (f" ({label})" if label else "")
                + (f", {format_duration(progress['elapsed'])}" if progress.get("elapsed") else ""))
        st.progress(min(done_ / total, 1.0), text=text)
    with st.expander("Log", expanded=state == "failed"):
        st.code(jobs.tail(out / "run.log", 12) or "starting ...", language=None)


tab_new, tab_results = st.tabs(["⚙️ New backtest", "📈 Results"])

# --------------------------------------------------------------------------- form --
with tab_new:
    st.markdown(
        "**How it works.** On every rebalance day the backtest asks the **Trade Advisor** (page 7) what to do, "
        "given the holdings and cash of that day, trades whole shares at the close and pays the costs. In "
        "between, the holdings move with the prices and cash earns interest (if your broker pays it). So what "
        "you test here is exactly what the Trade Advisor would have advised. Details: Docs → Strategy Backtest."
    )
    with st.expander("What is *blending*?"):
        st.markdown(
            "Each model gives every stock a score. Scores of different models are on different scales, so each "
            "day they are turned into ranks (best stock = highest), standardised, and **averaged over the chosen "
            "models**. That average is the *blend*: one ranking that the Trade Advisor uses. Models that make "
            "different mistakes partly cancel each other out, so a blend is often steadier than any single model. "
            "To see what each model contributes, tick **Also test each model alone**: the same backtest is then "
            "run for every model separately, and the Results tab compares them and lets you blend a subset.")
    spec = {f.name: f for f in fields(PortfolioConfig)}
    defaults = PortfolioConfig()

    def help_of(name: str) -> str:
        return spec[name].metadata.get("help", "")

    saved = bench.list_benchmarks()
    available = saved["ticker"].tolist() if not saved.empty else []
    if not available:
        st.info("To compare with the S&P 500 or a world ETF, first save SPY / URTH / ACWI on the **Data** page "
                "→ **📏 Benchmarks** tab; they then appear under *Compare with* below.")

    broker = st.selectbox("Broker (fills in costs and interest)", list(BROKERS), key="broker",
                          help="Trade Republic: €1 per order, the trading venue's spread, ECB deposit rate on cash.")
    preset = BROKERS[broker]
    if preset.get("note"):
        st.caption(preset["note"])

    with st.form("portfolio_form"):
        models = st.multiselect("Models to blend", rankers, default=[m for m in ("lightgbm", "gru", "cross_attention")
                                                                     if m in rankers] or rankers[:1],
                                help=help_of("models"))
        c = st.columns(2)
        auto_select = c[0].checkbox("Choose the blend automatically (validation period)", False,
                                    help=help_of("auto_select") + ". The chosen models and the reasons are shown "
                                         "on the Results tab. Only the validation period is used, so the test "
                                         "period stays an honest check.")
        each_model = c[1].checkbox("Also test each model alone (one extra backtest per model)", False,
                                   help=help_of("each_model"))
        c = st.columns(4)
        benchmark_choice = c[0].multiselect("Compare with (benchmarks)", available,
                                            default=[t for t in ("SPY", "URTH") if t in available],
                                            help=help_of("benchmarks"))
        periods = {"last year (252 days)": 252, "whole period": 0, "last 6 months (126 days)": 126,
                   "last 3 months (63 days)": 63}
        last_days = periods[c[1].selectbox("Backtest", list(periods), help=help_of("last_days"))]
        split = c[2].selectbox("Period", ["test", "valid"], help=help_of("split"))
        frequencies = {"monthly (21 days)": 21, "weekly (5 days)": 5, "daily": 1, "quarterly (63 days)": 63}
        rebalance_every = frequencies[c[3].selectbox("Rebalance", list(frequencies), help=help_of("rebalance_every"))]

        c = st.columns(4)
        budget = c[0].number_input("Start with (money)", 100.0, 1e9, defaults.budget, step=1000.0,
                                   help=help_of("budget"))
        cost_bps = c[1].number_input("Cost (bps of trade value)", 0.0, 200.0,
                                     float(preset.get("cost_bps", defaults.cost_bps)),
                                     help=help_of("cost_bps") + ". 10 bps = 0.1%.")
        fee = c[2].number_input("Fixed fee per trade", 0.0, 100.0, float(preset.get("fee_per_trade",
                                                                                    defaults.fee_per_trade)),
                                help=help_of("fee_per_trade"))
        min_trade = c[3].number_input("Skip trades below", 0.0, 1e6, defaults.min_trade, step=50.0,
                                      help=help_of("min_trade"))
        c = st.columns(4)
        interest_modes = {"ecb": "ECB deposit rate (Trade Republic)", "fixed": "fixed rate", "none": "none"}
        cash_interest = c[0].selectbox("Interest on cash", list(interest_modes), format_func=interest_modes.get,
                                       index=list(interest_modes).index(preset.get("cash_interest", "none")),
                                       help=help_of("cash_interest"))
        cash_rate = c[1].number_input("Fixed rate (% per year)", 0.0, 20.0, 2.5, step=0.25,
                                      help="only used with 'fixed rate'") / 100

        method = st.radio("Method", ["deterministic", "probabilistic"], horizontal=True, help=help_of("method"),
                          index=0)
        c = st.columns(4)
        max_vol = c[0].number_input("Max volatility (annual, deterministic)", 0.01, 1.0, defaults.max_volatility,
                                    format="%.2f", help=help_of("max_volatility"))
        max_cvar = c[1].number_input("Max loss in worst 5% per holding period (probabilistic)", 0.002, 0.5,
                                     defaults.max_cvar, format="%.3f",
                                     help=help_of("max_cvar") + ". Scale it with the rebalancing: ~3% for weekly, "
                                          "~6-8% for monthly is comparable to 20% annual volatility.")
        vol_model = c[2].selectbox("Volatility and tails from (probabilistic)", with_distribution or ["(none)"],
                                   help=help_of("vol_model"),
                                   index=with_distribution.index("garch") if "garch" in with_distribution else 0)
        mean_options = ["blended scores"] + [m for m in with_distribution if m in ("gru_t", "factorvae", "chronos")]
        mean_model = c[3].selectbox("Expected returns from (probabilistic)", mean_options, help=help_of("mean_model"))
        c = st.columns(4)
        max_weight = c[0].number_input("Max weight per stock", 0.01, 1.0, defaults.max_weight, format="%.2f",
                                       help=help_of("max_weight"))
        candidates = c[1].number_input("Stocks considered", 10, 2000, defaults.candidates, step=50,
                                       help=help_of("candidates"))
        risk_model = c[2].selectbox("Co-movement from", ["pca", *(["factorvae"] if has_factorvae else [])],
                                    help=help_of("risk_model"))
        with c[3]:
            allow_cash = st.checkbox("Allow cash", defaults.allow_cash, help=help_of("allow_cash"))
            whole_shares = st.checkbox("Whole shares", defaults.whole_shares, help=help_of("whole_shares"))
            confidence = st.checkbox("MC-dropout confidence", False, help=help_of("confidence"))
        name = st.text_input("Name", "", placeholder="empty = models, method and rebalancing")
        submitted = st.form_submit_button("▶ Run backtest", type="primary")

    if submitted:
        name = name.strip() or (f"auto_{method[:5]}_{rebalance_every}d" if auto_select else
                                f"{'_'.join(models[:3]) or 'portfolio'}_{method[:5]}_{rebalance_every}d")
        if not models:
            st.error("Choose at least one model.")
        elif method == "probabilistic" and not with_distribution:
            st.error("The probabilistic method needs a distribution model (e.g. garch) in this experiment.")
        else:
            launch(PortfolioConfig(
                name=name, models=models, auto_select=auto_select, split=split, last_days=last_days, benchmarks=benchmark_choice,
                each_model=each_model, rebalance_every=rebalance_every, method=method, budget=budget,
                cost_bps=cost_bps, fee_per_trade=fee, max_volatility=max_vol, max_cvar=max_cvar,
                max_weight=max_weight, allow_cash=allow_cash, cash_interest=cash_interest, cash_rate=cash_rate,
                whole_shares=whole_shares, candidates=int(candidates),
                vol_model=vol_model if method == "probabilistic" else "",
                mean_model=mean_model if method == "probabilistic" and mean_model != "blended scores" else "",
                risk_model=risk_model, confidence=confidence, min_trade=min_trade))
    if st.session_state.get("running_portfolio"):
        progress_of(st.session_state["running_portfolio"], "form")
    st.caption("Monthly rebalancing over a year = 12 decisions (seconds). Daily = 252 decisions: a few minutes, "
               "longer with the probabilistic method; each model tested alone adds the same again. From a "
               "terminal: `python -m stockml.portfolio --help`.")


# ------------------------------------------------------------------------ results --
with tab_results:
    portfolios = loaders.list_portfolios(exp_dir)
    if not portfolios:
        st.info("No backtests yet: start one on the first tab.")
        st.stop()
    current = st.session_state.get("selected_portfolio")
    name = st.selectbox("Backtest", portfolios, index=portfolios.index(current) if current in portfolios else 0)
    out = exp_dir / "portfolios" / name
    progress_of(name, "results")
    summary = loaders.read_json(out / "summary.json")
    if not summary:
        st.stop()
    config = loaders.read_json(out / "config.json", {})
    daily = frame(out / "daily.parquet")
    singles = summary.get("models_alone", [])
    strategies = [k for k in summary["strategies"] if k not in singles]

    if "method" not in config:
        st.warning("This backtest was made with an older version (percentages, no fixed fees, not the "
                   "Trade Advisor's decision). Run it again to compare it with the current method.")
    blend_models = summary.get("blend", config["models"])
    if summary.get("auto_selected"):
        st.success(f"**Blend chosen on the validation period:** {', '.join(blend_models)} "
                   f"(from {', '.join(config['models'])}).")
        selection = frame(out / "selection.parquet")
        if not selection.empty:
            with st.expander("Why these models?", expanded=False):
                st.caption("Next-day rank IC on the validation period, its t-statistic (≥ 2: unlikely to be "
                           "luck), and the IC summed over the holding period (must stay positive). Models that "
                           "pass are added one by one, best first, only while the blend's IC improves.")
                st.dataframe(selection, hide_index=True, width="stretch", column_config={
                    "ic": st.column_config.NumberColumn("IC next day", format="%+.4f"),
                    "t_stat": st.column_config.NumberColumn("t-stat", format="%.1f"),
                    "ic_ir": st.column_config.NumberColumn("IC / std", format="%.2f"),
                    "holding_ic": st.column_config.NumberColumn("IC over holding period", format="%.3f"),
                    "skill": st.column_config.CheckboxColumn("Passes filter"),
                    "selected": st.column_config.CheckboxColumn("In blend"),
                    "decision": st.column_config.TextColumn("Decision", width="large"),
                })
    st.caption(f"Models: {', '.join(blend_models)} · {config.get('method', config.get('style', ''))} · "
               f"period {config['split']} · rebalance every {config['rebalance_every']} day(s) · costs "
               f"{config['cost_bps']} bps + {config.get('fee_per_trade', 0):g} per trade · interest on cash: "
               f"{config.get('cash_interest', 'none')} · IC summed over the "
               f"holding period {summary['ic_used']:.4f} (next day: {summary['ic_validation']:+.4f})")
    if summary["ic_used"] == 0:
        st.warning("The blend showed no skill on the validation period, so expected returns are zero and the "
                   "optimiser only minimises risk.")

    table = pd.DataFrame(summary["strategies"]).T.loc[strategies].reset_index(names="Portfolio")
    table["Portfolio"] = table["Portfolio"].replace({"optimised": "optimised (blend)"} if singles else {})
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "annual_return": st.column_config.NumberColumn("Return / year (net)", format="percent"),
        "gross_annual_return": st.column_config.NumberColumn("Return / year (before costs)", format="percent"),
        "annual_volatility": st.column_config.NumberColumn("Volatility", format="percent"),
        "sharpe": st.column_config.NumberColumn("Sharpe (net)", format="%.2f"),
        "max_drawdown": st.column_config.NumberColumn("Max drawdown", format="percent"),
        "total_return": st.column_config.NumberColumn("Total return", format="percent"),
        "turnover_per_year": st.column_config.NumberColumn("Turnover / year", format="%.1fx",
                                                           help="Traded value per year as a multiple of the "
                                                                "portfolio (buying and selling count separately)."),
        "cost_per_year": st.column_config.NumberColumn("Costs / year", format="percent",
                                                       help="percentage costs + fixed fees, as a share of the value"),
        "trades_per_year": st.column_config.NumberColumn("Trades / year", format="%.0f"),
    })
    if not summary.get("relative"):
        st.info("No benchmark in this backtest. To compare with the S&P 500 or a world ETF: save SPY / URTH on the "
                "Data page → 📏 Benchmarks, then choose them under *Compare with* on the New backtest tab and "
                "run it again.")
    if summary.get("relative"):
        st.markdown(f"**Against the benchmarks** ({summary['period']['start']} → {summary['period']['end']}, "
                    f"{summary['period']['days']} trading days, after costs)")
        rel = pd.DataFrame(summary["relative"])
        rel = rel[~rel["portfolio"].isin(singles)]
        st.dataframe(rel, hide_index=True, width="stretch", column_config={
            "excess_return": st.column_config.NumberColumn("Excess return / year", format="percent"),
            "beta": st.column_config.NumberColumn("Beta", format="%.2f",
                                                  help="1 = moves like the benchmark; 0 = unrelated"),
            "alpha": st.column_config.NumberColumn("Alpha / year", format="percent",
                                                   help="return not explained by beta x benchmark"),
            "correlation": st.column_config.NumberColumn("Correlation", format="%.2f"),
            "tracking_error": st.column_config.NumberColumn("Tracking error", format="percent"),
            "information_ratio": st.column_config.NumberColumn("Information ratio", format="%.2f",
                                                               help="excess return / tracking error"),
            "up_capture": st.column_config.NumberColumn("Up capture", format="percent"),
            "down_capture": st.column_config.NumberColumn("Down capture", format="percent"),
            "days_beating": st.column_config.NumberColumn("Days ahead", format="percent"),
        })
        if config.get("style") == "long_short":
            st.caption("A long-short portfolio is market-neutral by design (beta ≈ 0), so it is not meant to "
                       "track an index; compare its Sharpe ratio and alpha rather than its return.")
        st.caption("One year is a short test: a difference of a few percent a year between two portfolios with "
                   "~15% volatility is well within luck.")
    extra = summary["optimised"]
    if "end_value" in extra:
        c = st.columns(5)
        c[4].metric("Interest on cash", f"{extra.get('interest_earned', 0):,.0f}",
                    help="Accrued daily, paid monthly. With the ECB rate: 0 before mid-2022 (Trade Republic did "
                         "not pass on negative rates).")
        c[0].metric("Optimised: start → end", f"{extra['end_value']:,.0f}",
                    f"{extra['end_value'] / extra['start_value'] - 1:+.1%} from {extra['start_value']:,.0f}")
        c[1].metric("Costs paid (percentage + fees)", f"{extra['fees_paid']:,.0f}")
        c[2].metric("Average cash", f"{extra['average_cash']:.0%}")
        c[3].metric("Trades / year", f"{summary['strategies']['optimised'].get('trades_per_year', 0):.0f}")
    c = st.columns(3)
    c[0].metric("Average positions", f"{extra['average_positions']:.0f}")
    c[1].metric("Predicted volatility", f"{extra['predicted_volatility']:.1%}")
    c[2].metric("Realised volatility", f"{extra['realised_volatility']:.1%}")

    if singles:
        st.markdown("### What each model adds")
        st.caption("Every model run alone through the same Trade Advisor, costs and rebalancing as the blend. A "
                   "blend that beats each of its parts means the models help each other; a model that does "
                   "better alone may be diluting the blend, or may just have been lucky this year.")
        rows = []
        for model in ["optimised", *singles]:
            stats = summary["strategies"][model]
            ic = summary.get("ic_single", {}).get(model, {})
            rows.append({"Model": "blend" if model == "optimised" else model,
                         "End value": float(daily[f"{model}_value"].iloc[-1]) if f"{model}_value" in daily else
                         float(daily["value"].iloc[-1]),
                         "Return / year": stats["annual_return"], "Sharpe": stats["sharpe"],
                         "Max drawdown": stats["max_drawdown"], "Costs / year": stats["cost_per_year"],
                         "IC next day (valid)": ic.get("next_day", summary["ic_validation"]),
                         "IC over holding period (valid)": ic.get("holding_period", summary["ic_used"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "End value": st.column_config.NumberColumn(format="%.0f"),
            "Return / year": st.column_config.NumberColumn(format="percent"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Max drawdown": st.column_config.NumberColumn(format="percent"),
            "Costs / year": st.column_config.NumberColumn(format="percent"),
            "IC next day (valid)": st.column_config.NumberColumn(format="%+.4f"),
            "IC over holding period (valid)": st.column_config.NumberColumn(format="%.4f",
                                                                            help="what the Trade Advisor uses"),
        })
        as_blend = daily.rename(columns=lambda c: "blend" + c[len("optimised"):] if c.startswith("optimised_") else c)
        show(charts.wealth(as_blend, ["blend", *singles], "net"))
        with st.form("reblend"):
            st.markdown("**Blend a different set** with the same settings (period, costs, rebalancing, limits)")
            c = st.columns([3, 2, 1])
            subset = c[0].multiselect("Models", singles, default=singles, label_visibility="collapsed")
            new_name = c[1].text_input("Name", "", placeholder="empty = models", label_visibility="collapsed")
            if c[2].form_submit_button("▶ Run", type="primary") and subset:
                cfg = PortfolioConfig(**{k: v for k, v in config.items() if k in PortfolioConfig.__dataclass_fields__})
                cfg.models, cfg.each_model = subset, False
                cfg.name = new_name.strip() or f"{'_'.join(subset)}_{cfg.method[:5]}_{cfg.rebalance_every}d"
                launch(cfg)
                st.rerun()

    value_scale = scale_picker("backtest_value_scale", label="Value axis")
    left, right = st.columns(2)
    with left:
        show(charts.y_scale(charts.wealth(daily, strategies, "net"), value_scale))
    with right:
        show(charts.y_scale(charts.wealth(daily, strategies, "gross"), value_scale))
    left, right = st.columns(2)
    with left:
        show(charts.portfolio_drawdowns(daily, strategies))
    with right:
        show(charts.predicted_vs_realised_risk(daily))
    left, right = st.columns(2)
    with left:
        turnover = daily.set_index("date")["optimised_turnover"]
        show(charts.bar(turnover[turnover > 0], "Optimised: share of the portfolio traded at each rebalance",
                        y_title="turnover"))
    with right:
        show(charts.lines({"positions": daily.set_index("date")["positions"]}, "Optimised: number of positions",
                          "positions"))

    weights = frame(out / "weights.parquet")
    if not weights.empty:
        dates = sorted(weights["date"].unique())
        day = st.select_slider("Holdings on", options=dates, value=dates[-1],
                               format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
        held = weights[weights["date"] == day].set_index("ticker")["weight"]
        biggest = held.abs().nlargest(30).index
        show(charts.holdings_bar(held.loc[biggest], f"Largest positions on {pd.Timestamp(day).date()} "
                                                    f"({len(held)} in total)"))
