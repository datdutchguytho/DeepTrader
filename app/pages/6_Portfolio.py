"""Build an optimised portfolio from the models' scores and backtest it."""

import json
import time
from dataclasses import fields

import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)
from stockml import jobs
from stockml.dashboard import charts, loaders
from stockml.data import benchmarks as bench
from stockml.dashboard.ui import frame, page_setup, pick_experiment, show
from stockml.portfolio.config import PortfolioConfig

page_setup("Portfolio", "💼", "From scores to weights: blend models, turn scores into expected returns, and "
                             "let an optimiser trade them off against risk and costs. Not investment advice.")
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

tab_new, tab_results = st.tabs(["⚙️ New portfolio", "📈 Results"])

# --------------------------------------------------------------------------- form --
with tab_new:
    st.markdown(
        "**How it works.** The backtest replays the **Optimiser** (page 7) on every rebalance day: it starts with "
        "your budget in cash, asks the Optimiser what to hold given the holdings and cash of that day, trades "
        "whole shares at the close and pays the percentage costs and the fixed fee per trade. In between, the "
        "holdings just move with the prices. So what you test here is exactly what the Optimiser would advise. "
        "Details: Docs → Portfolio."
    )
    spec = {f.name: f for f in fields(PortfolioConfig)}
    defaults = PortfolioConfig()

    def help_of(name: str) -> str:
        return spec[name].metadata.get("help", "")

    saved = bench.list_benchmarks()
    available = saved["ticker"].tolist() if not saved.empty else []
    if not available:
        st.info("To compare with the S&P 500 or a world ETF, first save SPY / URTH / ACWI on the **Data** page "
                "→ **📏 Benchmarks** tab; they then appear under *Compare with* below.")

    with st.form("portfolio_form"):
        models = st.multiselect("Models to blend", rankers, default=[m for m in ("lightgbm", "gru", "cross_attention")
                                                                     if m in rankers] or rankers[:1],
                                help=help_of("models"))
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
        cost_bps = c[1].number_input("Cost (bps of trade value)", 0.0, 200.0, defaults.cost_bps,
                                     help=help_of("cost_bps"))
        fee = c[2].number_input("Fixed fee per trade", 0.0, 100.0, defaults.fee_per_trade, help=help_of("fee_per_trade"))
        min_trade = c[3].number_input("Skip trades below", 0.0, 1e6, defaults.min_trade, step=50.0,
                                      help=help_of("min_trade"))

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
        name = name.strip() or f"{'_'.join(models[:3]) or 'portfolio'}_{method[:5]}_{rebalance_every}d"
        if not models:
            st.error("Choose at least one model.")
        elif method == "probabilistic" and not with_distribution:
            st.error("The probabilistic method needs a distribution model (e.g. garch) in this experiment.")
        else:
            out = exp_dir / "portfolios" / name
            out.mkdir(parents=True, exist_ok=True)
            for old in ("summary.json", "error.txt"):
                (out / old).unlink(missing_ok=True)
            (out / "progress.json").write_text(json.dumps({"state": "starting", "done": 0, "total": 1}))
            args = ["-m", "stockml.portfolio", "--exp-dir", str(exp_dir), "--name", name, "--models", *models,
                    "--split", split, "--last-days", str(last_days), "--rebalance-every", str(rebalance_every),
                    "--method", method, "--budget", str(budget), "--cost-bps", str(cost_bps),
                    "--fee-per-trade", str(fee), "--min-trade", str(min_trade), "--max-volatility", str(max_vol),
                    "--max-cvar", str(max_cvar), "--max-weight", str(max_weight), "--candidates", str(candidates),
                    "--risk-model", risk_model,
                    "--allow-cash" if allow_cash else "--no-allow-cash",
                    "--whole-shares" if whole_shares else "--no-whole-shares",
                    "--confidence" if confidence else "--no-confidence"]
            if method == "probabilistic":
                args += ["--vol-model", vol_model]
                if mean_model != "blended scores":
                    args += ["--mean-model", mean_model]
            if benchmark_choice:
                args += ["--benchmarks", *benchmark_choice]
            jobs.launch(args, out / "run.log")
            st.session_state["selected_portfolio"] = name
            st.success(f"Backtest **{name}** started. Progress and results are on the **Results** tab.")
            time.sleep(1)
    st.caption("Monthly rebalancing over a year = 12 decisions (seconds). Daily = 252 decisions: a few minutes, "
               "longer with the probabilistic method. From a terminal: `python -m stockml.portfolio --help`.")


# ------------------------------------------------------------------------ results --
@st.fragment(run_every=3)
def progress_of(name: str) -> None:
    out = exp_dir / "portfolios" / name
    progress = loaders.read_json(out / "progress.json", {})
    state = progress.get("state", "?")
    if state == "done":
        return
    if state == "failed":
        st.error((out / "error.txt").read_text() if (out / "error.txt").exists() else "Failed; see the log.")
    else:
        done_, total = progress.get("done", 0), max(progress.get("total", 1), 1)
        st.progress(done_ / total, text=f"Running: rebalance {done_}/{total}")
    st.code(jobs.tail(out / "run.log", 12) or "starting ...", language=None)


with tab_results:
    portfolios = loaders.list_portfolios(exp_dir)
    if not portfolios:
        st.info("No portfolios yet: create one on the first tab.")
        st.stop()
    current = st.session_state.get("selected_portfolio")
    name = st.selectbox("Portfolio", portfolios, index=portfolios.index(current) if current in portfolios else 0)
    out = exp_dir / "portfolios" / name
    progress_of(name)
    summary = loaders.read_json(out / "summary.json")
    if not summary:
        st.stop()
    config = loaders.read_json(out / "config.json", {})
    daily = frame(out / "daily.parquet")
    strategies = list(summary["strategies"])

    if "method" not in config:
        st.warning("This portfolio was made with an older version (percentages, no fixed fees, not the "
                   "Optimiser's decision). Run it again to compare it with the current method.")
    st.caption(f"Models: {', '.join(config['models'])} · {config.get('method', config.get('style', ''))} · "
               f"period {config['split']} · rebalance every {config['rebalance_every']} day(s) · costs "
               f"{config['cost_bps']} bps + {config.get('fee_per_trade', 0):g} per trade · IC summed over the "
               f"holding period {summary['ic_used']:.4f} (next day: {summary['ic_validation']:+.4f})")
    if summary["ic_used"] == 0:
        st.warning("The blend showed no skill on the validation period, so expected returns are zero and the "
                   "optimiser only minimises risk.")

    table = pd.DataFrame(summary["strategies"]).T.reset_index(names="Portfolio")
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
                "Data page → 📏 Benchmarks, then choose them under *Compare with* on the New portfolio tab and "
                "run it again.")
    if summary.get("relative"):
        st.markdown(f"**Against the benchmarks** ({summary['period']['start']} → {summary['period']['end']}, "
                    f"{summary['period']['days']} trading days, after costs)")
        rel = pd.DataFrame(summary["relative"])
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
        c = st.columns(4)
        c[0].metric("Optimised: start → end", f"{extra['end_value']:,.0f}",
                    f"{extra['end_value'] / extra['start_value'] - 1:+.1%} from {extra['start_value']:,.0f}")
        c[1].metric("Costs paid (percentage + fees)", f"{extra['fees_paid']:,.0f}")
        c[2].metric("Average cash", f"{extra['average_cash']:.0%}")
        c[3].metric("Trades / year", f"{summary['strategies']['optimised'].get('trades_per_year', 0):.0f}")
    c = st.columns(3)
    c[0].metric("Average positions", f"{extra['average_positions']:.0f}")
    c[1].metric("Predicted volatility", f"{extra['predicted_volatility']:.1%}")
    c[2].metric("Realised volatility", f"{extra['realised_volatility']:.1%}")

    left, right = st.columns(2)
    with left:
        show(charts.wealth(daily, strategies, "net"))
    with right:
        show(charts.wealth(daily, strategies, "gross"))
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
