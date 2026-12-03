"""Build an optimised portfolio from the models' scores and backtest it."""

import json
import time
from dataclasses import fields

import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)
from stockml import jobs
from stockml.dashboard import charts, loaders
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
        "**How it works.** The scores of the chosen models are ranked and averaged each day. Each stock's "
        "expected return is then `IC × volatility × score` (Grinold's rule; IC is measured on the validation "
        "period). An optimiser picks the weights that maximise *expected return − risk aversion × risk − trading "
        "costs*. Risk comes from a factor model of how stocks move together. Details: Docs → Portfolio."
    )
    spec = {f.name: f for f in fields(PortfolioConfig)}
    defaults = PortfolioConfig()

    def help_of(name: str) -> str:
        return spec[name].metadata.get("help", "")

    with st.form("portfolio"):
        models = st.multiselect("Models to blend", rankers, default=[m for m in ("lightgbm", "gru", "cross_attention")
                                                                     if m in rankers] or rankers[:1],
                                help=help_of("models"))
        c = st.columns(4)
        style = c[0].selectbox("Style", ["long_only", "long_short"], help=help_of("style"))
        split = c[1].selectbox("Period", ["test", "valid"], help=help_of("split"))
        rebalance_every = c[2].number_input("Rebalance every (days)", 1, 60, defaults.rebalance_every, help=help_of("rebalance_every"))
        cost_bps = c[3].number_input("Cost (bps per trade)", 0.0, 100.0, defaults.cost_bps, help=help_of("cost_bps"))
        c = st.columns(4)
        max_weight = c[0].number_input("Max weight per stock", 0.001, 1.0, 0.10, format="%.3f",
                                       help=help_of("max_weight"))
        risk_aversion = c[1].number_input("Risk aversion", 0.0, 1000.0, defaults.risk_aversion,
                                          help=help_of("risk_aversion"))
        smoothing = c[2].number_input("Signal smoothing (half-life, days)", 0.0, 60.0, 0.0,
                                      help=help_of("smoothing_halflife"))
        gross = c[3].number_input("Gross exposure (long_short)", 0.5, 4.0, defaults.gross_exposure,
                                  help=help_of("gross_exposure"))
        c = st.columns(4)
        vol_source = c[0].selectbox("Volatility from", ["realized", *with_distribution], help=help_of("vol_source"))
        risk_model = c[1].selectbox("Risk model", ["pca", *(["factorvae"] if has_factorvae else [])],
                                    help=help_of("risk_model"))
        ic_text = c[2].text_input("IC (empty = measured)", "", help=help_of("ic"))
        confidence = c[3].checkbox("Use MC-dropout confidence", False, help=help_of("confidence"))
        name = st.text_input("Name", f"{'_'.join(models[:3]) or 'portfolio'}_{style}")
        submitted = st.form_submit_button("▶ Run backtest", type="primary")

    if submitted:
        if not models:
            st.error("Choose at least one model.")
        else:
            out = exp_dir / "portfolios" / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "progress.json").write_text(json.dumps({"state": "starting", "done": 0, "total": 1}))
            args = ["-m", "stockml.portfolio", "--exp-dir", str(exp_dir), "--name", name, "--models", *models,
                    "--style", style, "--split", split, "--rebalance-every", str(rebalance_every),
                    "--cost-bps", str(cost_bps), "--max-weight", str(max_weight),
                    "--risk-aversion", str(risk_aversion), "--smoothing-halflife", str(smoothing),
                    "--gross-exposure", str(gross), "--vol-source", vol_source, "--risk-model", risk_model]
            if ic_text.strip():
                args += ["--ic", ic_text.strip()]
            if confidence:
                args.append("--confidence")
            jobs.launch(args, out / "run.log")
            st.session_state["portfolio"] = name
            st.success(f"Backtest **{name}** started. Progress and results are on the **Results** tab.")
            time.sleep(1)
    st.caption("Daily rebalancing with 1000 stocks takes a few minutes (one optimisation per day); weekly "
               "rebalancing is 5x faster but wastes most of a 1-day signal. From a terminal: `python -m stockml.portfolio --help`.")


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
    current = st.session_state.get("portfolio")
    name = st.selectbox("Portfolio", portfolios, index=portfolios.index(current) if current in portfolios else 0)
    out = exp_dir / "portfolios" / name
    progress_of(name)
    summary = loaders.read_json(out / "summary.json")
    if not summary:
        st.stop()
    config = loaders.read_json(out / "config.json", {})
    daily = frame(out / "daily.parquet")
    strategies = list(summary["strategies"])

    st.caption(f"Models: {', '.join(config['models'])} · {config['style']} · period {config['split']} · "
               f"rebalance every {config['rebalance_every']} day(s) · costs {config['cost_bps']} bps · "
               f"IC used {summary['ic_used']:.4f} (validation: {summary['ic_validation']:+.4f})")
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
        "cost_per_year": st.column_config.NumberColumn("Costs / year", format="percent"),
    })
    extra = summary["optimised"]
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
