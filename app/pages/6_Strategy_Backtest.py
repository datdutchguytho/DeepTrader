"""Strategy Backtest: replay the Trade Advisor's decisions over a past period, in money."""

import json
import shutil
import time
from dataclasses import fields

import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)
from stockml import jobs
from stockml.dashboard import charts, loaders
from stockml.timefmt import format_duration
from stockml.data import benchmarks as bench
from stockml.dashboard import ui
from stockml.dashboard.ui import frame, page_setup, pick_experiment, scale_picker, show
from stockml.portfolio.backtest import ALWAYS_COMPARE, benchmark_in_money, luck as luck_figures, seconds_left, write_progress
from stockml.portfolio import overfitting
from stockml.portfolio.config import PortfolioConfig, estimated_seconds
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
with_distribution, distribution_nll = loaders.distribution_models_by_validation(exp_dir)
has_factorvae = (exp_dir / "factorvae" / "test_risk_extras.npz").exists()
rankers = [m for m in done if m not in ("ewma_vol", "garch")]


def launch(cfg: PortfolioConfig) -> None:
    """Start the backtest in the background. Its progress shows on the New backtest tab; the
    Results tab lists it once it has finished."""
    out = exp_dir / "portfolios" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    for old in ("summary.json", "error.txt"):
        (out / old).unlink(missing_ok=True)
    write_progress(out, "starting", 0, 1)
    # listed on the Progress panel at once, not only once the background process has started
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    pid = jobs.launch(["-m", "stockml.portfolio", "--exp-dir", str(exp_dir), *cfg.to_cli()], out / "run.log")
    (out / "job.json").write_text(json.dumps({"pid": pid}), encoding="utf-8")
    st.session_state.setdefault("watched_portfolios", []).append(cfg.name)


def state_of(name: str) -> str:
    """done | failed | running | stopped (the process ended without finishing)."""
    out = exp_dir / "portfolios" / name
    if (out / "summary.json").exists():
        return "done"
    progress = loaders.read_json(out / "progress.json", {})
    if progress.get("state") == "failed" or (out / "error.txt").exists():
        return "failed"
    pid = loaders.read_json(out / "job.json", {}).get("pid")
    if pid and not jobs.is_alive(pid) and time.time() - progress.get("updated", 0) > 10:
        return "stopped"
    return "running"


def finish_text(progress: dict) -> str:
    """' · about 1 h 20 min left, done around 13:05' (measured pace; '~' while still estimated)."""
    left = seconds_left(progress)
    if left is None:
        return ""
    finish = pd.Timestamp.now() + pd.Timedelta(seconds=left)
    day = "" if finish.date() == pd.Timestamp.now().date() else finish.strftime(" %a")
    rough = "" if progress.get("per_step") else " (rough estimate until a few decisions are done)"
    if left < 30:
        return " · almost done"
    return f" · about {format_duration(left)} left, done around{day} {finish:%H:%M}{rough}"


def luck_check(who: str, e: dict, spy) -> None:
    """How much of the result rests on one day or one stock (see backtest.luck)."""
    net = daily[f"{who}_net"].to_numpy()
    lk = luck_figures(net)
    day = daily["date"].iloc[lk["best_day"]]
    stock = daily[f"{who}_best_stock"].iloc[lk["best_day"]] if f"{who}_best_stock" in daily else ""
    st.markdown("##### How much of this is luck?")
    c = st.columns(4)
    c[0].metric("Return", f"{lk['total_return']:+.0%}")
    c[1].metric("Without the best day", f"{lk['without_best_day']:+.0%}",
                help="The same backtest with its single best day set to zero.")
    c[2].metric("Without the best 5 days", f"{lk['without_best_5_days']:+.0%}",
                help="With its 5 best days set to zero (out of ~252 in a year).")
    c[3].metric("Best day", f"{net[lk['best_day']]:+.1%}", f"{pd.Timestamp(day):%d %b %Y}"
                + (f" · mostly {stock}" if stock else ""), delta_color="off")
    spy_total = float(spy.iloc[-1]) / e["start_value"] - 1 if spy is not None else None
    share = 1 - (1 + lk["without_best_day"]) / (1 + lk["total_return"]) if lk["total_return"] > 0 else 0
    verdict = []
    if lk["total_return"] > 0 and share > 0.3:
        verdict.append(f"**{share:.0%} of the growth came from one day.** That is a lucky hit, not something "
                       "to expect again")
    if spy_total is not None and lk["without_best_5_days"] < spy_total:
        verdict.append(f"without its 5 best days it is behind SPY ({spy_total:+.0%})")
    winners, losers = e.get("top_winners", {}), e.get("top_losers", {})
    if winners:
        made = e["end_value"] - e["start_value"]
        top, money = next(iter(winners.items()))
        if made > 0 and money / made > 0.3:
            verdict.append(f"{top} alone made {money:,.0f} of the {made:,.0f} profit ({money / made:.0%})")
        st.caption("Made the most: " + ", ".join(f"{k} {v:+,.0f}" for k, v in winners.items())
                   + (" · lost the most: " + ", ".join(f"{k} {v:+,.0f}" for k, v in losers.items()) if losers else ""))
    if verdict:
        text = "; ".join(verdict)
        st.warning(text[0].upper() + text[1:] + ". Judge the strategy on the return without those days and on the "
                   "*after all trials* chance above, not on the headline number.")
    else:
        st.caption("No single day or stock carries the result: a better sign than a high return alone.")


@st.fragment(run_every=2)
def progress_panel() -> None:
    """Every backtest of this experiment that is running or did not finish, refreshed every 2 seconds.
    When one that was started in this session finishes, the page reloads so the Results tab has it."""
    names = loaders.list_portfolios(exp_dir)
    states = {n: state_of(n) for n in names}
    watched = st.session_state.get("watched_portfolios", [])
    finished = [n for n in watched if states.get(n) in ("done", "failed", "stopped")]
    if finished:
        st.session_state["watched_portfolios"] = [n for n in watched if n not in finished]
        st.session_state["finished_portfolios"] = st.session_state.get("finished_portfolios", []) + finished
        if any(states[n] == "done" for n in finished):
            st.session_state["selected_portfolio"] = next(n for n in finished if states[n] == "done")
        st.rerun(scope="app")
    for n in st.session_state.get("finished_portfolios", []):
        if states.get(n) == "done":
            st.success(f"**{n}** is done: see the **📈 Results** tab.", icon="✅")
    active = [n for n in names if states[n] != "done"]
    if not active:
        if not st.session_state.get("finished_portfolios"):
            st.caption("Nothing running. Started backtests show their progress here; the Results tab shows "
                       "them when they are done.")
        return
    for n in active:
        out = exp_dir / "portfolios" / n
        progress = loaders.read_json(out / "progress.json", {})
        state = states[n]
        box = st.container(border=True)
        head = box.columns([5, 1])
        if state == "running":
            done_, total = progress.get("done", 0), max(progress.get("total", 1), 1)
            label = progress.get("label", "")
            text = (f"**{n}**: preparing (loading forecasts and risk models) ..."
                    if progress.get("state") in ("starting", "preparing") else
                    f"**{n}**: decision {done_}/{total}" + (f" ({label})" if label else "")
                    + (f", {format_duration(progress['elapsed'])}" if progress.get("elapsed") else "")
                    + finish_text(progress))
            head[0].progress(min(done_ / total, 1.0), text=text)
            if head[1].button("⏹ Stop", key=f"stop_{n}", width="stretch"):
                jobs.stop_process(loaders.read_json(out / "job.json", {}).get("pid"))
                write_progress(out, "failed", 0, 1)
                (out / "error.txt").write_text("Stopped by you.", encoding="utf-8")
                st.rerun()
        else:
            message = ((out / "error.txt").read_text(encoding="utf-8") if (out / "error.txt").exists() else
                       "The process ended without finishing (the dashboard or computer was restarted?).")
            head[0].error(f"**{n}** {'failed' if state == 'failed' else 'stopped'}: {message}")
            if head[1].button("🗑 Remove", key=f"remove_{n}", width="stretch",
                              help="Delete this unfinished backtest's folder."):
                shutil.rmtree(out, ignore_errors=True)
                st.rerun()
        with box.expander("Log", expanded=state == "failed"):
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

    # Outside the form: these two change which settings are shown below.
    c = st.columns(2)
    broker = c[0].selectbox("Broker (fills in costs and interest)", list(BROKERS), key="broker",
                            help="Trade Republic: €1 per order, the trading venue's spread, ECB deposit rate on cash.")
    method = c[1].radio("Method", ["deterministic", "probabilistic"], horizontal=True, key="bt_method",
                        help=help_of("method") + ". Deterministic: one expected return and a volatility limit "
                             "(fast). Probabilistic: simulated outcomes from a risk model and a limit on the loss "
                             "in the worst 5% (slower, uses the fat tails).")
    preset = BROKERS[broker]
    if preset.get("note"):
        st.caption(preset["note"])
    probabilistic = method == "probabilistic"
    # not shown for the other method: their defaults (unused by it)
    max_vol, max_cvar, mean_model = defaults.max_volatility, defaults.max_cvar, "blended scores"
    vol_model = with_distribution[0] if with_distribution else ""

    with st.form("portfolio_form"):
        with st.container(border=True):
            st.markdown("**1 · Models** — which forecasts drive the portfolio")
            models = st.multiselect("Models to blend", rankers,
                                    default=[m for m in ("lightgbm", "gru", "cross_attention") if m in rankers]
                                    or rankers[:1], help=help_of("models"))
            c = st.columns(3)
            auto_select = c[0].checkbox("Choose the blend automatically (validation period)", False,
                                        help=help_of("auto_select") + ". The chosen models and the reasons are "
                                             "shown on the Results tab. Only the validation period is used, so "
                                             "the test period stays an honest check.")
            each_model = c[1].checkbox("Also test each model alone", True,
                                       help=help_of("each_model") + ". One extra backtest per model.")
            confidence = c[2].checkbox("MC-dropout confidence", False, help=help_of("confidence"))
            weighting = {"ic": "by validation skill", "equal": "equally"}
            blend_weights = st.columns(3)[0].selectbox("Weigh the models", list(weighting), format_func=weighting.get,
                                                       help=help_of("blend_weights"))

        with st.container(border=True):
            st.markdown("**2 · Period and comparison** — when, how often, against what")
            c = st.columns(4)
            split = c[0].selectbox("Period", ["test", "valid"], help=help_of("split"))
            periods = {"last year (252 days)": 252, "whole period": 0, "last 6 months (126 days)": 126,
                       "last 3 months (63 days)": 63}
            last_days = periods[c[1].selectbox("Backtest", list(periods), help=help_of("last_days"))]
            frequencies = {"monthly (21 days)": 21, "weekly (5 days)": 5, "daily": 1, "quarterly (63 days)": 63}
            rebalance_every = frequencies[c[2].selectbox("Rebalance", list(frequencies),
                                                         help=help_of("rebalance_every"))]
            benchmark_choice = c[3].multiselect("Compare with (benchmarks)", available,
                                                default=[t for t in ("SPY", "URTH") if t in available],
                                                help=help_of("benchmarks") + ". SPY is always added when saved.")

        with st.container(border=True):
            st.markdown("**3 · Money, costs and interest** — filled in by the broker above")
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
                                          help="Only used with 'fixed rate'.") / 100
            delisting = c[2].number_input("Delisting return (%)", -100.0, 50.0, defaults.delisting_return * 100,
                                          step=5.0, help=help_of("delisting_return")) / 100
            with c[3]:
                whole_shares = st.checkbox("Whole shares", defaults.whole_shares, help=help_of("whole_shares"))
            home_currency, fx_cost = ui.currency_controls(st.columns(4), preset, help_of("home_currency"),
                                                          help_of("fx_cost_bps"), key=f"bt_{broker}")

        with st.container(border=True):
            st.markdown("**4 · Market view and cash** — how much stocks are expected to earn versus cash")
            equity_premium, premium_rate, max_cash = ui.growth_controls(
                st.columns(4), help_of("equity_premium"), help_of("premium_rate"), help_of("max_cash"), "bt")
            allow_cash = st.checkbox("Allow cash", defaults.allow_cash, help=help_of("allow_cash"))

        with st.container(border=True):
            st.markdown(f"**5 · Risk and limits** — {method} method")
            c = st.columns(4)
            if probabilistic:
                max_cvar = c[0].number_input("Max loss in worst 5% per holding period", 0.002, 0.5,
                                             defaults.max_cvar, format="%.3f",
                                             help=help_of("max_cvar") + ". Scale it with the rebalancing: ~3% for "
                                                  "weekly, ~5-8% for monthly is comparable to 20% annual volatility.")
                vol_model = c[1].selectbox("Volatility and tails from", with_distribution or ["(none)"],
                                           format_func=lambda m: ui.distribution_label(m, distribution_nll,
                                                                                       with_distribution),
                                           help=help_of("vol_model") + ". " + ui.DISTRIBUTION_CHOICE_HELP)
                mean_options = ["blended scores"] + [m for m in with_distribution
                                                     if m in ("gru_t", "factorvae", "chronos")]
                mean_model = c[2].selectbox("Expected returns from", mean_options,
                                            help=help_of("mean_model") + ". Blended scores = the models in section "
                                                 "1, chosen and weighted on validation: usually the best.")
            else:
                max_vol = c[0].number_input("Max volatility (annual)", 0.01, 1.0, defaults.max_volatility,
                                            format="%.2f", help=help_of("max_volatility"))
            risk_model = c[3].selectbox("Co-movement from", ["pca", *(["factorvae"] if has_factorvae else [])],
                                        help=help_of("risk_model"))
            c = st.columns(4)
            max_weight = c[0].number_input("Max weight per stock", 0.01, 1.0, defaults.max_weight, format="%.2f",
                                           help=help_of("max_weight") + ". Lower = one lucky or unlucky stock "
                                                "moves the result less.")
            candidates = c[1].number_input("Stocks considered", 10, 2000, defaults.candidates, step=50,
                                           help=help_of("candidates") + (". The probabilistic method gets much "
                                                                         "slower with more: 200-300 is plenty."
                                                                         if probabilistic else ""))

        c = st.columns([3, 1])
        name = c[0].text_input("Name", "", placeholder="empty = models, method and rebalancing")
        with c[1]:
            st.write("")
            submitted = st.form_submit_button("▶ Run backtest", type="primary", use_container_width=True)

    if submitted:
        name = name.strip() or (f"auto_{method[:5]}_{rebalance_every}d" if auto_select else
                                f"{'_'.join(models[:3]) or 'portfolio'}_{method[:5]}_{rebalance_every}d")
        if not models:
            st.error("Choose at least one model.")
        elif method == "probabilistic" and not with_distribution:
            st.error("The probabilistic method needs a distribution model (e.g. garch) in this experiment.")
        else:
            pending = PortfolioConfig(
                name=name, models=models, auto_select=auto_select, split=split, last_days=last_days, benchmarks=benchmark_choice,
                each_model=each_model, rebalance_every=rebalance_every, method=method, budget=budget,
                cost_bps=cost_bps, fee_per_trade=fee, max_volatility=max_vol, max_cvar=max_cvar,
                max_weight=max_weight, allow_cash=allow_cash, cash_interest=cash_interest, cash_rate=cash_rate,
                max_cash=max_cash, equity_premium=equity_premium, premium_rate=premium_rate,
                home_currency=home_currency, fx_cost_bps=fx_cost, delisting_return=delisting,
                whole_shares=whole_shares, candidates=int(candidates),
                vol_model=vol_model if method == "probabilistic" else "",
                mean_model=mean_model if method == "probabilistic" and mean_model != "blended scores" else "",
                risk_model=risk_model, confidence=confidence, min_trade=min_trade, blend_weights=blend_weights)
            if estimated_seconds(pending) > 2 * 3600:
                st.session_state["bt_pending"] = pending      # ask first: see below
            else:
                launch(pending)
    pending = st.session_state.get("bt_pending")
    if pending is not None:
        seconds = estimated_seconds(pending)
        portfolios = 1 + (len(pending.models) if pending.each_model and len(pending.models) > 1 else 0)
        st.warning(
            f"**This backtest may take about {format_duration(seconds)}** (rough estimate). The models are "
            f"already trained; the time goes into building the portfolio at every decision: "
            f"{portfolios} portfolio(s) × every {pending.rebalance_every} days, each choosing among "
            f"{pending.candidates:,} stocks" + (f" with {pending.scenarios:,} simulated outcomes"
                                                if pending.method == "probabilistic" else "") + ". "
            "Faster: **Stocks considered 200** (the default; the best-ranked stocks, and the chosen ones are "
            "almost always among them; ~50x faster than 2000), untick *Also test each model alone*, or use "
            "the deterministic method.")
        c = st.columns([1, 1, 3])
        if c[0].button("Run anyway", key="bt_run_anyway"):
            del st.session_state["bt_pending"]
            launch(pending)
        if c[1].button("Change settings", key="bt_change"):
            del st.session_state["bt_pending"]
            st.rerun()
    st.caption("Monthly rebalancing over a year = 12 decisions (seconds). Daily = 252 decisions: a few minutes, "
               "longer with the probabilistic method; each model tested alone adds the same again. From a "
               "terminal: `python -m stockml.portfolio --help`.")

    st.markdown("#### Progress")
    progress_panel()

    # a new blend from the models of an earlier backtest that tested each model alone
    finished = [n for n in loaders.list_portfolios(exp_dir) if state_of(n) == "done"]
    with_singles = [n for n in finished
                    if loaders.read_json(exp_dir / "portfolios" / n / "summary.json", {}).get("models_alone")]
    if with_singles:
        with st.expander("Blend a different set of models, with the settings of an earlier backtest"):
            source = st.selectbox("Settings from", with_singles,
                                  help="Period, costs, rebalancing and limits are copied from this backtest.")
            singles_of = loaders.read_json(exp_dir / "portfolios" / source / "summary.json")["models_alone"]
            with st.form("reblend"):
                c = st.columns([3, 2, 1])
                subset = c[0].multiselect("Models", singles_of, default=singles_of)
                new_name = c[1].text_input("Name", "", placeholder="empty = models")
                c[2].markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
                go_ = c[2].form_submit_button("▶ Run", type="primary", width="stretch")
            if go_ and subset:
                config = loaders.read_json(exp_dir / "portfolios" / source / "config.json")
                cfg = PortfolioConfig(**{k: v for k, v in config.items() if k in PortfolioConfig.__dataclass_fields__})
                cfg.models = [m for m in subset if m in singles_of]
                cfg.auto_select, cfg.each_model = False, len(cfg.models) > 1
                cfg.name = new_name.strip() or f"{'_'.join(cfg.models)}_{cfg.method[:5]}_{cfg.rebalance_every}d"
                launch(cfg)
                st.rerun()


# ------------------------------------------------------------------------ results --
MONEY_COLUMNS = ("value", "fees", "interest", "positions", "cash_share", "ex_ante_vol", "top10_share",
                 "best_stock", "best_stock_gain")


def as_portfolios(daily: pd.DataFrame) -> pd.DataFrame:
    """The blend's columns under the name ``blend`` (``optimised_net`` -> ``blend_net``,
    ``positions`` -> ``blend_positions``), like every model tested alone."""
    out = daily.rename(columns=lambda c: "blend" + c[len("optimised"):] if c.startswith("optimised_") else c)
    for c in MONEY_COLUMNS:
        if c in out and f"blend_{c}" not in out:
            out[f"blend_{c}"] = out[c]
    return out


with tab_results:
    names = loaders.list_portfolios(exp_dir)
    states = {n: state_of(n) for n in names}
    portfolios = [n for n in names if states[n] == "done"]
    running = [n for n in names if states[n] == "running"]
    if running:
        st.info(f"Still running: {', '.join(running)}. Its progress is on the **⚙️ New backtest** tab; it "
                "appears here when it is done.", icon="⏳")
    if not portfolios:
        st.info("No finished backtests yet: start one on the first tab.")
        st.stop()
    current = st.session_state.get("selected_portfolio")
    name = st.selectbox("Backtest", portfolios, index=portfolios.index(current) if current in portfolios else 0)
    st.session_state["selected_portfolio"] = name
    out = exp_dir / "portfolios" / name
    summary = loaders.read_json(out / "summary.json")
    config = loaders.read_json(out / "config.json", {})
    daily = as_portfolios(frame(out / "daily.parquet"))
    singles = summary.get("models_alone", [])
    for model, why in (summary.get("skipped_alone") or {}).items():
        st.caption(f"**{model}** was not tested alone: {why}, after this backtest's start. Forecast the whole "
                   "period (a larger *max_days* for Chronos/Kronos) to compare it.")
    benchmarks = summary.get("benchmarks", [])
    simple = [k for k in summary["strategies"] if k not in singles and k not in benchmarks and k != "optimised"]
    strategies = {("blend" if k == "optimised" else k): v for k, v in summary["strategies"].items()}
    extras = {("blend" if k == "optimised" else k): v for k, v in summary.get("extras", {}).items()} or \
        {"blend": summary["optimised"]}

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
    weights = summary.get("blend_weights")
    blend_label = ", ".join(f"{m} {weights[m]:.0%}" for m in blend_models if m in weights) if weights else \
        ", ".join(blend_models)
    st.caption(f"Blend of {blend_label}{' (weighted by validation skill)' if weights else ''} · "
               f"{config.get('method', config.get('style', ''))} · "
               f"period {config['split']} · rebalance every {config['rebalance_every']} day(s) · costs "
               f"{config['cost_bps']} bps + {config.get('fee_per_trade', 0):g} per trade · interest on cash: "
               f"{config.get('cash_interest', 'none')} · IC summed over the "
               f"holding period {summary['ic_used']:.4f} (next day: {summary['ic_validation']:+.4f})")
    if summary["ic_used"] == 0:
        st.warning("The blend showed no skill on the validation period, so expected returns are zero and the "
                   "optimiser only minimises risk.")

    # ------------------------------------------------ which portfolios to show --
    everything = ["blend", *singles, *simple, *benchmarks]
    describe = {"blend": f"blend ({len(blend_models)} model{'s' if len(blend_models) > 1 else ''})",
                "top": "top (equal weights, blended signal)", "equal_weight": "equal weight (all stocks)"}
    # top and equal weight are simple yardsticks, off by default: with a small budget, equal weight
    # buys every stock (thousands of fixed fees on day 1) and squashes the charts.
    shown = st.pills("Show", everything, selection_mode="multi",
                     default=[n for n in everything if n not in simple], key=f"show_{name}",
                     format_func=lambda n: describe.get(n, f"{n} alone" if n in singles else n),
                     help="Click to switch a portfolio on or off in every table and chart below. The models "
                          "*alone* went through the same Trade Advisor, costs and rebalancing as the blend. "
                          "*top* and *equal weight* are simple yardsticks, off at first: equal weight buys every "
                          "stock, so with a fixed fee per trade it pays thousands of fees on the first day.")
    shown = [n for n in everything if n in (shown or [])]
    if not singles:
        st.caption("This backtest did not test each model alone. Tick *Also test each model alone* on the New "
                   "backtest tab to see every model's curves next to the blend.")
    if not shown:
        st.info("Switch on at least one portfolio above.")
        st.stop()
    traded = [n for n in shown if f"{n}_positions" in daily]       # blend and models alone

    # ---------------------------------------------------------------- tables --
    ic_single = summary.get("ic_single", {})
    # Deflated Sharpe: recomputed with every trial so far on this period (later trials count too)
    tried = overfitting.trials(exp_dir, config.get("split"))
    deflated = {n: overfitting.deflate(daily[f"{n}_net"], daily["date"], tried) for n in shown if n not in benchmarks}
    rows = []
    for n in shown:
        stats = {}
        for key, value in strategies[n].items():            # the chances right after the Sharpe ratio
            stats[key] = value
            if key == "sharpe":
                stats["psr"], stats["dsr"] = deflated.get(n, {}).get("psr"), deflated.get(n, {}).get("dsr")
        ic = ic_single.get(n, {}) if n in singles else (
            {"next_day": summary["ic_validation"], "holding_period": summary["ic_used"]} if n == "blend" else {})
        rows.append({"Portfolio": describe.get(n, f"{n} alone" if n in singles else n),
                     "End value": float(config.get("budget", 1.0)) * float((1 + daily[f"{n}_net"]).prod()),
                     **stats, "ic_next": ic.get("next_day"), "ic_hold": ic.get("holding_period")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "End value": st.column_config.NumberColumn(format="%.0f", help="start money × growth after costs"),
        "annual_return": st.column_config.NumberColumn("Return / year (net)", format="percent"),
        "gross_annual_return": st.column_config.NumberColumn("Return / year (before costs)", format="percent"),
        "annual_volatility": st.column_config.NumberColumn("Volatility", format="percent"),
        "sharpe": st.column_config.NumberColumn("Sharpe (net)", format="%.2f"),
        "psr": st.column_config.ProgressColumn(
            "Chance of real skill", format="percent", min_value=0.0, max_value=1.0,
            help="Probabilistic Sharpe ratio: chance that the true Sharpe is above 0, given the number of days "
                 "and how skewed and fat-tailed the returns are."),
        "dsr": st.column_config.ProgressColumn(
            "… after all trials", format="percent", min_value=0.0, max_value=1.0,
            help="Deflated Sharpe ratio: the same chance, but against the best Sharpe you'd expect by luck from "
                 "all the portfolios tried on this period (every backtest, every model alone, top, equal "
                 "weight). Above 95%: hard to explain by luck."),
        "max_drawdown": st.column_config.NumberColumn("Max drawdown", format="percent"),
        "total_return": st.column_config.NumberColumn("Total return", format="percent"),
        "turnover_per_year": st.column_config.NumberColumn("Turnover / year", format="%.1fx",
                                                           help="Traded value per year as a multiple of the "
                                                                "portfolio (buying and selling count separately)."),
        "cost_per_year": st.column_config.NumberColumn("Costs / year", format="percent",
                                                       help="percentage costs + fixed fees, as a share of the value"),
        "trades_per_year": st.column_config.NumberColumn("Trades / year", format="%.0f"),
        "ic_next": st.column_config.NumberColumn("IC next day (valid)", format="%+.4f"),
        "ic_hold": st.column_config.NumberColumn("IC over holding period (valid)", format="%.4f",
                                                 help="what the Trade Advisor uses for expected returns"),
    })
    if deflated:
        n_trials = max(len(tried), 1)
        luck = next(iter(deflated.values()))["luck_sharpe"]
        st.caption(f"**{n_trials} portfolio(s) tried on the {config.get('split')} period** so far (deleting a "
                   f"backtest doesn't remove them). The best of that many without any skill would reach a Sharpe "
                   f"of about **{luck:.2f}** by luck alone; *… after all trials* is the chance of beating that. "
                   "Tune on the validation period and test once, so the test period's count stays low.")
        with st.expander(f"Trials on this period ({n_trials})"):
            st.dataframe(tried.assign(sharpe=tried["sr"] * 252 ** 0.5)[
                ["time", "backtest", "portfolio", "start", "end", "sharpe", "days"]].replace({"optimised": "blend"}),
                hide_index=True, width="stretch",
                column_config={"sharpe": st.column_config.NumberColumn("Sharpe (net, annual)", format="%.2f")})
    if singles:
        st.caption("A blend that beats each of its parts means the models help each other; a model that does "
                   "better alone may be diluting the blend, or may just have been lucky in this period.")

    if summary.get("relative"):
        rel = pd.DataFrame(summary["relative"])
        rel["portfolio"] = rel["portfolio"].replace({"optimised": "blend"})
        rel = rel[rel["portfolio"].isin(shown) & rel["benchmark"].isin(shown)]
        if not rel.empty:
            st.markdown(f"**Against the benchmarks** ({summary['period']['start']} → {summary['period']['end']}, "
                        f"{summary['period']['days']} trading days, after costs)")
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
            st.caption("One year is a short test: a difference of a few percent a year between two portfolios "
                       "with ~15% volatility is well within luck.")
    else:
        st.info("No benchmark in this backtest. To compare with the S&P 500 or a world ETF: save SPY / URTH on the "
                "Data page → 📏 Benchmarks, then choose them under *Compare with* on the New backtest tab and "
                "run it again.")

    survivors = summary.get("survivorship")
    if survivors and survivors["only_survivors"]:
        st.info(f"**Survivorship bias.** {survivors['verdict']}")
    elif survivors:
        lost = {("blend" if k == "optimised" else k): v for k, v in survivors.get("paid_out", {}).items() if v > 0}
        st.caption(f"**Survivorship.** {survivors['verdict']} Delisting return used: "
                   f"{survivors['delisting_return']:+.0%}."
                   + (" Paid out of positions that stopped trading: "
                      + ", ".join(f"{n} {v:,.0f}" for n, v in lost.items()) + "." if lost else ""))

    # ------------------------------------------------------ money of one portfolio --
    with_money = [n for n in traded if n in extras]
    if with_money:
        st.markdown("#### In money")
        who = st.segmented_control("Portfolio", with_money, default=with_money[0], key=f"money_{name}",
                                   format_func=lambda n: describe.get(n, f"{n} alone" if n in singles else n)) \
            or with_money[0]
        e = extras[who]
        c = st.columns(4)
        c[0].metric("Start → end", f"{e['end_value']:,.0f}",
                    f"{e['end_value'] / e['start_value'] - 1:+.1%} from {e['start_value']:,.0f}")
        c[1].metric("Costs paid (percentage + fees)", f"{e['fees_paid']:,.0f}")
        c[2].metric("Interest on cash", f"{e.get('interest_earned', 0):,.0f}",
                    help="Accrued daily, paid monthly. With the ECB rate: 0 before mid-2022 (Trade Republic did "
                         "not pass on negative rates).")
        c[3].metric("Trades / year", f"{strategies[who].get('trades_per_year', 0):.0f}")
        c = st.columns(4)
        c[0].metric("Average cash", f"{e['average_cash']:.0%}")
        c[1].metric("Average positions", f"{e['average_positions']:.0f}")
        c[2].metric("Predicted volatility", f"{e['predicted_volatility']:.1%}")
        c[3].metric("Realised volatility", f"{e['realised_volatility']:.1%}")
        spy = benchmark_in_money(daily, ALWAYS_COMPARE, e["start_value"], config.get("home_currency", ""),
                                 config.get("stock_currency", "USD"))
        if spy is None:
            st.caption(f"Save **{ALWAYS_COMPARE}** on the Data page → 📏 Benchmarks to see how this compares with "
                       "simply buying the S&P 500.")
        else:
            years = max(len(spy) / 252, 1 / 252)
            mine, theirs = e["end_value"] / e["start_value"], float(spy.iloc[-1]) / e["start_value"]
            c = st.columns(4)
            c[0].metric(f"Same money in {ALWAYS_COMPARE} (S&P 500)", f"{spy.iloc[-1]:,.0f}",
                        f"{theirs - 1:+.1%} from {e['start_value']:,.0f}",
                        help="The start money put in the S&P 500 ETF on the first day and held, no trades; "
                             "in the same currency as the portfolio.")
            c[1].metric(f"Difference with {ALWAYS_COMPARE}", f"{e['end_value'] - spy.iloc[-1]:+,.0f}",
                        f"{(mine - theirs) * 100:+.1f} percentage points",
                        help="End value of this portfolio minus the same money in SPY. Positive = beat it.")
            c[2].metric("Difference per year", f"{(mine ** (1 / years) - theirs ** (1 / years)) * 100:+.1f} pp",
                        help="Yearly growth of the portfolio minus that of SPY (compounded).")
            mine_path = daily[f"{who}_net"] if f"{who}_net" in daily else None
            if mine_path is not None:
                ahead = float((e["start_value"] * (1 + mine_path).cumprod().to_numpy() > spy.to_numpy()).mean())
                c[3].metric(f"Days ahead of {ALWAYS_COMPARE}", f"{ahead:.0%}",
                            help="Share of the days on which this portfolio was worth more than the same money "
                                 "in SPY (before interest on cash).")

        if f"{who}_net" in daily:
            luck_check(who, e, spy)

    # ---------------------------------------------------------------- charts --
    st.markdown("#### Charts")
    value_scale = scale_picker("backtest_value_scale", label="Value axis")
    left, right = st.columns(2)
    with left:
        show(charts.y_scale(charts.wealth(daily, shown, "net"), value_scale))
    with right:
        show(charts.y_scale(charts.wealth(daily, shown, "gross"), value_scale))
    left, right = st.columns(2)
    with left:
        show(charts.portfolio_drawdowns(daily, shown))
    with right:
        if traded:
            show(charts.predicted_vs_realised_risk(daily, traded))
    if traded:
        left, right = st.columns(2)
        with left:
            show(charts.portfolio_series(daily, traded, "turnover", "Share of the portfolio traded at each "
                                         "rebalance", "turnover", fmt=".0%", bars=True))
        with right:
            show(charts.portfolio_series(daily, traded, "positions", "Number of positions", "positions"))
        left, right = st.columns(2)
        with left:
            show(charts.portfolio_series(daily, traded, "cash_share", "Cash (share of the value)", "cash",
                                         fmt=".0%"))
        with right:
            show(charts.portfolio_series(daily, traded, "top10_share", "Share in the 10 largest positions",
                                         "share", fmt=".0%"))
        if len(traded) < len([n for n in ["blend", *singles] if n in shown]):
            st.caption("Positions, cash and risk of each model alone are saved since version 0.4.1: run this "
                       "backtest again to see them.")

    calibration = frame(out / "calibration.parquet") if (out / "calibration.parquet").exists() else pd.DataFrame()
    if not calibration.empty:
        calibration["portfolio"] = calibration["portfolio"].replace({"optimised": "blend"})
        mine = [n for n in traded if n in set(calibration["portfolio"])]
    if not calibration.empty and mine:
        st.markdown("#### Did the predictions come true?")
        st.caption("At every decision the Trade Advisor's outlook predicted the chance of a profit and the range "
                   "of outcomes until the next decision (with the advice's own risk model). Here they are next "
                   "to what happened. Honest forecasts lie on the diagonal, ~90% of outcomes fall inside the "
                   "5-95% range, and the percentile chart is flat.")
        rows = []
        for n in mine:
            part = calibration[calibration["portfolio"] == n]
            base = part["profit"].mean()
            climate = ((base - part["profit"]) ** 2).mean()
            rows.append({"Portfolio": describe.get(n, f"{n} alone" if n in singles else n),
                         "decisions": len(part), "predicted": part["p_profit"].mean(), "actual": base,
                         "inside": ((part["realised"] >= part["q05"]) & (part["realised"] <= part["q95"])).mean(),
                         "below": (part["realised"] < part["q05"]).mean(),
                         "skill": 1 - part["brier"].mean() / climate if climate > 0 else None})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "decisions": st.column_config.NumberColumn("Decisions", format="%d"),
            "predicted": st.column_config.NumberColumn("Predicted chance of profit (avg)", format="percent"),
            "actual": st.column_config.NumberColumn("Profitable periods", format="percent"),
            "inside": st.column_config.NumberColumn("Inside the 5-95% range", format="percent",
                                                    help="should be about 90%; less = the risk was understated"),
            "below": st.column_config.NumberColumn("Worse than the 5% worst case", format="percent",
                                                   help="should be about 5%; more = the tails are too thin"),
            "skill": st.column_config.NumberColumn(
                "Brier skill", format="%+.2f",
                help="How much better the chance of profit was than always saying the overall share of profitable "
                     "periods (1 − Brier / Brier of that). Above 0: the chances told good periods from bad.")})
        left, right = st.columns(2)
        with left:
            show(charts.calibration_reliability(calibration, mine))
        with right:
            show(charts.calibration_pit(calibration, mine))
        worst = max(rows, key=lambda r: r["below"])
        if len(calibration) / len(mine) >= 20 and worst["below"] > 0.10:
            st.warning(f"{worst['Portfolio']}: {worst['below']:.0%} of the outcomes were worse than the predicted "
                       "5% worst case, about twice as often as they should be. The risk model's tails are too thin: "
                       "try the probabilistic method with a distribution model (e.g. garch) for the volatility.")
    elif traded:
        st.caption("Backtests made before version 0.5.3 have no record of the predictions: run it again to check "
                   "them against what happened.")

    weights = frame(out / "weights.parquet")
    if not weights.empty:
        if "portfolio" not in weights:
            weights["portfolio"] = "optimised"
        weights["portfolio"] = weights["portfolio"].replace({"optimised": "blend"})
        options = [n for n in shown if n in set(weights["portfolio"])]
        if options:
            st.markdown("#### Holdings")
            c = st.columns([2, 3])
            whose = c[0].selectbox("Portfolio", options, key=f"holdings_{name}",
                                   format_func=lambda n: describe.get(n, f"{n} alone" if n in singles else n))
            mine = weights[weights["portfolio"] == whose]
            dates = sorted(mine["date"].unique())
            with c[1]:
                day = st.select_slider("Holdings on", options=dates, value=dates[-1],
                                       format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
            held = mine[mine["date"] == day].set_index("ticker")["weight"]
            biggest = held.abs().nlargest(30).index
            show(charts.holdings_bar(held.loc[biggest], f"{whose}: largest positions on "
                                                        f"{pd.Timestamp(day).date()} ({len(held)} in total)"))
