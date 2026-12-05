"""Shared Streamlit pieces: page setup, the experiment picker, status tables, cached loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from stockml.timefmt import format_duration

from stockml.dashboard import loaders

RUNS_DIR = Path("runs")

STAGE_ICONS = {"queued": "⏳", "loading data": "📥", "training": "🏋️", "done": "✅",
               "stopped": "⏹️", "skipped": "⏭️", "failed": "❌", "crashed": "💥", "starting": "⏳"}


def page_setup(title: str, icon: str = "📈", caption: str | None = None) -> None:
    st.set_page_config(page_title=f"{title} · DeepTrader", page_icon=icon, layout="wide")
    st.title(f"{icon} {title}")
    if caption:
        st.caption(caption)


def pick_experiment(sidebar: bool = True) -> Path | None:
    """Experiment selector, shared by all pages (the choice is kept when switching pages).

    Defaults to the experiment chosen most recently, e.g. the one just started on the
    Train page; otherwise to the newest one.
    """
    experiments = loaders.list_experiments(RUNS_DIR)
    where = st.sidebar if sidebar else st
    if not experiments:
        st.info("No experiments yet. Create a dataset on the **Data** page, then start training on the "
                "**Train** page.")
        return None
    names = [p.name for p in experiments]
    current = st.session_state.get("experiment")
    index = names.index(current) if current in names else 0
    choice = where.selectbox("Experiment", names, index=index, help="Newest first. Folders in runs/.")
    st.session_state["experiment"] = choice
    return RUNS_DIR / choice


def pick_models(exp_dir: Path, label: str = "Models", key: str = "models") -> list[str]:
    """Sidebar multiselect over the finished models of an experiment."""
    status = loaders.run_status(exp_dir)
    if status.empty:
        return []
    available = status[status["state"] == "done"]["model"].tolist()
    default = [m for m in (st.session_state.get(key) or available) if m in available] or available
    chosen = st.sidebar.multiselect(label, available, default=default, key=f"{key}_widget")
    st.session_state[key] = chosen
    return chosen


def status_table(status: pd.DataFrame) -> None:
    """The per-model progress table used on Home and Monitor (empty cells = not applicable yet)."""
    table = status.copy()
    formats = {"train loss": "{:.4f}", "valid rank IC": "{:+.4f}", "best valid rank IC": "{:+.4f}",
               "elapsed_s": "{}", "left_s": "≤ {}"}
    for column, fmt in formats.items():
        as_time = column in ("elapsed_s", "left_s")
        table[column] = table[column].map(lambda v: "" if pd.isna(v) else
                                          fmt.format(format_duration(v) if as_time else v))
    table["progress"] = table["progress"] * 100
    if not table["error"].any():
        table = table.drop(columns="error")
    st.dataframe(
        table.rename(columns={"elapsed_s": "time used", "left_s": "time left"}),
        hide_index=True, width="stretch", height=35 * (len(table) + 1) + 3,  # all rows, no scrolling
        column_config={
            "progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=100, format="%.0f%%"),
            "time left": st.column_config.TextColumn(help="Until the maximum number of epochs; early stopping "
                                                          "usually ends training sooner."),
        },
    )


@st.cache_data(show_spinner=False)
def cached_frame(path: str, mtime: float) -> pd.DataFrame:  # mtime busts the cache when the file changes
    return loaders.read_frame(Path(path))


def frame(path: Path) -> pd.DataFrame:
    return cached_frame(str(path), path.stat().st_mtime) if path.exists() else pd.DataFrame()


def show(fig, **kwargs) -> None:
    st.plotly_chart(fig, width="stretch", theme="streamlit", **kwargs)


def scale_picker(key: str, options: tuple[str, ...] = ("linear", "log"), default: str = "linear",
                 label: str = "Y axis") -> str:
    """A small linear / log (/ zoom) switch for charts; remembered per key."""
    labels = {"linear": "linear", "log": "log", "zoom": "zoom on validation"}
    choice = st.segmented_control(label, list(options), default=default, key=key, format_func=labels.get,
                                  help="log: see small changes when values span a wide range (if a curve "
                                       "goes to 0 or below, it is shown as the distance above its lowest "
                                       "value). zoom: fit the axis to the validation curve.")
    return choice or default


def currency_controls(columns, preset: dict, help_home: str, help_cost: str, key: str) -> tuple[str, float]:
    """'Your currency' and its conversion cost; warns when the exchange rate isn't saved yet.

    Returns (home currency or "" for no conversion, fx cost in bps).
    """
    from stockml.data import fx

    options = ["", *fx.CURRENCIES]
    default = preset.get("home_currency", "")
    missing = False
    if default and default != "USD":
        try:
            fx.rate("USD", default)
        except FileNotFoundError:          # don't block the page: count in dollars until it is saved
            default, missing = "", preset.get("home_currency")
    home = columns[0].selectbox("Your currency", options, index=options.index(default),
                                format_func=lambda c: c or "the stocks' (USD)", help=help_home, key=f"{key}_home")
    fx_cost = columns[1].number_input("Currency conversion (bps)", 0.0, 200.0, float(preset.get("fx_cost_bps", 0.0)),
                                      help=help_cost, key=f"{key}_fxcost", disabled=home in ("", "USD"))
    if home and home != "USD":
        try:
            rate = fx.rate("USD", home)
            columns[2].caption(f"Exchange rate saved up to {rate.index.max():%Y-%m-%d} "
                               f"({rate.iloc[-1]:.4f} {home} per USD).")
        except FileNotFoundError:
            columns[2].warning(f"Save the exchange rate {fx.pair('USD', home)} on the Data page "
                               "(📏 Benchmarks → Yahoo) first.")
    if missing and not home:
        columns[2].caption(f"Counting in dollars: to count in {missing}, save the exchange rate "
                           f"{fx.pair('USD', missing)} on the Data page (📏 Benchmarks → Yahoo).")
    return home, fx_cost


GROWTH_MODES = {"fixed": "cash rate + a fixed premium", "history": "the stocks' own past average",
                "none": "none: only the models' ranking"}


def growth_controls(columns, help_premium: str, help_rate: str, help_cash: str, key: str,
                    default: str = "fixed") -> tuple[str, float, float]:
    """Expected market growth and the cash cap: (equity_premium, premium_rate, max_cash).

    Without growth, stocks are expected to earn 0 on average while cash earns interest, so
    the optimiser stays in cash unless the models' edge beats the interest rate.
    """
    mode = columns[0].selectbox("Stocks are expected to grow by", list(GROWTH_MODES), format_func=GROWTH_MODES.get,
                                index=list(GROWTH_MODES).index(default), key=f"{key}_growth",
                                help=help_premium + ". The models only rank stocks against each other; without "
                                     "this the optimiser assumes the average stock earns nothing while cash earns "
                                     "interest, and keeps your money in cash.")
    rate = columns[1].number_input("Premium above cash (% per year)", 0.0, 20.0, 5.0, step=0.5,
                                   key=f"{key}_premium", disabled=mode != "fixed",
                                   help=help_rate + ". Long-run history: 3-6% a year (Dimson, Marsh & Staunton).") / 100
    most_cash = columns[2].number_input("Most in cash (%)", 0.0, 100.0, 100.0, step=5.0, key=f"{key}_max_cash",
                                        help=help_cash + ". 100 = the optimiser may hold any amount of cash; "
                                             "5 = stay at least 95% invested (the risk limit is relaxed if needed)."
                                        ) / 100
    return mode, rate, most_cash


DISTRIBUTION_CHOICE_HELP = ("Listed best first by their score on the validation period: the negative log-likelihood "
                            "of what really happened under each model's forecast distribution (lower = the spread "
                            "and the fat tails fitted better). The first is the default.")


def distribution_label(model: str, nll: dict, ordered: list[str]) -> str:
    """'gru_t · best on validation (NLL -2.901)' for the risk-model pickers."""
    if model not in nll:
        return f"{model} · no validation score"
    best = ordered and ordered[0] == model
    return f"{model} · {'best on validation, ' if best else ''}NLL {nll[model]:.3f}"
