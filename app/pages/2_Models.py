"""Models: every hyper-parameter of every model, explained, with presets and checks.

Settings are kept in data/model_settings.yaml (only values that differ from the
defaults). The Train page applies them on top of the chosen config file.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml import model_settings
from stockml.advice import check
from stockml.config import TrainConfig, config_from_dict
from stockml.dashboard.ui import page_setup
from stockml.data import datasets
from stockml.models.params import GROUPS, SPECS, Param, changed, count_parameters

page_setup("Models", "⚙️", "Set every model's hyper-parameters in one place. Each setting explains itself "
                          "(hover the ⓘ); changed values are marked. Saved settings are used by the Train page.")

# ------------------------------------------------------------------ state --
# "ms_work": the settings being edited (all models), "ms_saved": what is in the file.
if "ms_saved" not in st.session_state:
    st.session_state.ms_saved = model_settings.load()
    st.session_state.ms_work = {m: dict(v) for m, v in st.session_state.ms_saved.items()}
work: dict = st.session_state.ms_work
TRAIN_DEFAULTS = {name: getattr(TrainConfig(), name) for name in TrainConfig.__dataclass_fields__}


def wkey(model: str, name: str) -> str:
    return f"mp_{model}_{name}"


def own_key(model: str, name: str) -> str:
    return f"mp_{model}_own_{name}"


def load_into_widgets(model: str, values: dict) -> None:
    """Queue widget values (applied before the widgets are drawn on the next run)."""
    spec, train = SPECS[model], values.get("train", {})
    pending = {}
    for p in spec.params:
        if p.group == "Training" and spec.neural and p.name in TRAIN_DEFAULTS:
            pending[own_key(model, p.name)] = p.name in train
            pending[wkey(model, p.name)] = train.get(p.name, p.default)
        else:
            pending[wkey(model, p.name)] = values.get(p.name, p.default)
    st.session_state.ms_pending = pending


for k, v in st.session_state.pop("ms_pending", {}).items():
    st.session_state[k] = list(v) if isinstance(v, tuple) else v

# ------------------------------------------------------------- overview --
families = list(dict.fromkeys(s.family for s in SPECS.values()))


def describe_settings(values: dict) -> str:
    parts = [f"{k} {list(v) if isinstance(v, tuple) else v}" for k, v in values.items() if k != "train"]
    parts += [f"{k} {v} (own)" for k, v in (values.get("train") or {}).items()]
    return ", ".join(parts) or "defaults"


unsaved = work != st.session_state.ms_saved
with st.expander(f"All models at a glance{' · unsaved changes' if unsaved else ''}", expanded=False):
    st.dataframe(pd.DataFrame([{"family": s.family, "model": s.name, "what it is": s.summary,
                                "your settings": describe_settings(work.get(s.name, {}))}
                               for s in SPECS.values()]), hide_index=True, width="stretch")

# ------------------------------------------------------------- choose a model --
names = list(SPECS)
default = st.session_state.get("ms_model", "lstm")
model = st.selectbox("Model", names, index=names.index(default) if default in names else 0,
                     format_func=lambda m: f"{SPECS[m].family} · {m}"
                     + (" ✱" if work.get(m) else ""),
                     help="✱ = has settings that differ from the defaults.")
st.session_state.ms_model = model
spec = SPECS[model]

# Another model was chosen: fill its widgets from the settings being edited. (Streamlit forgets
# the state of widgets that were not drawn, so this is needed on every switch.)
if st.session_state.get("ms_current") != model:
    st.session_state.ms_current = model
    load_into_widgets(model, work.get(model, {}))
    st.rerun()

top = st.columns([3, 1])
top[0].markdown(f"**{spec.summary}**")
if top[1].button("📖 How it works", width="stretch"):
    st.switch_page("pages/9_Docs.py", query_params={"doc": spec.doc})

# ------------------------------------------------------------------ presets --
if spec.presets or spec.params:
    st.markdown("###### Presets")
    cols = st.columns(len(spec.presets) + 1)
    for col, (label, values) in zip(cols, spec.presets.items()):
        if col.button(label, key=f"preset_{model}_{label}", width="stretch",
                      help="Sets every setting of this model: the preset's values, the defaults for the rest."):
            load_into_widgets(model, values)
            st.rerun()
    if cols[-1].button("↺ Reset to defaults", key=f"reset_{model}", width="stretch",
                       disabled=not work.get(model)):
        load_into_widgets(model, {})
        st.rerun()

if not spec.params:
    st.info("This model has no settings: it simply averages each stock's past returns.")


# ------------------------------------------------------------------ widgets --
def help_text(p: Param) -> str:
    bits = [p.help, ""]
    shown = list(p.default) if isinstance(p.default, tuple) else ("none" if p.default is None else p.default)
    bits.append(f"Default: {shown}.")
    if p.min is not None and p.kind in ("int", "float", "optional_int"):
        bits.append(f"Allowed: {p.min:g} to {p.max:g}.")
    return "  \n".join(bits).strip()


def widget(p: Param, column, disabled: bool = False):
    key, label = wkey(model, p.name), p.name.replace("_", " ")
    if key not in st.session_state:
        st.session_state[key] = list(p.default) if isinstance(p.default, tuple) else p.default
    kw = dict(key=key, help=help_text(p), disabled=disabled)
    if p.kind == "choice":
        return column.selectbox(label, p.choices, **kw)
    if p.kind == "bool":
        return column.checkbox(label, **kw)
    if p.kind == "lags":
        value = column.multiselect(label, list(range(0, 60)), **kw)
        return tuple(sorted(value))
    if p.kind == "optional_int":
        if st.session_state[key] is None:
            st.session_state[key] = 0
        value = column.number_input(label, min_value=0, max_value=int(p.max), step=1,
                                    **{**kw, "help": kw["help"] + "  \n0 = all days."})
        return int(value) or None
    if p.kind == "int":
        return int(column.number_input(label, min_value=int(p.min) if p.min is not None else None,
                                       max_value=int(p.max) if p.max is not None else None, step=1, **kw))
    if p.kind == "float":
        step = p.step or (max(abs(p.default), 1e-6) / 2 if p.log else 0.01)
        return float(column.number_input(label, min_value=p.min, max_value=p.max, step=float(step),
                                         format="%g", **kw))
    return column.text_input(label, **kw)


def marker(p: Param, value, column) -> None:
    default = list(p.default) if isinstance(p.default, tuple) else p.default
    now = list(value) if isinstance(value, tuple) else value
    if now != default:
        column.caption(f":orange[● changed] · default {'none' if default is None else default}")
    else:
        column.caption("default")


values: dict = {}
own_train: dict = {}
groups = [g for g in GROUPS if any(p.group == g for p in spec.params)]
if groups:
    tabs = st.tabs(groups)
    for tab, group in zip(tabs, groups):
        params = [p for p in spec.params if p.group == group]
        with tab:
            if group == "Training" and spec.neural:
                st.caption("Each setting is **shared** by default: the value on the Train page, used by all "
                           "neural networks. Switch one on to give this model its own value, e.g. a smaller "
                           "batch for a model that needs much memory.")
                for p in params:
                    c = st.columns([1.3, 2, 2])
                    own = c[0].toggle(f"own {p.name.replace('_', ' ')}", key=own_key(model, p.name),
                                      help=f"Off = the shared value from the Train page (default {p.default}).")
                    value = widget(p, c[1], disabled=not own)
                    if own:
                        own_train[p.name] = value
                        c[2].caption(f":orange[● own value for {model}] · shared default {p.default}")
                    else:
                        c[2].caption("uses the shared value")
                continue
            cols = st.columns(3)
            for i, p in enumerate(params):
                col = cols[i % 3]
                values[p.name] = widget(p, col)
                marker(p, values[p.name], col)

new = changed(spec, values)
if own_train:
    new["train"] = own_train
if new:
    work[model] = new
else:
    work.pop(model, None)

# ------------------------------------------------------------------ checks --
st.divider()
left, right = st.columns([3, 2])
with left:
    st.markdown("###### Checks")
    table = datasets.list_datasets()
    ready = table[table["status"] == "ready"] if not table.empty else table
    sizes = {f"{r['name']} ({int(r['tickers'])} stocks × {int(r['days'])} days)": (int(r["tickers"]), int(r["days"]))
             for _, r in ready.iterrows()} if not ready.empty else {}
    sizes["custom size"] = None
    which = st.selectbox("Check against", list(sizes), key="ms_check_data",
                         help="Rules of thumb depend on the amount of data (memory, overfitting, ...).")
    if sizes[which] is None:
        c = st.columns(2)
        n_stocks = int(c[0].number_input("stocks", 1, 10_000, 100, key="ms_n_stocks"))
        n_days = int(c[1].number_input("days", 50, 20_000, 2500, key="ms_n_days"))
    else:
        n_stocks, n_days = sizes[which]
    try:
        cfg = config_from_dict({"models": {model: work.get(model, {})}})
        advice = [a for a in check(cfg, n_stocks, n_days)
                  if a.topic != "data" and not a.message.startswith("None of the chosen")]
    except (ValueError, TypeError) as error:
        advice = []
        st.error(f"Invalid settings: {error}")
    ICONS = {"error": "⛔", "warning": "⚠️", "tip": "💡"}
    if not advice:
        st.success("Nothing to report for these settings.", icon="✅")
    for a in advice:
        st.markdown(f"{ICONS[a.level]} {a.message}")
    st.caption("The data-split checks (and those across models) appear on the Train page.")
with right:
    if spec.neural:
        st.markdown("###### Size")
        if st.button("Count the network's weights", key=f"count_{model}"):
            with st.spinner("Building the network…"):
                n = count_parameters(model, work.get(model, {}), n_stocks=n_stocks)
                d = count_parameters(model, {}, n_stocks=n_stocks)
            if n is None:
                st.error("Could not build the network with these settings (see the checks).")
            else:
                st.metric("Trainable weights", f"{n:,}", f"{(n / d - 1):+.0%} vs defaults" if d else None,
                          delta_color="off")
                st.caption(f"Training examples: ~{int((n_days - 20) * 0.7) * n_stocks:,} (stock-days). Far "
                           "more weights than examples / 10 tends to overfit noisy returns.")

# ------------------------------------------------------------------- save --
st.divider()
unsaved = work != st.session_state.ms_saved
c = st.columns([1, 1, 3])
if c[0].button("💾 Save settings", type="primary", disabled=not unsaved, width="stretch"):
    model_settings.save(work)
    st.session_state.ms_saved = {m: dict(v) for m, v in work.items()}
    st.toast("Saved. The Train page now uses these settings.", icon="💾")
    st.rerun()
if c[1].button("Discard changes", disabled=not unsaved, width="stretch"):
    st.session_state.ms_work = {m: dict(v) for m, v in st.session_state.ms_saved.items()}
    st.session_state.ms_current = None
    st.rerun()
c[2].caption(("**Unsaved changes.** " if unsaved else "All changes saved. ")
             + f"Stored in `{model_settings.PATH}` (only values that differ from the defaults). "
               "The Train page applies them on top of the chosen config file.")
if st.session_state.ms_saved:
    with st.expander("Saved settings file"):
        st.code(model_settings.PATH.read_text(encoding="utf-8") if model_settings.PATH.exists() else "", language="yaml")

# ------------------------------------------------------------------ tuning --
st.divider()
st.subheader("🎯 Find good settings automatically")
import json  # noqa: E402
import time  # noqa: E402

from stockml import jobs, tuning  # noqa: E402
from stockml.dashboard import loaders  # noqa: E402
from stockml.dashboard.ui import RUNS_DIR  # noqa: E402

try:
    space = tuning.search_space(model)
except ValueError:
    space = {}
experiments = [p for p in loaders.list_experiments(RUNS_DIR) if (p / "config.json").exists()]
if not space:
    st.caption(f"{model} has no settings worth searching.")
elif not experiments:
    st.caption("Tuning uses the data of an experiment: train one on the Train page first.")
else:
    st.caption(f"Random search over {', '.join(f'`{n}`' for n in space)}: every trial trains {model} on an "
               "experiment's training period and is judged by its **validation** rank IC (the test period is "
               "never looked at). Trial 1 is the current settings, so you see what tuning gains, and the result "
               "says how much of the gain luck alone would explain. Docs → Walk-forward testing → Tuning.")
    names = [p.name for p in experiments]
    current = st.session_state.get("experiment")
    c = st.columns([3, 1, 1, 1])
    exp_name = c[0].selectbox("Data and settings of experiment", names,
                              index=names.index(current) if current in names else 0, key="tune_exp")
    exp_dir = RUNS_DIR / exp_name
    n_trials = c[1].number_input("Trials", 2, 500, 20, key="tune_trials")
    minutes = c[2].number_input("Time limit (min, 0 = none)", 0, 10_000, 0, key="tune_minutes")
    with c[3]:
        st.write("")
        start = st.button("▶ Start tuning", type="primary", width="stretch", key="tune_start")
    root = exp_dir / "tuning"
    if start:
        out = root / f"{model}_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=True)
        pid = jobs.launch(["-m", "stockml.tuning", "--exp-dir", str(exp_dir), "--model", model,
                           "--trials", str(int(n_trials)), "--max-minutes", str(minutes), "--out", str(out)],
                          out / "run.log")
        (out / "job.json").write_text(json.dumps({"pid": pid}), encoding="utf-8")
        st.session_state["tune_run"] = out.name
        st.session_state[f"tune_pick_{model}_{exp_name}"] = out.name      # show the new run
        st.rerun()
    runs = sorted((p for p in root.glob(f"{model}_*") if p.is_dir()), reverse=True) if root.exists() else []
    if runs:
        chosen = st.session_state.get("tune_run")
        run = st.selectbox("Tuning run", [p.name for p in runs],
                           index=[p.name for p in runs].index(chosen) if chosen in [p.name for p in runs] else 0,
                           key=f"tune_pick_{model}_{exp_name}")
        out = root / run

        @st.fragment(run_every=3)
        def tuning_progress():
            info = loaders.read_json(out / "status.json", {})
            pid = loaders.read_json(out / "job.json", {}).get("pid")
            state = info.get("state", "starting")
            if state in ("done", "failed"):
                if st.session_state.get(f"tune_seen_{run}") != state:
                    st.session_state[f"tune_seen_{run}"] = state
                    st.rerun(scope="app")
                return
            if pid and not jobs.is_alive(pid):
                st.warning("This tuning run stopped before it finished; the trials so far are shown below.")
                return
            total = int(info.get("trials", n_trials))
            done = int(info.get("done", 0))
            cols = st.columns([5, 1])
            cols[0].progress(done / max(total, 1), text=f"{state}: trial {min(done + 1, total)} of {total}")
            if cols[1].button("⏹ Stop", key=f"tune_stop_{run}", width="stretch"):
                jobs.stop(pid)
                st.rerun(scope="app")

        tuning_progress()
        rows = []
        if (out / "trials.jsonl").exists():
            rows = [json.loads(line) for line in (out / "trials.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            table = pd.DataFrame([{"trial": "1 (current)" if r["trial"] == 0 else str(r["trial"] + 1),
                                   "valid rank IC": r.get("valid_rank_ic"), "t-stat": r.get("valid_t"),
                                   "seconds": r.get("seconds"), **r["settings"], "error": r.get("error", "")}
                                  for r in rows])
            table = table.sort_values("valid rank IC", ascending=False, na_position="last")
            if not table["error"].astype(bool).any():
                table = table.drop(columns="error")
            best = loaders.read_json(out / "best.json", {})
            if best:
                gain_vs_avg = best["valid_rank_ic"] - best["average_rank_ic"]
                m = st.columns(4)
                m[0].metric("Current settings", f"{best['current_rank_ic']:+.4f}" if best.get("current_rank_ic")
                            is not None else "–", help="validation rank IC")
                m[1].metric("Best trial", f"{best['valid_rank_ic']:+.4f}",
                            delta=f"{best['valid_rank_ic'] - (best.get('current_rank_ic') or 0):+.4f}",
                            help="validation rank IC of the best settings")
                m[2].metric("Best minus average", f"{gain_vs_avg:+.4f}")
                m[3].metric("Expected from luck", f"{best['luck_gain']:+.4f}",
                            help="How far the best of this many trials beats their average by chance alone "
                                 "(expected maximum, as for the deflated Sharpe ratio).")
                if best["trial"] == 0:
                    st.info("The current settings were the best: nothing to change.")
                elif gain_vs_avg > best["luck_gain"]:
                    st.success("The best settings beat the others by more than luck would explain. Use them, "
                               "then train again and check the **test** period.")
                else:
                    st.warning("The best settings beat the others by no more than luck would. The model is "
                               "not sensitive to these settings on this data; keeping the current ones is fine.")
                if best["trial"] != 0 and st.button(f"Use the best settings for {model}", key=f"tune_use_{run}"):
                    from stockml.models.params import flatten
                    work[model] = changed(spec, flatten(best["params"]))
                    load_into_widgets(model, work[model])
                    st.toast("Loaded into the form above. Save to keep them.", icon="🎯")
                    st.rerun()
            st.dataframe(table, hide_index=True, width="stretch", column_config={
                "valid rank IC": st.column_config.NumberColumn(format="%+.4f"),
                "t-stat": st.column_config.NumberColumn(format="%.1f"),
                "seconds": st.column_config.NumberColumn(format="%.0f")})
        with st.expander("Log"):
            log = out / "run.log"
            st.code(log.read_text(encoding="utf-8")[-5000:] if log.exists() else "", language=None)
