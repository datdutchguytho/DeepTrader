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
        st.code(model_settings.PATH.read_text() if model_settings.PATH.exists() else "", language="yaml")
