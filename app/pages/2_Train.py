"""Step 2: choose data, models and settings, then start an experiment.

Every setting shows its explanation (hover the ⓘ). The settings can come from a config
file in configs/ and can be saved back as one, so a run is always reproducible from the
command line with ``python -m stockml.run --config <file>``.
"""

import hashlib
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml import jobs, model_settings
from stockml.advice import check, merge_fixes
from stockml.config import (BacktestConfig, DataConfig, TrainConfig, config_from_dict, config_to_yaml,
                            describe, load_config, read_header)
from stockml.dashboard.ui import RUNS_DIR, page_setup
from stockml.data import datasets
from stockml.models.registry import ALL_MODELS, DESCRIPTIONS

page_setup("Train", "🏋️", "Step 2 of 3: pick a dataset and models, adjust settings, start. "
                             "Progress then appears on the Monitor page.")

# ------------------------------------------------------- 1. starting point --
st.subheader("1 · Start from a config file")
# Shipped configs first, from quickest to most realistic; then your own saved configs.
ORDER = ["quick_test.yaml", "synthetic.yaml", "us_stocks.yaml", "csv_example.yaml"]
config_files = sorted(Path("configs").glob("*.yaml"),
                      key=lambda p: (ORDER.index(p.name) if p.name in ORDER else len(ORDER), p.name))
config_path = st.selectbox(
    "Config file", config_files, format_func=lambda p: f"{p.name} — {read_header(p).splitlines()[0]}"
    if read_header(p) else p.name,
    help="A config file is a saved set of choices (data, models, settings). Pick the closest one; "
         "everything below can be changed.",
)
st.info(read_header(config_path) or "(no description in this file)", icon="📄")
base = load_config(config_path)
key = f"cfg_{config_path.name}"  # widgets reset when another config file is chosen

# Suggestions accepted with "Apply" on the previous run: write them into the widgets' state
# before the widgets are drawn (Streamlit does not allow changing a widget's value afterwards).
for widget_key, value in st.session_state.pop(f"{key}_pending", {}).items():
    st.session_state[widget_key] = value


def setting(section, cls, name: str, label: str | None = None, column=st):
    """One input widget for a config setting, with its explanation as help text."""
    spec = next(f for f in fields(cls) if f.name == name)
    value, help_text = getattr(section, name), spec.metadata.get("help", "")
    choices, label = spec.metadata.get("choices"), label or name.replace("_", " ")
    widget_key = f"{key}_{cls.__name__}_{name}"
    if choices:
        return column.selectbox(label, choices, index=choices.index(value), help=help_text, key=widget_key)
    if isinstance(value, bool):
        return column.checkbox(label, value, help=help_text, key=widget_key)
    if isinstance(value, int):
        return int(column.number_input(label, value=value, step=1, help=help_text, key=widget_key))
    if isinstance(value, float):
        return float(column.number_input(label, value=value, format="%g", help=help_text, key=widget_key))
    text = column.text_input(label, value or "", help=help_text, key=widget_key)
    return text.strip() or None


# ----------------------------------------------------------------- 2. data --
st.subheader("2 · Data")
table = datasets.list_datasets()
ready = table[table["status"] == "ready"]["name"].tolist() if not table.empty else []
options = ["saved dataset", "synthetic (generated on the fly)", "CSV file"]
default_source = {"dataset": 0, "synthetic": 1, "csv": 2}[base.data.source]
source = st.radio("Source", options, index=default_source, horizontal=True, key=f"{key}_source",
                  help="Saved datasets are made on the Data page. Synthetic data is generated from the "
                       "settings in the config file in a few seconds.")
data_values: dict = {}
if source == options[0]:
    if not ready:
        st.warning("No saved datasets yet: create one on the **Data** page first.")
        st.page_link("pages/1_Data.py", label="Go to Data", icon="🗂️")
        st.stop()
    wanted = base.data.dataset if base.data.dataset in ready else ready[0]
    if base.data.dataset and base.data.dataset not in ready:
        st.warning(f"This config uses the dataset **{base.data.dataset}**, which does not exist yet. "
                   "Download it on the Data page, or pick another one.")
    dataset = st.selectbox("Dataset", ready, index=ready.index(wanted), key=f"{key}_dataset")
    row = table.set_index("name").loc[dataset]
    st.caption(f"{row['tickers']} stocks, {row['days']} days, {row['start']} → {row['end']} ({row['source']})")
    data_values = {"source": "dataset", "dataset": dataset}
elif source == options[1]:
    data_values = {"source": "synthetic", "synthetic": vars(base.data.synthetic)}
    st.caption("Synthetic settings from the config file: " + ", ".join(
        f"{k} = {v}" for k, v in vars(base.data.synthetic).items()))
else:
    data_values = {"source": "csv", "csv_path": setting(base.data, DataConfig, "csv_path", "CSV path")}
    if not data_values["csv_path"] or not Path(data_values["csv_path"]).exists():
        st.warning("That CSV file does not exist. Tip: upload it on the **Data** page instead; it then "
                   "becomes a saved dataset.")
        st.stop()

c = st.columns([2, 1, 3])
data_values["feature_set"] = setting(base.data, DataConfig, "feature_set", "Features", column=c[0])
data_values["peer_groups"] = setting(base.data, DataConfig, "peer_groups", "Peer groups", column=c[1]) \
    if data_values["feature_set"] == "extended" else base.data.peer_groups
with c[2]:
    from stockml.data import features as feat_info
    st.caption(feat_info.FEATURE_SETS[data_values["feature_set"]] + ". Features → Docs → Data.")

with st.expander("How the days are split into train / validation / test", expanded=False):
    st.markdown("Models learn on the **train** period, pick their best epoch on the **validation** period, "
                "and are scored on the **test** period, which they never see during training. Either give "
                "fractions, or fixed end dates (which override the fractions).")
    c = st.columns(3)
    for i, name in enumerate(["lookback", "train_frac", "valid_frac", "train_end", "valid_end", "embargo_days",
                              "walk_forward_folds"]):
        data_values[name] = setting(base.data, DataConfig, name, column=c[i % 3])

# --------------------------------------------------------------- 3. models --
st.subheader("3 · Models")
chosen = st.multiselect("Models to train (in this order)", ALL_MODELS, default=list(base.models),
                        key=f"{key}_models", help="Each model runs in its own process, one after another.")
st.dataframe(pd.DataFrame({"model": chosen, "what it is": [DESCRIPTIONS.get(m, "") for m in chosen]}),
             hide_index=True, width="stretch")
saved = model_settings.load()
from_page = [m for m in chosen if saved.get(m)]
c = st.columns([3, 1])
c[0].caption(("Using your settings from the Models page for " + ", ".join(f"**{m}**" for m in from_page)
              + "; the other models use the config file's values." if from_page else
              "All models use the config file's values (nothing saved on the Models page).")
             + " Each model's own training settings (e.g. a smaller batch) override section 4.")
if c[1].button("⚙️ Edit on the Models page", width="stretch"):
    if chosen:
        st.session_state.ms_model = chosen[0]
    st.switch_page("pages/2_Models.py")
# the text area resets when the saved settings change
params_key = f"{key}_params_{'_'.join(chosen)}_{hashlib.md5(repr(saved).encode()).hexdigest()[:8]}"
with st.expander("Model hyper-parameters (YAML, for this run only)"):
    st.caption("The config file's values with the Models page's settings on top. Edit here for a one-off "
               "change; for settings you want to keep, use the Models page. `train:` inside a model = its own "
               "training settings.")
    params_text = st.text_area(
        "hyper-parameters", yaml.safe_dump(model_settings._plain(model_settings.apply(
            {m: base.models.get(m, {}) for m in chosen}, saved)), sort_keys=False, default_flow_style=None),
        height=200, key=params_key, label_visibility="collapsed")
try:
    params = yaml.safe_load(params_text) or {}
except yaml.YAMLError as error:
    st.error(f"The hyper-parameters are not valid YAML: {error}")
    st.stop()

# -------------------------------------------------------------- 4. settings --
st.subheader("4 · Training settings")
st.caption("Shared by all neural networks, unless a model has its own value (Models page). LightGBM and the "
           "baselines ignore them.")
c = st.columns(4)
train_values = {spec.name: setting(base.train, TrainConfig, spec.name, column=c[i % 4])
                for i, spec in enumerate(fields(TrainConfig))}
with st.expander("Backtest settings (how scores become the portfolios on the Results page)"):
    c = st.columns(3)
    backtest_values = {spec.name: setting(base.backtest, BacktestConfig, spec.name, column=c[i % 3])
                       for i, spec in enumerate(fields(BacktestConfig))}

# ----------------------------------------------------------------- 5. start --
st.subheader("5 · Start")
name = st.text_input("Experiment name", base.name, key=f"{key}_name",
                     help="Results go to runs/<name>_<date>_<time>/")
raw = {"name": name, "data": data_values, "train": train_values, "backtest": backtest_values,
       "models": {m: params.get(m) or {} for m in chosen}}
try:
    cfg = config_from_dict(raw)
except (ValueError, TypeError) as error:
    st.error(f"Invalid settings: {error}")
    st.stop()


# ------------------------------------------------------- checks and suggestions --
if data_values["source"] == "dataset":
    n_stocks, n_days = int(row["tickers"]), int(row["days"])
elif data_values["source"] == "synthetic":
    n_stocks, n_days = base.data.synthetic.n_stocks, base.data.synthetic.n_days
else:
    n_stocks = n_days = None
advice = check(cfg, n_stocks, n_days)
ICONS = {"error": "⛔", "warning": "⚠️", "tip": "💡"}
counts = {lvl: sum(a.level == lvl for a in advice) for lvl in ICONS}
title = ("Checks: " + ", ".join(f"{n} {lvl}{'s' if n > 1 else ''}" for lvl, n in counts.items() if n)
         if advice else "Checks: nothing to report ✅")
with st.expander(title, expanded=counts["error"] + counts["warning"] > 0):
    sizes = f"{n_stocks} stocks × {n_days} days" if n_stocks else "unknown data size (CSV)"
    st.caption(f"Rules of thumb for {sizes} and the chosen models. Suggestions are only applied when you "
               "click the button.")
    for a in advice:
        fix = ""
        if a.fix:
            parts = [f"{k} → {v}" for section, values in a.fix.items() if section != "models"
                     for k, v in values.items()]
            parts += [f"{m}.{k} → {v}" for m, values in a.fix.get("models", {}).items() for k, v in values.items()]
            fix = f"  \n*Suggested:* `{', '.join(parts)}`"
        st.markdown(f"{ICONS[a.level]} **{a.topic}**: {a.message}{fix}")
    fixes = merge_fixes(advice)
    if any(fixes.values()) and st.button("Apply all suggestions"):
        pending = {f"{key}_TrainConfig_{k}": v for k, v in fixes["train"].items()}
        pending |= {f"{key}_DataConfig_{k}": v for k, v in fixes["data"].items()}
        if fixes["models"]:
            new_params = {m: model_settings.merge(params.get(m), fixes["models"].get(m)) for m in chosen}
            pending[params_key] = yaml.safe_dump(
                new_params, sort_keys=False, default_flow_style=None)
        st.session_state[f"{key}_pending"] = pending
        st.rerun()
if counts["error"]:
    st.error("Some models will fail with these settings (⛔ above). You can still start: the other models run.")

with st.expander("The complete config (what will be run)"):
    st.code(config_to_yaml(cfg), language="yaml")
    save_as = st.text_input("Save as config file", f"configs/{name}.yaml")
    if st.button("Save config"):
        Path(save_as).write_text(f"# {name}: saved from the dashboard on {datetime.now():%Y-%m-%d %H:%M}\n"
                                 + config_to_yaml(cfg), encoding="utf-8")
        st.success(f"Saved. Run it from a terminal with `python -m stockml.run --config {save_as}`")

awake = st.checkbox("Keep this computer awake until the run is done", value=True, key="train_keep_awake",
                    help="Stops the computer from going to sleep while training (the screen may still switch "
                         "off). On a MacBook keep the lid open and the charger in.")
st.caption("The run continues in the background: after starting you can close this browser tab and even the "
           "dashboard (its terminal window). Open the dashboard again any time to follow it on the Monitor page.")
if st.button("▶ Start training", type="primary", disabled=not chosen):
    exp_dir = RUNS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    exp_dir.mkdir(parents=True)
    (exp_dir / "config.yaml").write_text(config_to_yaml(cfg), encoding="utf-8")
    jobs.launch(["-m", "stockml.run", "--config", str(exp_dir / "config.yaml"), "--exp-dir", str(exp_dir),
                 *(["--keep-awake"] if awake else [])], exp_dir / "run.log")
    st.session_state["experiment"] = exp_dir.name
    st.switch_page("pages/3_Monitor.py")

with st.expander("All settings explained"):
    st.dataframe(pd.DataFrame(describe()).astype(str), hide_index=True, width="stretch")
