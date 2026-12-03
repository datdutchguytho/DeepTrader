"""Start experiments and watch them train live."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stockml.config import load_config
from stockml.dashboard import charts, loaders
from stockml.dashboard.ui import RUNS_DIR, page_setup, pick_experiment, show

page_setup("Training", "🏋️")

# ------------------------------------------------------------------- launcher --
with st.expander("▶ Start a new experiment", expanded=not loaders.list_experiments(RUNS_DIR)):
    configs = sorted(str(p) for p in Path("configs").glob("*.yaml"))
    config_path = st.selectbox("Config file", configs)
    cfg = load_config(config_path)
    models = st.multiselect("Models", list(cfg.models), default=list(cfg.models))
    c1, c2 = st.columns(2)
    epochs = c1.number_input("Max epochs", 1, 500, cfg.train.epochs)
    name = c2.text_input("Experiment name", cfg.name)
    if st.button("Start training", type="primary", disabled=not models):
        RUNS_DIR.mkdir(exist_ok=True)
        log = RUNS_DIR / f"launch_{datetime.now():%Y%m%d_%H%M%S}.log"
        command = [sys.executable, "-m", "stockml.run", "--config", config_path, "--name", name,
                   "--epochs", str(epochs), "--models", *models]
        subprocess.Popen(command, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        st.success(f"Started. Output is written to `{log}`. Select the new experiment in the sidebar "
                   "once it appears (data loading takes a few seconds).")

exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

live = st.sidebar.toggle("Live refresh (every 5 s)", value=True)


@st.fragment(run_every=5 if live else None)
def live_view() -> None:
    status = loaders.run_status(exp_dir)
    if status.empty:
        st.info("Waiting for the first model to start ...")
        return

    st.subheader("Status")
    st.dataframe(status, hide_index=True, width="stretch", column_config={
        "progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=1),
        "elapsed_s": st.column_config.NumberColumn("time (s)", format="%.0f"),
    })

    # --- all models together: validation rank IC by epoch -----------------------
    epochs = {m: loaders.read_jsonl(exp_dir / m / "epochs.jsonl") for m in status["model"]}
    with_ic = {m: e.set_index("epoch")["valid_rank_ic"] for m, e in epochs.items()
               if not e.empty and "valid_rank_ic" in e}
    if with_ic:
        show(charts.lines(with_ic, "Validation rank IC per epoch (all neural models)", "validation rank IC"))

    # --- one model in detail -------------------------------------------------------
    trained = [m for m, e in epochs.items() if not e.empty]
    if not trained:
        return
    model = st.selectbox("Model details", trained, index=len(trained) - 1, key="training_model")
    run_dir = exp_dir / model
    e = epochs[model]
    steps = loaders.read_jsonl(run_dir / "steps.jsonl")

    left, right = st.columns(2)
    with left:
        show(charts.learning_curves(e, model))
    with right:
        if not steps.empty:
            show(charts.step_losses(steps, model))
        elif "valid_rank_ic" not in e:
            st.info("LightGBM logs one point per 10 boosting rounds; there are no per-batch steps.")

    left, right = st.columns(2)
    with left:
        if not steps.empty and "grad_norm" in steps:
            show(charts.step_losses(steps, model, column="grad_norm"))
    with right:
        if "valid_rank_ic" in e:
            fig = go.Figure([
                go.Scatter(x=e["epoch"], y=e["valid_ic"], name="IC", line=dict(color=charts.SERIES[0], width=2)),
                go.Scatter(x=e["epoch"], y=e["valid_rank_ic"], name="rank IC",
                           line=dict(color=charts.SERIES[1], width=2)),
            ])
            show(charts.layout(fig, f"{model}: validation IC per epoch", xaxis_title="epoch",
                                yaxis_title="correlation", unified=True))

    left, right = st.columns(2)
    with left:
        if "lr" in e:
            show(charts.lines({model: e.set_index("epoch")["lr"]}, f"{model}: learning rate "
                              "(halved when validation stops improving)", "learning rate"))
    with right:
        if "epoch_time" in e:
            show(charts.bar(e.set_index("epoch")["epoch_time"], f"{model}: seconds per epoch",
                            x_title="epoch", y_title="seconds"))

    status_info = loaders.read_json(run_dir / "status.json", {})
    if status_info.get("state") == "failed":
        st.error(status_info.get("error"))
        st.code(status_info.get("traceback", ""))
    architecture = loaders.read_json(run_dir / "architecture.json")
    if architecture:
        with st.expander(f"Architecture: {architecture['class']} ({architecture['parameters']:,} parameters)"):
            st.code(architecture["repr"])
    with st.expander("Hyper-parameters and raw epoch log"):
        st.json(loaders.read_json(run_dir / "params.json", {}))
        st.dataframe(pd.DataFrame(e), width="stretch")


live_view()
