"""Step 3: watch an experiment while it runs (refreshes every 2 seconds)."""

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml import jobs
from stockml.dashboard import charts, loaders
from stockml.training.run_logger import FINISH_FILE, SKIP_FILE
from stockml.timefmt import format_duration
from stockml.dashboard.ui import STAGE_ICONS, page_setup, pick_experiment, scale_picker, show, status_table

page_setup("Monitor", "📡", "Step 3 of 3: what the experiment is doing right now. Finished models appear "
                           "on the Results page.")

exp_dir = pick_experiment()
if exp_dir is None:
    st.stop()

STAGE_TEXT = {
    "queued": "Starting the Python process ...",
    "starting": "Starting ...",
    "loading data": "Loading the dataset and computing features (seconds; a few minutes with thousands of stocks).",
    "saving data": "Saving the prepared features, so each model can load them in seconds.",
    "training": "Training.",
    "done": "Finished. See the Results page.",
    "stopped": "Stopped by you.",
    "failed": "Failed. The reason is below and in the log.",
    "crashed": "The process ended unexpectedly. The last lines of the log usually say why.",
}


def duration(seconds) -> str:
    if seconds is None or pd.isna(seconds):
        return "–"
    return format_duration(seconds)


ZERO_SHOT = {"chronos", "kronos"}           # nothing to train: only Skip applies
NOTHING_TO_TRAIN = {"random", "reversal", "momentum", "historical_mean", "ewma_vol", "garch"}


@st.fragment(run_every=2)
def overview() -> None:
    state = loaders.experiment_state(exp_dir)
    stage = state["stage"]
    status = loaders.run_status(exp_dir)

    # ---------------------------------------------------------------- header --
    left, right = st.columns([5, 1])
    left.markdown(f"### {STAGE_ICONS.get(stage, '•')} {stage.capitalize()}"
                  + (f": **{state['current']}**" if stage == "training" and state.get("current") else ""))
    left.caption(STAGE_TEXT.get(stage, ""))
    if state.get("alive") and right.button("⏹ Stop", type="secondary", width="stretch",
                                           help="Stops the experiment. Finished models keep their results."):
        jobs.stop(state.get("pid"))
        time.sleep(1)
        st.rerun()

    current = state.get("current")
    if state.get("alive") and stage == "training" and current:
        trained = current not in ZERO_SHOT and current not in NOTHING_TO_TRAIN
        c = st.columns([2, 2, 4])
        if c[0].button(f"⏩ Finish {current} now", width="stretch", disabled=not trained,
                       help="Stop training this model after the current batch, keep the best weights so far "
                            "(best validation epoch), score it as usual, then go on with the next model."
                            + ("" if trained else " Only for models that train (LightGBM, neural networks).")):
            (exp_dir / current / FINISH_FILE).write_text(str(time.time()), encoding="utf-8")
            st.toast(f"{current}: finishing after the current batch ...")
        if c[1].button(f"⏭ Skip {current}", width="stretch",
                       help="Abandon this model now (no results) and go on with the next model."):
            (exp_dir / current / SKIP_FILE).write_text(str(time.time()), encoding="utf-8")
            jobs.stop_process(state.get("worker_pid"))
            st.toast(f"{current} skipped")
            time.sleep(1)
            st.rerun()

    if state.get("error"):
        st.error(state["error"])

    # ------------------------------------------------------- overall progress --
    if not status.empty:
        finished = (status["state"].isin(["done", "failed", "skipped"])).sum()
        current = status[status["state"] == "training"]["progress"].sum()
        overall = (finished + current) / max(len(status), 1)
        end = time.time() if state.get("alive") else state.get("updated", time.time())
        elapsed = end - state.get("started", end)
        timing = ("running for " if state.get("alive") else "ran for ") + duration(elapsed)
        st.progress(min(overall, 1.0), text=f"Overall: {finished}/{len(status)} models finished · {timing}")
        status_table(status)
        for _, row in status[status["state"] == "loading data"].iterrows():
            detail = loaders.read_json(exp_dir / row["model"] / "status.json", {}).get("detail", "")
            st.caption(f"⏳ {row['model']}: {detail or 'loading the data'} ...")
        for _, row in status[status["state"] == "failed"].iterrows():
            failure = loaders.read_json(exp_dir / row["model"] / "status.json", {})
            with st.expander(f"❌ {row['model']} failed: {failure.get('error', '')}"):
                st.code(failure.get("traceback", ""), language=None)
    elif stage in ("queued", "starting", "loading data", "saving data"):
        with st.spinner(STAGE_TEXT[stage]):
            time.sleep(0.5)

    with st.expander("Log (the program's output)", expanded=stage in ("failed", "crashed", "loading data", "saving data", "queued")):
        st.code(jobs.tail(exp_dir / "run.log", 40) or "(no output yet; experiments started from a terminal "
                "print to that terminal instead)", language=None)


overview()

# --------------------------------------------------------- one model in detail --
st.divider()
st.subheader("Training curves")


@st.fragment(run_every=5)
def details() -> None:
    status = loaders.run_status(exp_dir)
    started = status[status["state"].isin(["training", "done", "failed"])]["model"].tolist() if not status.empty else []
    epochs = {m: loaders.read_jsonl(exp_dir / m / "epochs.jsonl") for m in started}
    with_ic = {m: e.set_index("epoch")["valid_rank_ic"] for m, e in epochs.items()
               if not e.empty and "valid_rank_ic" in e}
    if with_ic:
        show(charts.lines(with_ic, "Validation rank IC per epoch (all neural networks)", "validation rank IC"))
        st.caption("Rank IC = correlation between the predicted and the actual ranking of tomorrow's returns, "
                   "on validation days the model does not train on. Higher is better; 0 = no skill. The "
                   "best epoch is kept (early stopping).")

    curves = [m for m in started if not loaders.read_jsonl(exp_dir / m / "steps.jsonl").empty or not epochs[m].empty]
    if not curves:
        st.info("Curves appear here once a model that learns step by step (LightGBM or a neural network) "
                "is training. Baselines have nothing to train.")
        return
    running = status[status["state"] == "training"]["model"].tolist()
    default = running[0] if running and running[0] in curves else curves[-1]
    model = st.selectbox("Model", curves, index=curves.index(default), key="monitor_model")
    run_dir, e = exp_dir / model, epochs[model]
    steps = loaders.read_jsonl(run_dir / "steps.jsonl")

    loss_scale = scale_picker("monitor_loss_scale", ("linear", "log", "zoom"), default="log",
                              label="Loss axis")
    left, right = st.columns(2)
    with left:
        if not steps.empty:
            show(charts.y_scale(charts.step_losses(steps, model), "log" if loss_scale == "log" else "linear"))
        else:
            st.info("LightGBM logs one point per 10 boosting rounds, shown on the right.")
    with right:
        if not e.empty:
            show(charts.y_scale(charts.learning_curves(e, model), loss_scale, focus="validation"))
        else:
            st.info("The first epoch is still running; per-epoch curves appear when it ends.")

    if not e.empty and "valid_rank_ic" in e:
        left, right = st.columns(2)
        with left:
            fig = go.Figure([
                go.Scatter(x=e["epoch"], y=e["valid_ic"], name="IC", line=dict(color=charts.SERIES[0], width=2)),
                go.Scatter(x=e["epoch"], y=e["valid_rank_ic"], name="rank IC",
                           line=dict(color=charts.SERIES[1], width=2)),
            ])
            show(charts.layout(fig, f"{model}: validation IC per epoch", xaxis_title="epoch",
                               yaxis_title="correlation", unified=True))
        with right:
            if "lr" in e:
                show(charts.y_scale(charts.lines({model: e.set_index("epoch")["lr"]}, f"{model}: learning rate "
                                                 "(halved when validation stops improving)", "learning rate"),
                                    "log"))
    if not steps.empty and "grad_norm" in steps:
        left, right = st.columns(2)
        with left:
            show(charts.y_scale(charts.step_losses(steps, model, column="grad_norm"),
                                "log" if loss_scale == "log" else "linear"))
        with right:
            if "epoch_time" in e:
                show(charts.bar(e.set_index("epoch")["epoch_time"], f"{model}: seconds per epoch",
                                x_title="epoch", y_title="seconds"))

    architecture = loaders.read_json(run_dir / "architecture.json")
    if architecture:
        with st.expander(f"Architecture: {architecture['class']} ({architecture['parameters']:,} parameters)"):
            st.code(architecture["repr"], language=None)
    with st.expander("Hyper-parameters and raw epoch log"):
        st.json(loaders.read_json(run_dir / "params.json", {}))
        st.dataframe(e, width="stretch")


details()
