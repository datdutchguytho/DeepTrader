"""Shared Streamlit pieces: the experiment picker in the sidebar and cached loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from stockml.dashboard import loaders

RUNS_DIR = Path("runs")


def page_setup(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"{title} · DeepTrader", page_icon=icon, layout="wide")
    st.title(title)


def pick_experiment() -> Path | None:
    """Sidebar selector shared by all pages (the choice is kept when switching pages)."""
    experiments = loaders.list_experiments(RUNS_DIR)
    st.sidebar.header("Experiment")
    if not experiments:
        st.info("No experiments yet. Run one from a terminal:\n\n"
                "`python -m stockml.run --config configs/synthetic.yaml`\n\n"
                "or start one on the **Training** page.")
        return None
    names = [p.name for p in experiments]
    current = st.session_state.get("experiment")
    index = names.index(current) if current in names else 0
    choice = st.sidebar.selectbox("Results folder", names, index=index)
    st.session_state["experiment"] = choice
    return RUNS_DIR / choice


def pick_models(exp_dir: Path, label: str = "Models", finished_only: bool = True,
                key: str = "models", default_max: int = 12) -> list[str]:
    status = loaders.run_status(exp_dir)
    if status.empty:
        return []
    available = status[status["state"] == "done"]["model"].tolist() if finished_only else status["model"].tolist()
    default = st.session_state.get(key) or available[:default_max]
    default = [m for m in default if m in available]
    chosen = st.sidebar.multiselect(label, available, default=default, key=f"{key}_widget")
    st.session_state[key] = chosen
    return chosen


@st.cache_data(show_spinner=False)
def cached_frame(path: str, mtime: float) -> pd.DataFrame:  # mtime busts the cache when the file changes
    return loaders.read_frame(Path(path))


def frame(path: Path) -> pd.DataFrame:
    return cached_frame(str(path), path.stat().st_mtime) if path.exists() else pd.DataFrame()


def show(fig, **kwargs) -> None:
    st.plotly_chart(fig, width="stretch", theme="streamlit", **kwargs)
