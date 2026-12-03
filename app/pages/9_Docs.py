"""Read the model documentation (docs/) inside the dashboard."""

from pathlib import Path

import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml.dashboard.ui import page_setup

page_setup("Docs", "📚")

docs = {"Overview": Path("docs/README.md"), "Config files & settings": Path("docs/configs.md"),
        "Data": Path("docs/data.md"), "Evaluation": Path("docs/evaluation.md"),
        "Strategy Backtest": Path("docs/portfolio.md"),
        "Trade Advisor": Path("docs/optimiser.md"),
        "How the portfolio is optimised": Path("docs/optimisation.md"), "Changelog": Path("CHANGELOG.md")}
docs.update({p.stem.replace("_", " ").title(): p for p in sorted(Path("docs/models").glob("*.md"))})
docs = {name: path for name, path in docs.items() if path.exists()}

choice = st.sidebar.radio("Document", list(docs))
st.markdown(docs[choice].read_text(), unsafe_allow_html=False)

if choice == "Config files & settings":
    import pandas as pd

    from stockml.config import describe
    st.subheader("Every setting (generated from the code)")
    st.dataframe(pd.DataFrame(describe()).astype(str), hide_index=True, width="stretch")
