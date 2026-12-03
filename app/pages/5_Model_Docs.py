"""Read the model documentation (docs/) inside the dashboard."""

from pathlib import Path

import streamlit as st

from stockml.dashboard.ui import page_setup

page_setup("Model Docs", "📚")

docs = {"Overview": Path("docs/README.md"), "Data": Path("docs/data.md"),
        "Evaluation": Path("docs/evaluation.md")}
docs.update({p.stem.replace("_", " ").title(): p for p in sorted(Path("docs/models").glob("*.md"))})
docs = {name: path for name, path in docs.items() if path.exists()}

choice = st.sidebar.radio("Document", list(docs))
st.markdown(docs[choice].read_text(), unsafe_allow_html=False)
