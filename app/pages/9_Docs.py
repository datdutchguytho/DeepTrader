"""Read the documentation (docs/) inside the dashboard: models, maths, guides."""

from itertools import groupby

import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml.dashboard import docs as library
from stockml.dashboard.ui import page_setup

page_setup("Docs", "📚", "How every model works, how scores become ranks, blends and portfolios, and how to "
                         "use each page. The same files as in the repository's docs/ folder.")

DOCS = library.documents()
BY_SLUG = {d.slug: d for d in DOCS}
BY_PATH = {d.path.resolve(): d for d in DOCS}


def open_doc(slug: str, anchor: str = "") -> None:
    st.session_state["doc"] = slug
    st.session_state["doc_anchor"] = anchor
    st.query_params["doc"] = slug


# The document to show: session state, else the URL (?doc=models-master), else the overview.
if "doc" not in st.session_state or st.session_state["doc"] not in BY_SLUG:
    wanted = st.query_params.get("doc", "")
    st.session_state["doc"] = wanted if wanted in BY_SLUG else DOCS[0].slug
current = BY_SLUG[st.session_state["doc"]]

# ------------------------------------------------------------------------ sidebar --
# Compact, left-aligned navigation (Streamlit's buttons are centred and tall by default).
st.markdown("""<style>
.st-key-docnav button { min-height: 0; padding: 0.2rem 0.6rem; }
.st-key-docnav button > div { justify-content: flex-start; width: 100%; }
.st-key-docnav [data-testid="stMarkdownContainer"] p { text-align: left; font-size: 0.92rem; }
.st-key-docnav, .st-key-docnav [data-testid="stVerticalBlock"] { gap: 0.1rem; }
.st-key-docnav [data-testid="stCaption"] { margin-top: 0.7rem; margin-bottom: 0.3rem; }
.st-key-docnav [data-testid="stCaptionContainer"] p { font-weight: 600; }
</style>""", unsafe_allow_html=True)
with st.sidebar:
    query = st.text_input("🔎 Search the docs", key="doc_query", placeholder="e.g. CVaR, GARCH, rank IC")
    with st.container(key="docnav"):
        for group, items in groupby(DOCS, key=lambda d: d.group):
            st.caption(group.upper())
            for doc in items:
                st.button(doc.label, key=f"nav_{doc.slug}", width="stretch",
                          type="primary" if doc.slug == current.slug else "tertiary",
                          on_click=open_doc, args=(doc.slug,))

# ------------------------------------------------------------------- search results --
if query.strip():
    results = library.search(DOCS, query)
    with st.container(border=True):
        st.markdown(f"**{len(results)} document{'s' if len(results) != 1 else ''}** contain "
                    f"*{query.strip()}*" + ("" if results else ". Try fewer or other words."))
        for doc, hits, snippet in results[:12]:
            c = st.columns([2, 5])
            c[0].button(f"{doc.label} ({hits})", key=f"hit_{doc.slug}", width="stretch",
                        on_click=open_doc, args=(doc.slug,))
            c[1].caption(snippet.replace("\n", " "))

# ----------------------------------------------------------------------- document --
parsed = library.parse(current.path)
targets = []
for text, path, anchor in parsed.links:
    doc = BY_PATH.get(path.resolve())
    if doc is not None and doc.slug != current.slug and doc.slug not in [t.slug for t in targets]:
        targets.append(doc)

top = st.columns([3, 1])
with top[0]:
    st.caption(f"{current.group} · `{current.path.as_posix()}`")
with top[1]:
    st.download_button("⬇️ Markdown", current.path.read_bytes(), file_name=current.path.name,
                       mime="text/markdown", width="stretch")
if targets:
    where = st.expander(f"Linked documents ({len(targets)}), marked ↗ in the text") if len(targets) > 4 else st
    if len(targets) <= 4:
        st.caption("Linked documents, marked ↗ in the text:")
    cols = where.columns(min(len(targets), 4))
    for k, doc in enumerate(targets):
        cols[k % len(cols)].button(f"↗ {doc.label}", key=f"link_{doc.slug}", width="stretch",
                                   on_click=open_doc, args=(doc.slug,))

headings = [h for h in parsed.headings if h.level in (2, 3)]
if len(headings) > 2:
    with st.sidebar:
        st.divider()
        st.caption("ON THIS PAGE")
        st.markdown("\n".join(f"{'    ' if h.level == 3 else ''}- [{h.text}](#{h.anchor})" for h in headings))

with st.container(border=False):
    for block in parsed.blocks:
        if block.kind == "heading":
            if block.level == 1:
                st.header(block.text, anchor=block.anchor, divider="gray")
            elif block.level == 2:
                st.subheader(block.text, anchor=block.anchor)
            else:   # an anchor for the contents list, then the heading one size smaller
                st.markdown(f'<a id="{block.anchor}"></a>\n\n{"#" * min(block.level + 1, 6)} {block.text}',
                            unsafe_allow_html=True)
        elif block.kind == "image":
            if block.path is not None and block.path.exists():
                st.image(str(block.path), caption=block.text or None)
            else:
                st.caption(f"(image not found: {block.path})")
        else:
            st.markdown(block.text)

if current.path.name == "configs.md":
    import pandas as pd

    from stockml.config import describe
    st.subheader("Every setting (generated from the code)", anchor="every-setting")
    st.dataframe(pd.DataFrame(describe()).astype(str), hide_index=True, width="stretch")
