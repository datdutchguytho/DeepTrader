"""The documentation in docs/, prepared for the dashboard's Docs page.

Markdown files are written for GitHub (relative links, images, ``$...$`` and ``$$...$$``
maths). Streamlit renders the maths with KaTeX but not the links between files or the
images, so a document is split here into blocks: headings (so the page can show a table of
contents with working anchors), markdown text, and images; links to other documents are
collected so the page can turn them into buttons.

No Streamlit import: the parsing is tested in tests/test_pipeline.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(".")

# (group, label, path) in the order of the sidebar.
DOCUMENTS: list[tuple[str, str, str]] = [
    ("Start", "Overview", "docs/README.md"),
    ("Start", "Changelog", "CHANGELOG.md"),
    ("Using the lab", "Data", "docs/data.md"),
    ("Using the lab", "Config files & settings", "docs/configs.md"),
    ("Using the lab", "Evaluation", "docs/evaluation.md"),
    ("Using the lab", "Walk-forward testing", "docs/walk_forward.md"),
    ("Using the lab", "Strategy Backtest", "docs/portfolio.md"),
    ("Using the lab", "Trade Advisor", "docs/optimiser.md"),
    ("The maths", "Scores, ranks and blends", "docs/scores.md"),
    ("The maths", "How the portfolio is optimised", "docs/optimisation.md"),
    ("Models", "All models at a glance", "docs/models/overview.md"),
    ("Models", "Baselines", "docs/models/baselines.md"),
    ("Models", "LightGBM", "docs/models/lightgbm.md"),
    ("Models", "LSTM and GRU", "docs/models/lstm_gru.md"),
    ("Models", "iTransformer", "docs/models/itransformer.md"),
    ("Models", "DTML", "docs/models/dtml.md"),
    ("Models", "MASTER", "docs/models/master.md"),
    ("Models", "Cross-stock attention", "docs/models/cross_attention.md"),
    ("Models", "Student-t GRU (gru_t)", "docs/models/gru_t.md"),
    ("Models", "FactorVAE", "docs/models/factorvae.md"),
    ("Models", "Volatility: EWMA and GARCH", "docs/models/volatility.md"),
    ("Models", "Pretrained: Chronos and Kronos", "docs/models/pretrained.md"),
]


@dataclass
class Doc:
    group: str
    label: str
    path: Path

    @property
    def slug(self) -> str:
        return slug_of(self.path)


def slug_of(path: Path | str) -> str:
    """docs/models/master.md -> models-master; CHANGELOG.md -> changelog."""
    path = Path(path)
    parts = path.with_suffix("").parts
    parts = parts[1:] if parts and parts[0] == "docs" else parts
    return "-".join(parts).lower().replace("_", "-")


def documents(root: Path = ROOT) -> list[Doc]:
    """The documents that exist, plus any model document not in the list (under Models)."""
    docs = [Doc(g, label, root / p) for g, label, p in DOCUMENTS if (root / p).exists()]
    known = {d.path.resolve() for d in docs}
    for path in sorted((root / "docs" / "models").glob("*.md")):
        if path.resolve() not in known:
            docs.append(Doc("Models", title_of(path), path))
    return docs


def title_of(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem.replace("_", " ").title()


# ------------------------------------------------------------------------ blocks --
@dataclass
class Block:
    kind: str                 # heading | text | image
    text: str = ""
    level: int = 0            # heading level (1-6)
    anchor: str = ""          # heading anchor
    path: Path | None = None  # image file


@dataclass
class Parsed:
    blocks: list[Block]
    links: list[tuple[str, Path, str]] = field(default_factory=list)   # (link text, target doc, anchor)

    @property
    def headings(self) -> list[Block]:
        return [b for b in self.blocks if b.kind == "heading"]


LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")
IMAGE = re.compile(r"^\s*!\[([^\]]*)\]\(([^)\s]+)\)\s*$")


def anchor_of(text: str, taken: set[str]) -> str:
    """A unique, URL-safe anchor for a heading (maths and markup removed)."""
    plain = re.sub(r"\$[^$]*\$", "", text)
    plain = re.sub(r"[`*_\[\]()]", "", plain).lower()
    base = re.sub(r"[^a-z0-9]+", "-", plain).strip("-") or "section"
    anchor, k = base, 2
    while anchor in taken:
        anchor, k = f"{base}-{k}", k + 1
    taken.add(anchor)
    return anchor


def _rewrite_links(line: str, here: Path, links: list) -> str:
    """Links to other .md files -> bold text (the page shows them as buttons); others kept."""
    def replace(match: re.Match) -> str:
        text, target = match.group(1), match.group(2)
        if re.match(r"^[a-z]+://", target) or target.startswith("mailto:"):
            return match.group(0)
        file, _, anchor = target.partition("#")
        if not file:                                    # link inside this document
            return f"[{text}](#{anchor})" if anchor else text
        resolved = (here.parent / file)
        if resolved.suffix == ".md":
            links.append((text, resolved, anchor))
            return f"**{text}** ↗"
        return text                                     # a link to code etc.: keep the words
    return LINK.sub(replace, line)


def parse(path: Path) -> Parsed:
    """Split a markdown file into headings, text and images; collect links to other docs."""
    blocks: list[Block] = []
    links: list[tuple[str, Path, str]] = []
    taken: set[str] = set()
    buffer: list[str] = []
    in_code = False

    def flush() -> None:
        text = "\n".join(buffer).strip("\n")
        if text.strip():
            blocks.append(Block("text", text))
        buffer.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            buffer.append(line)
            continue
        if in_code:
            buffer.append(line)
            continue
        heading = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if heading:
            flush()
            text = _rewrite_links(heading.group(2), path, links)
            blocks.append(Block("heading", text, level=len(heading.group(1)), anchor=anchor_of(text, taken)))
            continue
        image = IMAGE.match(line)
        if image:
            flush()
            blocks.append(Block("image", image.group(1), path=(path.parent / image.group(2))))
            continue
        buffer.append(_rewrite_links(line, path, links))
    flush()
    return Parsed(blocks, links)


def _plain(text: str) -> str:
    """Text without LaTeX commands, braces, table bars and markdown markers, for snippets."""
    text = re.sub(r"\\([_%&#])", r"\1", text).replace("\\\\", " ").replace("&", " ")
    text = re.sub(r"\\(?:text|texttt|operatorname|mathrm|mathcal|boxed)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = re.sub(r"[$`*{}|^]|\\[,;! ]", " ", text).replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def search(docs: list[Doc], query: str, context: int = 60) -> list[tuple[Doc, int, str]]:
    """Documents containing every word of ``query``: (doc, number of hits, a snippet)."""
    words = [w for w in query.lower().split() if w]
    found = []
    for doc in docs:
        text = doc.path.read_text(encoding="utf-8")
        lower = text.lower()
        if not words or not all(w in lower for w in words):
            continue
        hits = sum(lower.count(w) for w in words)
        at = lower.find(words[0])
        snippet = text[max(0, at - context): at + len(words[0]) + context].replace("\n", " ")
        snippet = _plain(snippet)                  # half a formula would not render
        found.append((doc, hits, ("…" if at > context else "") + snippet.strip() + "…"))
    return sorted(found, key=lambda item: -item[1])
