"""Things that break only on Windows (or macOS) and are cheap to check everywhere."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _text_io_without_encoding(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        if name not in ("read_text", "write_text", "open") or any(k.arg == "encoding" for k in node.keywords):
            continue
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in (
                "zipfile", "tarfile", "Image", "webbrowser", "gzip", "os", "io", "archive", "zf"):
            continue
        if name == "open":
            modes = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            modes += [k.value.value for k in node.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
            if any("b" in m for m in modes):
                continue
        lines.append(node.lineno)
    return lines


def test_text_files_are_read_and_written_as_utf8():
    """Windows defaults to cp1252: docs with "→" or "≈" fail to load, logs fail to write."""
    missing = {str(p.relative_to(ROOT)): lines for p in [*ROOT.glob("src/**/*.py"), *ROOT.glob("app/**/*.py"),
                                                                 *ROOT.glob("tests/*.py")]
               if (lines := _text_io_without_encoding(p))}
    assert not missing, f"add encoding=\"utf-8\" at: {missing}"


def test_jobs_start_watch_and_stop(tmp_path):
    import time

    from stockml import jobs

    log = tmp_path / "job.log"
    pid = jobs.launch(["-c", "import time; print('héllo → ≈', flush=True); time.sleep(30)"], log)
    deadline = time.time() + 20
    while "héllo" not in jobs.tail(log) and time.time() < deadline:
        time.sleep(0.1)
    assert jobs.is_alive(pid)
    assert "héllo → ≈" in jobs.tail(log)
    jobs.stop(pid)
    deadline = time.time() + 20
    while jobs.is_alive(pid) and time.time() < deadline:
        time.sleep(0.1)
    assert not jobs.is_alive(pid)
    assert not jobs.is_alive(None) and not jobs.is_alive(99_999_999)


def test_replace_file_overwrites(tmp_path):
    from stockml.jobs import replace_file

    target, tmp = tmp_path / "status.json", tmp_path / "status.tmp"
    target.write_text("old", encoding="utf-8")
    tmp.write_text("new", encoding="utf-8")
    replace_file(tmp, target)
    assert target.read_text(encoding="utf-8") == "new" and not tmp.exists()


def test_keep_awake_never_fails():
    from stockml.awake import keep_awake

    assert isinstance(keep_awake(), str)   # caffeinate / Windows API / systemd-inhibit / a hint


def test_run_command_line_overrides(tmp_path):
    import subprocess
    import sys

    exp = tmp_path / "exp"
    result = subprocess.run(
        [sys.executable, "-m", "stockml.run", "--config", str(ROOT / "configs" / "synthetic.yaml"),
         "--models", "random", "--epochs", "60", "--patience", "15", "--keep-awake", "--exp-dir", str(exp)],
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    import json
    saved = json.loads((exp / "config.json").read_text(encoding="utf-8"))
    assert saved["train"]["epochs"] == 60 and saved["train"]["patience"] == 15
    assert "awake" in result.stdout


def test_backtest_time_estimate_matches_what_was_seen():
    """A 2000-stock probabilistic backtest of 9 models took ~22 min per decision (~44 h): warn first."""
    from dataclasses import replace

    from stockml.portfolio.config import PortfolioConfig, estimated_seconds

    slow = PortfolioConfig(models=[f"m{i}" for i in range(9)], method="probabilistic", candidates=2000,
                           rebalance_every=21, last_days=252, each_model=True, scenarios=1000)
    assert 20 * 3600 < estimated_seconds(slow) < 80 * 3600
    assert estimated_seconds(replace(slow, candidates=200, each_model=False)) < 15 * 60


def test_backtest_time_left():
    """Estimate first, then the measured pace; time since the last update counts down."""
    from stockml.portfolio.backtest import seconds_left

    assert seconds_left({"done": 0, "total": 10}) is None
    assert seconds_left({"done": 1, "total": 10, "elapsed": 100, "estimate": 1000, "updated": 50}, now=60) == 890
    measured = {"done": 4, "total": 10, "elapsed": 40, "per_step": 10.0, "estimate": 1000, "updated": 100}
    assert seconds_left(measured, now=105) == 55
    assert seconds_left(measured, now=1000) == 0


def test_progress_panels_refresh_themselves():
    """The live progress panels must stay decorated with st.fragment(run_every=...): without it a
    started run looks like nothing is happening until the page reloads."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "app" / "pages"
    tree = ast.parse((root / "6_Strategy_Backtest.py").read_text(encoding="utf-8"))
    panel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "progress_panel")
    assert any("fragment" in ast.unparse(d) and "run_every" in ast.unparse(d) for d in panel.decorator_list)
