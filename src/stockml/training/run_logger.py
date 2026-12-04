"""Write everything about one model run to disk, so the dashboard can show it live.

Layout of a run directory::

    runs/<experiment>/<model>/
        status.json            current state ("training", "done", "failed"), progress, error
        params.json            the model's hyper-parameters
        epochs.jsonl           one line per epoch: losses, validation IC, learning rate, ...
        steps.jsonl            one line every few batches: training loss, gradient norm
        predictions.parquet    date, ticker, split, score, label
        summary.json           headline metrics (filled in by the evaluation)
        *.parquet / insights.npz   evaluation tables and interpretability arrays

JSON-lines files are appended and flushed after every line, so a dashboard can
read them while training is still running.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stockml.jobs import replace_file


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


FINISH_FILE = "finish_requested"   # Monitor page: stop training now, keep the best weights, score the model
SKIP_FILE = "skip_requested"       # Monitor page: abandon this model, go to the next


class RunLogger:
    def __init__(self, run_dir: str | Path, fresh_logs: bool = True):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        if fresh_logs:  # a model run starts with empty training curves and no old requests
            for name in ("epochs.jsonl", "steps.jsonl"):
                (self.dir / name).write_text("", encoding="utf-8")
            for name in (FINISH_FILE, SKIP_FILE):
                (self.dir / name).unlink(missing_ok=True)

    def finish_requested(self) -> bool:
        """True after "Finish now" on the Monitor page: stop training, keep the best weights so far."""
        return (self.dir / FINISH_FILE).exists()

    def status(self, state: str, **extra: Any) -> None:
        """Overwrite status.json. Fields not given keep their last value (e.g. progress)."""
        previous = getattr(self, "_status", {})
        self._status = {**previous, **extra, "state": state,
                        "elapsed": time.time() - self.started, "updated": time.time()}
        self.save_json("status.json", self._status)

    def log_epoch(self, values: dict[str, Any]) -> None:
        self._append("epochs.jsonl", values)

    def log_step(self, values: dict[str, Any]) -> None:
        self._append("steps.jsonl", values)

    def save_json(self, name: str, obj: Any) -> None:
        tmp = self.dir / f".{name}.tmp"
        tmp.write_text(json.dumps(obj, indent=2, default=_jsonable), encoding="utf-8")
        replace_file(tmp, self.dir / name)  # atomic: the dashboard never reads half a file

    def save_frame(self, name: str, frame: pd.DataFrame) -> None:
        frame.to_parquet(self.dir / name)

    def save_arrays(self, name: str, arrays: dict[str, np.ndarray]) -> None:
        if arrays:
            np.savez_compressed(self.dir / name, **arrays)

    def _append(self, name: str, values: dict[str, Any]) -> None:
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps({k: _jsonable(v) for k, v in values.items()}) + "\n")
            f.flush()
