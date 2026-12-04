"""The daily routine: fresh prices, fresh forecasts, paper trades. Meant for a scheduler.

    python -m stockml.daily --paper my_paper                       # mark to market, decide if due
    python -m stockml.daily --paper my_paper --update --retrain    # new prices + retrain first

Steps (each optional except the last):

1. ``--update``: download the newest prices for the paper portfolio's dataset again
   (datasets made from Yahoo; a Stooq dataset needs a new zip from stooq.com).
2. ``--retrain``: train the experiment's models again with the same settings on the updated
   data, into a new experiment folder (so the newest day gets a forecast).
3. ``--paper``: mark every listed paper portfolio to market and let it decide if a decision
   is due (``stockml.portfolio.paper``). A portfolio with *follow newest* uses the experiment
   just trained.

Schedule it after the US close, e.g. with cron on weekdays at 23:30 (your local time)::

    30 23 * * 1-5  cd /path/to/DeepTrader && python -m stockml.daily --paper my_paper --update --retrain >> data/paper/daily.log 2>&1

On Windows use the Task Scheduler with the same command. Every run appends to the log.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def update_dataset(name: str) -> None:
    """Download the dataset's tickers again up to today (Yahoo datasets only)."""
    from stockml.data import datasets

    meta = json.loads((datasets.dataset_dir(name) / "meta.json").read_text(encoding="utf-8"))
    if meta.get("source") != "yahoo":
        print(f"Dataset {name} comes from {meta.get('source')}: only Yahoo datasets are updated automatically. "
              "For Stooq, download a new zip and import it again on the Data page.", flush=True)
        return
    datasets.download_yahoo(name, meta["tickers"], meta["start"])


def retrain(exp_dir: Path) -> Path:
    """Train the experiment's models again with its settings; returns the new experiment folder."""
    from datetime import datetime

    from stockml.config import load_config

    cfg = load_config(exp_dir / "config.json")
    base = cfg.name
    new = exp_dir.parent / f"{base}_{datetime.now():%Y%m%d_%H%M%S}"
    config = new.with_suffix(".yaml")
    from stockml.config import config_to_yaml
    config.write_text(config_to_yaml(cfg), encoding="utf-8")
    print(f"Retraining {', '.join(cfg.models)} into {new} ...", flush=True)
    subprocess.run([sys.executable, "-m", "stockml.run", "--config", str(config), "--exp-dir", str(new)],
                   check=True)
    config.unlink(missing_ok=True)
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", nargs="+", required=True, help="paper portfolio name(s)")
    parser.add_argument("--update", action="store_true", help="download the newest prices first (Yahoo)")
    parser.add_argument("--retrain", action="store_true", help="train the models again on the newest data")
    parser.add_argument("--force", action="store_true", help="decide now, even if no decision is due")
    args = parser.parse_args()

    from stockml.portfolio import paper

    print(f"=== {time.strftime('%Y-%m-%d %H:%M')} daily run: {', '.join(args.paper)}", flush=True)
    trained: dict[str, Path] = {}
    for name in args.paper:
        info = json.loads((paper.folder(name) / "settings.json").read_text(encoding="utf-8"))
        exp_dir = paper.experiment_for(info)
        if args.update or args.retrain:
            from stockml.config import load_config
            dataset = load_config(exp_dir / "config.json").data.dataset
            if args.update and dataset and dataset not in trained:
                update_dataset(dataset)
            if args.retrain:
                key = str(exp_dir)
                trained[key] = trained.get(key) or retrain(exp_dir)
                exp_dir = trained[key]
        try:
            report = paper.step(name, exp_dir if args.retrain else None, force=args.force)
        except Exception as error:                     # one portfolio failing must not stop the others
            print(f"  {name}: FAILED {type(error).__name__}: {error}", flush=True)
            continue
        decided = report.get("decided")
        print(f"  {name}: marked {report['marked']} day(s) with {report['experiment']}; "
              + (f"decided on {decided['date']}: {decided['trades']} trade(s). {decided['verdict']}" if decided
                 else report.get("note", "no decision due")), flush=True)


if __name__ == "__main__":
    main()
