"""Command line: python -m stockml.portfolio --exp-dir runs/<experiment> --name blend --models lightgbm gru

Every setting of ``PortfolioConfig`` is an option (``--max-weight 0.03``, ``--rebalance-every 21``, ``--method probabilistic``, ...);
``--help`` lists them with their explanations.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import MISSING, fields
from pathlib import Path

from stockml.portfolio.backtest import run_portfolio, write_progress
from stockml.portfolio.config import PortfolioConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-dir", required=True, help="experiment folder, e.g. runs/probabilistic_2026...")
    for spec in fields(PortfolioConfig):
        if spec.name == "extra":
            continue
        default = spec.default_factory() if spec.default_factory is not MISSING else spec.default
        option = f"--{spec.name.replace('_', '-')}"
        help_text = spec.metadata.get("help", "").replace("%", "%%")
        if isinstance(default, bool):   # --whole-shares / --no-whole-shares
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=default, help=help_text)
        elif isinstance(default, list):
            parser.add_argument(option, nargs="*", default=default, help=help_text)
        elif spec.name == "ic":
            parser.add_argument(option, type=float, default=None, help=help_text)
        else:
            parser.add_argument(option, type=type(default), default=default, help=help_text,
                                choices=spec.metadata.get("choices"))
    args = vars(parser.parse_args())
    exp_dir = Path(args.pop("exp_dir"))
    cfg = PortfolioConfig(**args)
    (exp_dir / "portfolios" / cfg.name).mkdir(parents=True, exist_ok=True)
    (exp_dir / "portfolios" / cfg.name / "job.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    try:
        run_portfolio(exp_dir, cfg)
    except Exception as error:
        out = exp_dir / "portfolios" / cfg.name
        write_progress(out, "failed", 0, 1)
        (out / "error.txt").write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
        print(f"FAILED: {type(error).__name__}: {error}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
