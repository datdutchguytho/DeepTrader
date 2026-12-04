"""Tuning: try hyper-parameter settings for one model, judged on the validation period only.

    python -m stockml.tuning --exp-dir runs/my_experiment --model gru --trials 20

Random search (Bergstra & Bengio 2012: as good as a grid with far fewer runs when only a
few settings matter). The first trial is always the model's current settings, so the table
shows what tuning gained. Each trial trains on the experiment's training period and is
scored by its **validation** rank IC; the test period is never looked at, so a later run
with the best settings is still an honest test.

Trying many settings on the same validation days overfits them a little: the best of N
trials looks better than it is. The result therefore also reports the gain you would expect
from luck alone (the expected maximum of N trials, as for the deflated Sharpe ratio); a
gain well above that is real.

Output: ``<experiment>/tuning/<model>_<time>/``: ``trials.jsonl`` (one line per trial),
``status.json`` (progress) and ``best.json``. The Models page shows them and can save the
best settings as your settings for that model.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

# Sensible search ranges, by setting name (used when the model has that setting).
#   ("int", lo, hi) | ("log", lo, hi) | ("float", lo, hi) | ("choice", [...])
SEARCH: dict[str, tuple] = {
    # neural networks: size and regularisation (sizes divisible by every head count below)
    "hidden_size": ("choice", [16, 32, 64, 128]),
    "d_model": ("choice", [16, 32, 64, 128]),
    "num_layers": ("int", 1, 3),
    "n_layers": ("int", 1, 3),
    "n_heads": ("choice", [1, 2, 4]),
    "t_heads": ("choice", [1, 2, 4]),
    "s_heads": ("choice", [1, 2, 4]),
    "ff_mult": ("choice", [1, 2, 4]),
    "n_factors": ("choice", [4, 8, 16]),
    "dropout": ("float", 0.0, 0.5),
    # neural networks: training
    "lr": ("log", 1e-4, 3e-3),
    "weight_decay": ("log", 1e-6, 1e-3),
    "batch_size": ("choice", [4, 8, 16]),
    "loss": ("choice", ["mse", "ic"]),
    # LightGBM
    "num_leaves": ("choice", [7, 15, 31, 63, 127]),
    "min_data_in_leaf": ("log", 20, 2000),
    "feature_fraction": ("float", 0.4, 1.0),
    "bagging_fraction": ("float", 0.4, 1.0),
    "lambda_l2": ("log", 1e-3, 30.0),
    "learning_rate": ("log", 0.01, 0.1),
}


def search_space(model: str) -> dict[str, tuple]:
    """The settings of ``model`` that are searched, with their ranges."""
    from stockml.models.params import SPECS

    if model not in SPECS:
        raise ValueError(f"Unknown model {model!r}.")
    names = {p.name for p in SPECS[model].params}
    space = {name: SEARCH[name] for name in SEARCH if name in names}
    if not space:
        raise ValueError(f"{model} has no settings worth searching.")
    return space


def sample(space: dict[str, tuple], rng: np.random.Generator) -> dict:
    values = {}
    for name, (kind, *args) in space.items():
        if kind == "choice":
            values[name] = args[0][int(rng.integers(len(args[0])))]
        elif kind == "int":
            values[name] = int(rng.integers(args[0], args[1] + 1))
        elif kind == "float":
            values[name] = round(float(rng.uniform(args[0], args[1])), 3)
        elif kind == "log":
            value = math.exp(rng.uniform(math.log(args[0]), math.log(args[1])))
            values[name] = int(round(value)) if isinstance(args[0], int) else float(f"{value:.3g}")
    return values


def _split(model: str, flat: dict) -> dict:
    """Flat settings -> the ``models`` entry ({..., "train": {...}} for training overrides)."""
    from stockml.config import PER_MODEL_TRAIN
    from stockml.models.params import SPECS

    neural = SPECS[model].neural
    own = {k: v for k, v in flat.items() if not (neural and k in PER_MODEL_TRAIN)}
    train = {k: v for k, v in flat.items() if neural and k in PER_MODEL_TRAIN}
    return {**own, **({"train": train} if train else {})}


def luck_gain(ics: list[float]) -> float:
    """How far the best of these trials is expected to beat their average by chance alone."""
    from stockml.portfolio.overfitting import expected_max_sharpe

    ics = np.asarray([v for v in ics if np.isfinite(v)], dtype=float)
    return expected_max_sharpe(len(ics), float(ics.var(ddof=1))) if len(ics) > 2 else float("nan")


def tune(exp_dir: Path, model: str, trials: int = 20, seed: int = 0, max_minutes: float = 0.0,
         out: Path | None = None, data=None) -> Path:
    """Run the search; returns the output folder. ``data``: the experiment's data, if already built."""
    from stockml.config import load_config, split_model_params, train_for
    from stockml.data.dataset import build_market_data
    from stockml.evaluation import evaluate
    from stockml.models.registry import build_predictor
    from stockml.training.run_logger import RunLogger

    exp_dir = Path(exp_dir)
    cfg = load_config(exp_dir / "config.json")
    space = search_space(model)
    out = Path(out or exp_dir / "tuning" / f"{model}_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    status = lambda **kw: (out / "status.json").write_text(json.dumps(  # noqa: E731
        {"model": model, "trials": trials, "updated": time.time(), **kw}), encoding="utf-8")
    status(state="loading data", done=0)
    print(f"Tuning {model} on {exp_dir.name}: {trials} trials, judged on the validation period. "
          f"Searching {', '.join(space)}.", flush=True)
    data = data if data is not None else build_market_data(cfg.data)
    current = cfg.models.get(model, {})
    base_own, base_train = split_model_params(current)
    base_flat = {**base_own, **base_train}
    rng = np.random.default_rng(seed)
    started, results = time.time(), []
    (out / "config.json").write_text(json.dumps({"experiment": str(exp_dir), "model": model, "trials": trials,
                                                 "seed": seed, "space": space, "current": current}, default=str), encoding="utf-8")
    for k in range(trials):
        if max_minutes and time.time() - started > max_minutes * 60:
            print(f"Time limit of {max_minutes:g} minutes reached after {k} trials.", flush=True)
            break
        tried = {} if k == 0 else sample(space, rng)          # trial 0: the current settings
        flat = {**base_flat, **tried}
        params = _split(model, flat)
        status(state="running", done=k, trial=k + 1)
        t0 = time.time()
        row = {"trial": k, "settings": tried, "params": params}
        try:
            cfg.models[model] = params
            own, _ = split_model_params(params)
            predictor = build_predictor(model, own, train_for(cfg, model))
            work = out / "_work"                     # logs and checkpoints of the trial: not kept
            predictor.fit(data, RunLogger(work))
            summary = evaluate(predictor.predict(data, "valid"), data, "valid", cfg.backtest)["summary"]
            shutil.rmtree(work, ignore_errors=True)
            row.update(valid_rank_ic=float(summary.get("rank_ic", np.nan)),
                       valid_t=float(summary.get("rank_ic_tstat", np.nan)),
                       valid_sharpe=float(summary.get("long_short_net_sharpe", np.nan)))
        except Exception as error:                  # e.g. sizes that don't fit together: skip
            row.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()[-2000:])
        row["seconds"] = time.time() - t0
        results.append(row)
        with (out / "trials.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        label = "current settings" if k == 0 else ", ".join(f"{n}={v}" for n, v in tried.items())
        score = f"valid rank IC {row['valid_rank_ic']:+.4f}" if "valid_rank_ic" in row else f"FAILED {row['error']}"
        print(f"  [{k + 1}/{trials}] {score}  ({label})  [{row['seconds']:.0f} s]", flush=True)

    scored = [r for r in results if np.isfinite(r.get("valid_rank_ic", np.nan))]
    if not scored:
        status(state="failed", done=len(results), error="every trial failed")
        raise RuntimeError("Every trial failed; see trials.jsonl.")
    best = max(scored, key=lambda r: r["valid_rank_ic"])
    baseline = next((r for r in scored if r["trial"] == 0), None)
    ics = [r["valid_rank_ic"] for r in scored]
    best_info = {"trial": best["trial"], "params": best["params"], "settings": best["settings"],
                 "valid_rank_ic": best["valid_rank_ic"], "valid_t": best.get("valid_t"),
                 "current_rank_ic": baseline["valid_rank_ic"] if baseline else None,
                 "average_rank_ic": float(np.mean(ics)), "luck_gain": luck_gain(ics), "trials": len(scored)}
    (out / "best.json").write_text(json.dumps(best_info, indent=2, default=str), encoding="utf-8")
    status(state="done", done=len(results))
    gain = best["valid_rank_ic"] - float(np.mean(ics))
    print(f"Best: trial {best['trial']}, valid rank IC {best['valid_rank_ic']:+.4f} "
          f"(current settings {best_info['current_rank_ic']:+.4f}). Best minus average {gain:+.4f}; "
          f"expected from luck alone with {len(scored)} trials: {best_info['luck_gain']:+.4f}.", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-dir", required=True, help="a finished experiment (its data and settings are used)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-minutes", type=float, default=0.0, help="stop starting new trials after this")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    tune(Path(args.exp_dir), args.model, args.trials, args.seed, args.max_minutes,
         Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
