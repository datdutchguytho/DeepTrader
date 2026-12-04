"""Check an experiment's settings before training: warnings and suggested values.

``check(cfg, n_stocks, n_days)`` looks at the amount of data, the chosen models and their
hyper-parameters, and returns a list of ``Advice``:

* ``error``: will fail or is certainly wrong (e.g. ``hidden_size`` not divisible by ``n_heads``,
  a missing package);
* ``warning``: will run, but probably not as you want (overfitting, memory, settings ignored);
* ``tip``: a better value is likely.

Each piece of advice can carry a ``fix``: the settings it would change, which the Train page
can apply with one click. The rules are rules of thumb, not guarantees.

No heavy imports here (no torch, no lightgbm): the dashboard calls this on every change.
"""

from __future__ import annotations

import ast
import importlib.util
from dataclasses import asdict, dataclass, field
from pathlib import Path

from stockml.config import ExperimentConfig, split_model_params, train_for

ATTENTION = {"itransformer", "cross_attention", "cross_attention_off", "dtml", "master"}
NEURAL = ATTENTION | {"lstm", "gru", "gru_t", "factorvae"}
DISTRIBUTIONAL = {"gru_t", "factorvae"}
ZERO_SHOT = {"chronos", "kronos"}
NOTHING_TO_TRAIN = {"random", "historical_mean", "momentum", "reversal", "ewma_vol", "garch"}

# (size parameter, heads parameter) that PyTorch's multi-head attention needs divisible
HEADS = {"itransformer": [("d_model", "n_heads")], "cross_attention": [("hidden_size", "n_heads")],
         "cross_attention_off": [("hidden_size", "n_heads")], "dtml": [("hidden_size", "n_heads")],
         "master": [("d_model", "t_heads"), ("d_model", "s_heads")]}
SIZE_PARAM = {"itransformer": "d_model", "master": "d_model"}          # others: hidden_size


@dataclass
class Advice:
    level: str                       # error | warning | tip
    topic: str                       # a model name, "data" or "training"
    message: str
    fix: dict = field(default_factory=dict)   # {"train": {...}, "data": {...}, "models": {model: {...}}}


def defaults_of(model: str) -> dict:
    """A model's constructor defaults, read from its source code (without importing it)."""
    from stockml.models.registry import NEURAL_NETS, OTHER_PREDICTORS

    if model in NEURAL_NETS:
        path, preset = NEURAL_NETS[model]
    elif model in OTHER_PREDICTORS:
        path, preset = OTHER_PREDICTORS[model], {}
    else:
        return {}
    module, cls = path.split(":")
    spec = importlib.util.find_spec(module)
    if spec is None or not spec.origin:
        return dict(preset)
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    args = item.args.args[1:]
                    values = item.args.defaults
                    out = {}
                    for arg, default in zip(args[len(args) - len(values):], values):
                        try:
                            out[arg.arg] = ast.literal_eval(default)
                        except ValueError:
                            out[arg.arg] = None
                    for arg in args[: len(args) - len(values)]:
                        out.setdefault(arg.arg, None)          # required (filled in by the runner)
                    return {**out, **preset}
    return dict(preset)


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def check(cfg: ExperimentConfig, n_stocks: int | None, n_days: int | None) -> list[Advice]:
    out: list[Advice] = []
    models = list(cfg.models)
    t, d = cfg.train, cfg.data
    neural = [m for m in models if m in NEURAL]

    # ------------------------------------------------------------------ data size --
    if n_days:
        usable = max(n_days - d.lookback, 0)
        train_days = int(usable * d.train_frac) if not d.train_end else None
        valid_days = int(usable * d.valid_frac) if not d.valid_end else None
        test_days = usable - (train_days or 0) - (valid_days or 0) if train_days is not None and valid_days else None
        if train_days is not None and train_days < 250 and neural:
            out.append(Advice("warning", "data",
                              f"Only ~{train_days} training days: neural networks will mostly learn noise. "
                              "Use more history, or rely on LightGBM and the baselines."))
        if valid_days is not None and valid_days < 120:
            out.append(Advice("warning", "data",
                              f"Only ~{valid_days} validation days: early stopping and the automatic blend "
                              "selection become noisy (a daily IC of 0.03 needs ~250 days to be told apart "
                              "from luck).", fix={"data": {"valid_frac": round(min(0.25, 150 / usable), 2)}}
                              if usable > 600 else {}))
        if test_days is not None and test_days < 120:
            out.append(Advice("warning", "data",
                              f"Only ~{test_days} test days: test results will be mostly luck."))
        if "momentum" in models and n_days < 300:
            out.append(Advice("warning", "momentum", "Momentum needs a long price history; with "
                              f"{n_days} days it starts late."))
        if d.lookback > 60 and neural:
            out.append(Advice("tip", "training", f"A lookback of {d.lookback} days makes recurrent and attention "
                              "models slow; most of the daily signal is in the last 10-20 days.",
                              fix={"data": {"lookback": 20}}))
        if d.walk_forward_folds > 1 and test_days:
            fit = 1 + max(int((usable - (valid_days or 0) - test_days - 120) // test_days), 0)
            if fit < d.walk_forward_folds:
                out.append(Advice("warning", "data",
                                  f"Only {fit} of {d.walk_forward_folds} walk-forward folds fit (every earlier "
                                  f"fold moves the ~{test_days}-day test window back and needs 120 training "
                                  "days); the rest are skipped.", fix={"data": {"walk_forward_folds": max(fit, 1)}}))
    if d.walk_forward_folds > 1 and neural:
        out.append(Advice("tip", "training", f"Walk-forward with {d.walk_forward_folds} folds trains every "
                          f"neural network {d.walk_forward_folds} times: expect about {d.walk_forward_folds}x "
                          "the training time."))
    if d.embargo_days < 1:
        out.append(Advice("warning", "data", "embargo_days = 0: the last training label is the first validation "
                          "day's return, a small look-ahead. Use at least 1.", fix={"data": {"embargo_days": 1}}))

    # ----------------------------------------------------------- training settings --
    # Models with the same effective training settings are checked together; a model's own
    # override (models: {m: {train: {...}}}) gets the fix, otherwise the shared section does.
    groups: dict[tuple, list[str]] = {}
    for m in neural:
        groups.setdefault(tuple(sorted(asdict(train_for(cfg, m)).items())), []).append(m)
    for group in groups.values():
        t = train_for(cfg, group[0])
        label = "training" if len(groups) == 1 else ", ".join(group)

        def tf(values: dict, group=group) -> dict:
            fix: dict = {}
            for key, value in values.items():
                own = [m for m in group if key in split_model_params(cfg.models.get(m))[1]]
                for m in own:
                    fix.setdefault("models", {}).setdefault(m, {}).setdefault("train", {})[key] = value
                if len(own) < len(group):
                    fix.setdefault("train", {})[key] = value
            return fix

        if t.patience >= t.epochs:
            out.append(Advice("warning", label, f"patience ({t.patience}) ≥ epochs ({t.epochs}): early "
                              "stopping never triggers, so the last epoch's weights compete with the best.",
                              fix=tf({"patience": max(2, t.epochs // 4)})))
        if t.lr > 1e-2:
            out.append(Advice("warning", label, f"Learning rate {t.lr:g} is high for AdamW; training may "
                              "diverge.", fix=tf({"lr": 1e-3})))
        if t.lr < 1e-5:
            out.append(Advice("tip", label, f"Learning rate {t.lr:g} is very low; training will barely "
                              "move.", fix=tf({"lr": 1e-4})))
        if n_days:
            train_days = max(int((n_days - d.lookback) * d.train_frac), 1)
            steps = train_days / max(t.batch_size, 1)
            if steps < 20:
                new = max(1, train_days // 40)
                out.append(Advice("tip", label, f"batch_size {t.batch_size} gives only ~{steps:.0f} gradient "
                                  f"steps per epoch; a smaller batch learns more per epoch.",
                                  fix=tf({"batch_size": new})))
        if n_stocks:
            attention = [m for m in group if m in ATTENTION]
            if attention:
                heads = max(int(split_model_params(cfg.models.get(m))[0].get("n_heads", 4)) for m in attention)
                # attention weights per layer: batch x heads x N x N floats, ~3x for training
                gb = t.batch_size * heads * n_stocks ** 2 * 4 * 3 / 1e9
                if gb > 2:
                    fit = max(1, int(t.batch_size * 2 / gb))
                    out.append(Advice("warning", ", ".join(attention),
                                      f"Attention across {n_stocks} stocks needs ~{gb:.1f} GB per layer with "
                                      f"batch_size {t.batch_size}: may run out of memory (the worker is then "
                                      "killed).", fix=tf({"batch_size": fit})))
        if t.mc_dropout_samples > 0:
            no_dropout = [m for m in group if float(split_model_params(cfg.models.get(m))[0].get("dropout",
                                                     defaults_of(m).get("dropout") or 0) or 0) == 0]
            if no_dropout:
                out.append(Advice("warning", ", ".join(no_dropout), "mc_dropout_samples > 0 but dropout is 0: "
                                  "every sample is the same, so there is no uncertainty to measure."))
            out.append(Advice("tip", label, f"MC dropout predicts {t.mc_dropout_samples} extra times per "
                              "model: prediction takes that much longer."))
        if t.loss == "ic":
            dist = [m for m in group if m in DISTRIBUTIONAL]
            if dist:
                out.append(Advice("tip", ", ".join(dist), "loss = ic is ignored here: these models train on "
                                  "their likelihood."))
        if t.monitor == "rank_ic" and any(m in DISTRIBUTIONAL for m in group):
            out.append(Advice("tip", ", ".join(m for m in group if m in DISTRIBUTIONAL),
                              "These models early-stop on the validation loss (likelihood), not on rank IC."))
    if not neural and models and all(m in NOTHING_TO_TRAIN | ZERO_SHOT | {"lightgbm"} for m in models):
        out.append(Advice("tip", "training", "None of the chosen models is a neural network: the training "
                          "settings (epochs, batch size, learning rate, ...) don't apply."))

    # ------------------------------------------------------------ per model --
    for model in models:
        params, _ = split_model_params(cfg.models.get(model))
        defaults = defaults_of(model)
        known = set(defaults) | {"cell", "use_cross_attention"}
        unknown = sorted(k for k in params if known and k not in known)
        if unknown:
            out.append(Advice("warning", model, f"Unknown hyper-parameter(s) {', '.join(unknown)} (ignored). "
                              f"Known: {', '.join(sorted(k for k in known if k not in ('n_features', 'n_stocks', 'lookback', 'n_market_features')))}."))
        value = {**defaults, **params}
        for size, heads in HEADS.get(model, []):
            if value.get(size) and value.get(heads) and int(value[size]) % int(value[heads]):
                out.append(Advice("error", model, f"{size} = {value[size]} is not divisible by {heads} = "
                                  f"{value[heads]} (multi-head attention splits the size over the heads).",
                                  fix={"models": {model: {size: int(value[heads]) * max(1, round(int(value[size]) / int(value[heads])))}}}))
        drop = value.get("dropout")
        if drop is not None and float(drop) >= 0.5:
            out.append(Advice("warning", model, f"dropout = {drop} is very high; 0.1-0.3 is usual.",
                              fix={"models": {model: {"dropout": 0.2}}}))
        size_name = SIZE_PARAM.get(model, "hidden_size")
        size = value.get(size_name)
        if model in NEURAL and size and n_days and n_stocks:
            samples = max(int((n_days - d.lookback) * d.train_frac), 1) * n_stocks
            if int(size) >= 128 and samples < 200_000:
                out.append(Advice("tip", model, f"{size_name} = {size} is large for ~{samples:,} training "
                                  "examples (days x stocks); 32-64 usually generalises better.",
                                  fix={"models": {model: {size_name: 64}}}))
        if model == "factorvae" and n_stocks:
            if int(value.get("n_portfolios") or 32) > n_stocks:
                out.append(Advice("warning", model, f"n_portfolios = {value.get('n_portfolios')} > {n_stocks} "
                                  "stocks.", fix={"models": {model: {"n_portfolios": max(2, n_stocks // 2)}}}))
            if int(value.get("n_factors") or 8) > int(value.get("n_portfolios") or 32):
                out.append(Advice("warning", model, "n_factors > n_portfolios: the factors can't be identified."))

        # packages and downloads
        if model == "lightgbm" and not _installed("lightgbm"):
            out.append(Advice("error", model, "lightgbm is not installed: pip install -e ."))
        if model == "garch" and not _installed("arch"):
            out.append(Advice("error", model, "The arch package is missing: pip install -e ."))
        if model == "chronos":
            if not _installed("chronos"):
                out.append(Advice("error", model, 'Chronos is not installed: pip install -e ".[pretrained]"'))
            out.append(Advice("tip", model, "Downloads its weights from Hugging Face on first use (internet "
                              "needed). Zero-shot: nothing is trained."))
            if value.get("max_days") in (None, 0) and n_stocks and n_stocks > 200:
                out.append(Advice("tip", model, f"Scoring every day for {n_stocks} stocks on a CPU is slow; "
                                  "max_days: 250 scores only the last year of each period.",
                                  fix={"models": {model: {"max_days": 250}}}))
        if model == "kronos":
            repo = Path(value.get("repo_path") or "external/Kronos")
            if not (repo / "model" / "kronos.py").exists():
                out.append(Advice("error", model, f"Kronos's code is not at {repo}: run `git clone "
                                  "https://github.com/shiyu-coder/Kronos external/Kronos` in the repo folder."))
            if not _installed("einops"):
                out.append(Advice("error", model, 'Kronos needs einops: pip install -e ".[pretrained]"'))
            if n_stocks and n_stocks > 300 and int(value.get("batch_size") or 64) > 64:
                out.append(Advice("tip", model, "Large batch_size with many stocks can run out of memory.",
                                  fix={"models": {model: {"batch_size": 64}}}))
    if "cross_attention_off" in models and "cross_attention" not in models:
        out.append(Advice("tip", "cross_attention_off", "This is the ablation of cross_attention; it is only "
                          "informative next to cross_attention."))
    order = {"error": 0, "warning": 1, "tip": 2}
    return sorted(out, key=lambda a: order[a.level])


def merge_fixes(advice: list[Advice]) -> dict:
    """All suggested changes together: {"train": {...}, "data": {...}, "models": {m: {...}}}."""
    merged: dict = {"train": {}, "data": {}, "models": {}}
    for a in advice:
        for section, values in a.fix.items():
            if section == "models":
                for model, params in values.items():
                    target = merged["models"].setdefault(model, {})
                    for key, value in params.items():
                        if key == "train":
                            target.setdefault("train", {}).update(value)
                        else:
                            target[key] = value
            else:
                merged[section].update(values)
    return merged
