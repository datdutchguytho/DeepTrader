"""Experiment configuration.

Everything that changes the outcome of an experiment lives in one YAML file
(see ``configs/``). This module turns that YAML into typed dataclasses so the
rest of the code can write ``cfg.train.lr`` instead of ``cfg["train"]["lr"]``.

Every setting carries a one-line explanation (``opt(default, "help")``). The
dashboard's Train page shows these explanations next to each input, and
``python -m stockml.config`` prints them all.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


def opt(default: Any, help: str, choices: list | None = None):
    """A dataclass field with an explanation (and optional allowed values)."""
    metadata = {"help": help, "choices": choices}
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda: type(default)(default), metadata=metadata)
    return field(default=default, metadata=metadata)


@dataclass
class SyntheticConfig:
    """The built-in synthetic market (``data/synthetic.py``)."""

    n_stocks: int = opt(40, "number of stocks")
    n_days: int = opt(1500, "number of trading days (~252 per year)")
    n_sectors: int = opt(4, "stocks are split into this many sectors")
    n_leaders: int = opt(4, "sectors that get a 'leader' stock (one per sector)")
    lead_strength: float = opt(0.4, "how strongly followers copy their leader's move one day later "
                                    "(0 = no lead-lag; at 0.25 the models stop finding it)")
    reversal_strength: float = opt(0.05, "how much of yesterday's own move each stock gives back")
    idio_vol_spread: float = opt(0.0, "0 = every stock equally volatile; 0.5 = stock volatilities differ "
                                      "by a factor ~2-3 (for the risk models)")
    idio_garch: float = opt(0.0, "0 = no volatility clustering per stock; 0.95 = calm and wild periods "
                                 "persist for weeks, as in real data (GARCH persistence)")
    tail_df: float = opt(0.0, "0 = normal shocks; 3-5 = fat tails like real returns (Student-t degrees "
                              "of freedom)")
    seed: int = opt(0, "random seed: same seed = same market")


@dataclass
class DataConfig:
    """Which prices to use and how to split them into train / validation / test."""

    source: str = opt("dataset", "where prices come from: a saved dataset (Data page), a synthetic "
                                 "market generated on the fly, or a CSV file",
                      choices=["dataset", "synthetic", "csv"])
    dataset: str | None = opt(None, "name of a dataset saved on the Data page / with "
                                    "`python -m stockml.data.datasets` (source: dataset)")
    csv_path: str | None = opt(None, "path to a CSV with date,ticker,open,high,low,close,volume (source: csv)")
    lookback: int = opt(20, "how many past trading days each model sees")
    feature_set: str = opt("basic", "model inputs: basic (9 price + 7 market features) or extended (adds "
                                    "12-1 momentum, 52-week high, lottery effect, beta, idiosyncratic risk, "
                                    "illiquidity, learned peer groups and market regime: 18 + 12)",
                           choices=["basic", "extended"])
    peer_groups: int = opt(10, "extended features: number of peer groups (learned sectors) the stocks are "
                               "clustered into from their trailing correlations")
    train_frac: float = opt(0.6, "share of the days used for training (if no dates are given)")
    valid_frac: float = opt(0.2, "share used for validation / early stopping; the rest is the test period")
    train_end: str | None = opt(None, "last training date, e.g. 2019-12-31 (overrides the fractions)")
    valid_end: str | None = opt(None, "last validation date; the test period starts after it")
    embargo_days: int = opt(1, "days dropped between periods so a label never reaches into the next period")
    walk_forward_folds: int = opt(1, "1 = one train / validation / test split. N > 1 = walk-forward: each "
                                     "model is also retrained on N-1 earlier periods (growing training "
                                     "window), each tested on the period after it; all test periods together "
                                     "are scored as one long out-of-sample test. Takes N times as long.")
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig,
                                       metadata={"help": "settings for source: synthetic"})


@dataclass
class TrainConfig:
    """How the neural networks are trained (LightGBM and baselines ignore most of this)."""

    epochs: int = opt(30, "maximum passes over the training days")
    batch_size: int = opt(8, "trading days per gradient step (each day contains all stocks)")
    lr: float = opt(1e-3, "learning rate of the AdamW optimiser (halved when validation stalls)")
    weight_decay: float = opt(1e-5, "L2 penalty on the weights; larger = simpler models")
    patience: int = opt(6, "stop after this many epochs without a better validation score")
    monitor: str = opt("rank_ic", "validation score used for early stopping", choices=["rank_ic", "loss"])
    loss: str = opt("mse", "training loss: mean squared error, or negative daily correlation",
                    choices=["mse", "ic"])
    lr_decay_factor: float = opt(0.5, "multiply the learning rate by this when validation stalls (1 = never)")
    lr_decay_patience: int = opt(2, "epochs without a better validation score before the learning rate drops")
    grad_clip: float = opt(1.0, "clip the gradient norm to this value (stabilises training)")
    seed: int = opt(42, "random seed for weight initialisation and shuffling")
    device: str = opt("auto", "hardware: auto picks CUDA, then Apple MPS, then CPU",
                      choices=["auto", "cpu", "cuda", "mps"])
    log_every: int = opt(10, "log the training loss and update progress every N batches")
    mc_dropout_samples: int = opt(0, "0 = off; e.g. 20 = after training, predict 20 more times with dropout "
                                     "switched on and save the spread as the model's uncertainty "
                                     "(MC dropout, Gal & Ghahramani 2016)")


@dataclass
class BacktestConfig:
    """How predictions are turned into the simple portfolios on the Results page."""

    top_frac: float = opt(0.1, "long the top and short the bottom fraction of stocks each day")
    cost_bps: float = opt(5.0, "transaction cost per trade in basis points (0.01%)")
    n_quantiles: int = opt(5, "number of score groups in the quantile charts")


@dataclass
class ExperimentConfig:
    name: str = opt("experiment", "experiment name; results go to runs/<name>_<timestamp>/")
    runs_dir: str = opt("runs", "folder for all experiment results")
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    models: dict[str, dict[str, Any]] = opt({}, "model name -> hyper-parameters, run in this order")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls, values: dict[str, Any] | None):
    """Create dataclass ``cls`` from a dict, recursing into nested dataclasses."""
    values = dict(values or {})
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")

    kwargs = {}
    for name, value in values.items():
        spec = known[name]
        default = spec.default_factory() if callable(spec.default_factory) else spec.default
        if hasattr(default, "__dataclass_fields__"):
            kwargs[name] = _build(type(default), value)
        elif isinstance(value, str) and isinstance(default, float):
            kwargs[name] = float(value)  # YAML reads "1e-5" (no dot) as text
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a YAML config (``configs/*.yaml``) or a ``config.json`` saved by a run."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f) if str(path).endswith(".json") else (yaml.safe_load(f) or {})
    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    cfg = _build(ExperimentConfig, raw)
    # ``models`` may be written as a plain list in YAML: [lstm, gru, ...]
    if isinstance(cfg.models, list):
        cfg.models = {name: {} for name in cfg.models}
    cfg.models = {name: (params or {}) for name, params in cfg.models.items()}
    return cfg


# Training settings a model may set for itself (``models: {master: {train: {batch_size: 2}}}``).
# The device and the log interval stay the same for the whole experiment.
PER_MODEL_TRAIN = ("epochs", "batch_size", "lr", "weight_decay", "patience", "monitor", "loss",
                   "lr_decay_factor", "lr_decay_patience", "grad_clip", "seed", "mc_dropout_samples")


def split_model_params(params: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """A model's entry in ``models`` -> (its own hyper-parameters, its training overrides)."""
    params = dict(params or {})
    train = params.pop("train", None) or {}
    return params, dict(train)


def train_for(cfg: ExperimentConfig, model: str) -> TrainConfig:
    """The training settings of one model: the shared ``train`` section plus the model's overrides."""
    from dataclasses import replace

    _, overrides = split_model_params(cfg.models.get(model))
    unknown = sorted(set(overrides) - set(PER_MODEL_TRAIN))
    if unknown:
        raise ValueError(f"{model}: unknown training setting(s) {', '.join(unknown)}; "
                         f"a model may set {', '.join(PER_MODEL_TRAIN)}")
    types = {f.name: type(f.default) for f in fields(TrainConfig)}
    return replace(cfg.train, **{k: types[k](v) for k, v in overrides.items()})


def config_to_yaml(cfg: ExperimentConfig) -> str:
    return yaml.safe_dump(cfg.to_dict(), sort_keys=False, default_flow_style=None)


def describe(cls=ExperimentConfig, prefix: str = "") -> list[dict[str, Any]]:
    """Every setting with its default and explanation (used by the dashboard and the CLI)."""
    rows = []
    for spec in fields(cls):
        default = spec.default_factory() if callable(spec.default_factory) else spec.default
        if hasattr(default, "__dataclass_fields__"):
            rows += describe(type(default), f"{prefix}{spec.name}.")
        else:
            rows.append({"setting": prefix + spec.name, "default": default,
                         "explanation": spec.metadata.get("help", ""),
                         "choices": spec.metadata.get("choices")})
    return rows


def read_header(path: str | Path) -> str:
    """The comment block at the top of a YAML config, as plain text."""
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("# ").rstrip())
    return "\n".join(lines)


if __name__ == "__main__":
    for row in describe():
        print(f"{row['setting']:32s} {str(row['default']):12s} {row['explanation']}")
