"""Experiment configuration.

Everything that changes the outcome of an experiment lives in one YAML file
(see ``configs/``). This module turns that YAML into typed dataclasses so the
rest of the code can write ``cfg.train.lr`` instead of ``cfg["train"]["lr"]``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SyntheticConfig:
    """Settings for the built-in synthetic market (see ``data/synthetic.py``)."""

    n_stocks: int = 40
    n_days: int = 1500
    n_sectors: int = 4
    n_leaders: int = 4
    lead_strength: float = 0.4
    reversal_strength: float = 0.05
    seed: int = 0


@dataclass
class DataConfig:
    # Where the prices come from: "synthetic", "yahoo" or "csv".
    source: str = "synthetic"
    # Named list of tickers from ``data/universe.py`` (used when ``tickers`` is empty).
    universe: str = "us_large_cap_50"
    tickers: list[str] = field(default_factory=list)
    start: str = "2010-01-01"
    end: str | None = None
    csv_path: str | None = None
    cache_dir: str = "data/cache"

    # How many past trading days each model sees.
    lookback: int = 20

    # Chronological split. Dates win over fractions when given.
    train_frac: float = 0.6
    valid_frac: float = 0.2
    train_end: str | None = None
    valid_end: str | None = None
    # Days dropped between splits so a label never overlaps the next split.
    embargo_days: int = 1

    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 8          # number of trading days per batch (each day holds all stocks)
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 6            # early stopping patience (epochs without improvement)
    monitor: str = "rank_ic"     # "rank_ic" (higher is better) or "loss" (lower is better)
    loss: str = "mse"            # "mse" or "ic" (negative daily Pearson correlation)
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"         # "auto", "cpu", "cuda" or "mps"
    log_every: int = 10          # log a training step every N batches


@dataclass
class BacktestConfig:
    top_frac: float = 0.1        # long the top 10%, short the bottom 10%
    cost_bps: float = 5.0        # one-way transaction cost in basis points
    n_quantiles: int = 5


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    runs_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    # Model name -> hyper-parameters. The order is the order models are run in.
    models: dict[str, dict[str, Any]] = field(default_factory=dict)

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
        default = known[name].default_factory() if callable(known[name].default_factory) else None
        if default is not None and hasattr(default, "__dataclass_fields__"):
            kwargs[name] = _build(type(default), value)
        elif isinstance(value, str) and isinstance(known[name].default, float):
            kwargs[name] = float(value)  # YAML reads "1e-5" (no dot) as text
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a YAML config (``configs/*.yaml``) or a ``config.json`` saved by a run."""
    with open(path) as f:
        raw = json.load(f) if str(path).endswith(".json") else (yaml.safe_load(f) or {})
    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    cfg = _build(ExperimentConfig, raw)
    # ``models`` may be written as a plain list in YAML: [lstm, gru, ...]
    if isinstance(cfg.models, list):
        cfg.models = {name: {} for name in cfg.models}
    cfg.models = {name: (params or {}) for name, params in cfg.models.items()}
    return cfg
