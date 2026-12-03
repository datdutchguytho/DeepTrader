"""Model names -> classes. Add your own model here to make it available everywhere.

To add a neural network:
  1. write a ``StockNet`` subclass in its own module (copy ``rnn.py`` as a template);
  2. add one line to ``NEURAL_NETS`` below: "name": ("module:ClassName", {default params});
  3. add the name (and hyper-parameters) to the ``models:`` section of a config.

Classes are referred to by "module:Class" strings and imported only when a model is
built. This keeps PyTorch out of processes that only need LightGBM (on macOS, the
two libraries ship different OpenMP runtimes that crash when loaded together).
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from stockml.config import TrainConfig
from stockml.data.dataset import MarketData
from stockml.models.base import Distribution, Predictor

# name -> ("module:Class", default hyper-parameters). Neural networks share the Trainer.
NEURAL_NETS: dict[str, tuple[str, dict[str, Any]]] = {
    "lstm": ("stockml.models.rnn:RecurrentNet", {"cell": "lstm"}),
    "gru": ("stockml.models.rnn:RecurrentNet", {"cell": "gru"}),
    "itransformer": ("stockml.models.itransformer:ITransformer", {}),
    "dtml": ("stockml.models.dtml:DTML", {}),
    "master": ("stockml.models.master:MASTER", {}),
    "cross_attention": ("stockml.models.cross_attention:CrossStockAttention", {"use_cross_attention": True}),
    "cross_attention_off": ("stockml.models.cross_attention:CrossStockAttention", {"use_cross_attention": False}),
    # forecast a whole distribution (trained on likelihood; also scored as risk models)
    "gru_t": ("stockml.models.distributional:StudentTGRU", {}),
    "factorvae": ("stockml.models.factorvae:FactorVAE", {}),
}

# Everything else implements ``Predictor`` directly.
OTHER_PREDICTORS: dict[str, str] = {
    "random": "stockml.models.baselines:RandomScores",
    "historical_mean": "stockml.models.baselines:HistoricalMean",
    "momentum": "stockml.models.baselines:Momentum",
    "reversal": "stockml.models.baselines:ShortTermReversal",
    "lightgbm": "stockml.models.lightgbm_model:LightGBMModel",
    "ewma_vol": "stockml.models.volatility:EWMAVolatility",
    "garch": "stockml.models.volatility:GARCHModel",
    "chronos": "stockml.models.pretrained.chronos_model:ChronosModel",
    "kronos": "stockml.models.pretrained.kronos_model:KronosModel",
}

ALL_MODELS = [*OTHER_PREDICTORS, *NEURAL_NETS]

# One line per model for the dashboard (details: docs/models/ and the Model Docs page).
DESCRIPTIONS: dict[str, str] = {
    "random": "baseline: random scores. Everything should beat this",
    "historical_mean": "baseline: each stock's average past return",
    "momentum": "baseline: last 12 months' winners keep winning (skipping the last month)",
    "reversal": "baseline: yesterday's losers bounce back. The classic daily effect",
    "lightgbm": "gradient-boosted trees on hand-made features. Strong, fast, no GPU",
    "lstm": "recurrent network, one stock at a time (Fischer & Krauss 2018)",
    "gru": "like the LSTM, slightly smaller and faster",
    "itransformer": "transformer where every stock is a token, so stocks attend to each other (Liu et al. 2024)",
    "dtml": "attention LSTM per stock + attention across stocks + market context (Yoo et al. 2021)",
    "master": "market-gated features, attention within and across stocks (Li et al. 2024)",
    "cross_attention": "this repo's design: one target stock attends to all others' recent history",
    "cross_attention_off": "same network with the cross-stock attention removed (ablation)",
    "ewma_vol": "risk model: RiskMetrics exponentially weighted volatility (ranks calm stocks first)",
    "garch": "risk model: GARCH(1,1) with fat tails, fitted per stock (Bollerslev 1986)",
    "gru_t": "risk + return: GRU that forecasts a Student-t distribution (DeepAR-style, Salinas et al. 2020)",
    "factorvae": "risk + return: learned factor model with uncertainty; gives correlations (Duan et al. 2022)",
    "chronos": "pretrained time-series foundation model, zero-shot; also a forecast spread (needs 'pretrained')",
    "kronos": "pretrained candlestick foundation model, zero-shot (needs the 'pretrained' extra)",
}


def load_class(path: str) -> type:
    """Import "package.module:ClassName" and return the class."""
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


class NeuralPredictor(Predictor):
    """Adapts any ``StockNet`` to the ``Predictor`` interface using the shared Trainer."""

    def __init__(self, name: str, net_class: type, params: dict[str, Any], train_cfg: TrainConfig):
        self.name, self.net_class, self.params, self.train_cfg = name, net_class, params, train_cfg
        self._insights: dict[str, np.ndarray] = {}

    def fit(self, data: MarketData, logger) -> None:
        from stockml.training.trainer import Trainer
        from stockml.utils import pick_device, set_seed

        set_seed(self.train_cfg.seed)
        net = self.net_class(
            n_features=len(data.stock_feature_names),
            n_market_features=len(data.market_feature_names),
            n_stocks=data.n_stocks,
            lookback=data.lookback,
            **self.params,
        )
        logger.save_json("architecture.json", {
            "class": self.net_class.__name__,
            "parameters": sum(p.numel() for p in net.parameters()),
            "repr": repr(net),
        })
        self.trainer = Trainer(net, self.train_cfg, logger, pick_device(self.train_cfg.device))
        self.trainer.fit(data)

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        self._last = self.trainer.predict(data, split, collect_insights=(split == "test"),
                                          mc_samples=self.train_cfg.mc_dropout_samples)
        if self._last["insights"]:
            self._insights = self._last["insights"]
        return self._last["scores"]

    def predict_distribution(self, data: MarketData, split: str) -> Distribution | None:
        if self._last["distribution"] is None:
            return None
        loc, scale, df = self._last["distribution"]
        return Distribution(loc, scale, df, extras=self._last["extras"])

    def prediction_uncertainty(self, data: MarketData, split: str) -> np.ndarray | None:
        return self._last["uncertainty"]

    def insights(self) -> dict[str, np.ndarray]:
        return self._insights


def build_predictor(name: str, params: dict[str, Any], train_cfg: TrainConfig) -> Predictor:
    if name in NEURAL_NETS:
        path, defaults = NEURAL_NETS[name]
        return NeuralPredictor(name, load_class(path), {**defaults, **params}, train_cfg)
    if name in OTHER_PREDICTORS:
        predictor = load_class(OTHER_PREDICTORS[name])(**params)
        predictor.name = name
        return predictor
    raise ValueError(f"Unknown model '{name}'. Available: {ALL_MODELS}")
