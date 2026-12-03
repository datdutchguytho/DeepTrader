"""Model names -> classes. Add your own model here to make it available everywhere.

To add a neural network:
  1. write a ``StockNet`` subclass in its own module (copy ``rnn.py`` as a template);
  2. add one line to ``NEURAL_NETS`` below;
  3. add the name (and hyper-parameters) to the ``models:`` section of a config.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from stockml.config import TrainConfig
from stockml.data.dataset import MarketData
from stockml.models.base import Predictor, StockNet
from stockml.models.baselines import HistoricalMean, Momentum, RandomScores, ShortTermReversal
from stockml.models.cross_attention import CrossStockAttention
from stockml.models.dtml import DTML
from stockml.models.itransformer import ITransformer
from stockml.models.lightgbm_model import LightGBMModel
from stockml.models.master import MASTER
from stockml.models.rnn import RecurrentNet

# name -> (network class, default hyper-parameters)
NEURAL_NETS: dict[str, tuple[type[StockNet], dict[str, Any]]] = {
    "lstm": (RecurrentNet, {"cell": "lstm"}),
    "gru": (RecurrentNet, {"cell": "gru"}),
    "itransformer": (ITransformer, {}),
    "dtml": (DTML, {}),
    "master": (MASTER, {}),
    "cross_attention": (CrossStockAttention, {"use_cross_attention": True}),
    "cross_attention_off": (CrossStockAttention, {"use_cross_attention": False}),
}


def _pretrained(kind: str) -> Callable[..., Predictor]:
    # Imported lazily so the heavy optional dependencies are only needed when used.
    def build(**params):
        if kind == "chronos":
            from stockml.models.pretrained.chronos_model import ChronosModel
            return ChronosModel(**params)
        from stockml.models.pretrained.kronos_model import KronosModel
        return KronosModel(**params)
    return build


OTHER_PREDICTORS: dict[str, Callable[..., Predictor]] = {
    "random": RandomScores,
    "historical_mean": HistoricalMean,
    "momentum": Momentum,
    "reversal": ShortTermReversal,
    "lightgbm": LightGBMModel,
    "chronos": _pretrained("chronos"),
    "kronos": _pretrained("kronos"),
}

ALL_MODELS = [*OTHER_PREDICTORS, *NEURAL_NETS]


class NeuralPredictor(Predictor):
    """Adapts any ``StockNet`` to the ``Predictor`` interface using the shared Trainer."""

    def __init__(self, name: str, net_class: type[StockNet], params: dict[str, Any], train_cfg: TrainConfig):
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
        scores, insights = self.trainer.predict(data, split, collect_insights=(split == "test"))
        if insights:
            self._insights = insights
        return scores

    def insights(self) -> dict[str, np.ndarray]:
        return self._insights


def build_predictor(name: str, params: dict[str, Any], train_cfg: TrainConfig) -> Predictor:
    if name in NEURAL_NETS:
        net_class, defaults = NEURAL_NETS[name]
        return NeuralPredictor(name, net_class, {**defaults, **params}, train_cfg)
    if name in OTHER_PREDICTORS:
        predictor = OTHER_PREDICTORS[name](**params)
        predictor.name = name
        return predictor
    raise ValueError(f"Unknown model '{name}'. Available: {ALL_MODELS}")
