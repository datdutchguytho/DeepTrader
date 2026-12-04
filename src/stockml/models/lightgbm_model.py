"""LightGBM on hand-made features: the strongest "classical" baseline.

Gradient-boosted decision trees (Ke et al., 2017) are hard to beat on tabular
features. Every (day, stock) pair becomes one row; the columns are the stock's
features today plus a few lagged copies. Trees cannot look across stocks, so the
only cross-stock information they get is what the features already contain
(features are standardised against all stocks on the same day).
"""

from __future__ import annotations

import time

try:
    import lightgbm as lgb
except OSError as error:   # macOS: the compiled library needs the OpenMP runtime
    if "libomp" in str(error):
        raise ImportError("LightGBM needs the OpenMP library on macOS. Install it once with Homebrew: "
                          "`brew install libomp` (Homebrew: https://brew.sh), then start again.") from error
    raise
import numpy as np

from stockml.data.dataset import MarketData
from stockml.models.base import Predictor


class LightGBMModel(Predictor):
    name = "lightgbm"

    def __init__(self, lags: tuple[int, ...] = (0, 1, 2, 4, 9), num_boost_round: int = 1000,
                 early_stopping_rounds: int = 50, **params):
        self.lags = list(lags)
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.params = {
            "objective": "regression", "learning_rate": 0.02, "num_leaves": 31,
            "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8,
            "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, **params,
        }

    # -- tabular view of the data ---------------------------------------------------
    def _table(self, data: MarketData, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return X (days*N, F*lags), y (days*N,), and mask (days*N,)."""
        days = data.splits[split]
        lagged = [data.stock_features[days - lag] for lag in self.lags]  # each (D, N, F)
        x = np.concatenate(lagged, axis=-1)
        n_days, n_stocks, n_cols = x.shape
        return (x.reshape(-1, n_cols), data.label[days].reshape(-1), data.mask[days].reshape(-1))

    def feature_names(self, data: MarketData) -> list[str]:
        return [f"{name}_lag{lag}" for lag in self.lags for name in data.stock_feature_names]

    def fit(self, data: MarketData, logger) -> None:
        x_train, y_train, m_train = self._table(data, "train")
        x_valid, y_valid, m_valid = self._table(data, "valid")
        names = self.feature_names(data)
        train_set = lgb.Dataset(x_train[m_train], y_train[m_train], feature_name=names)
        valid_set = lgb.Dataset(x_valid[m_valid], y_valid[m_valid], reference=train_set)

        start = time.time()

        best = {"iteration": 0, "loss": np.inf, "results": []}

        def log_progress(env: lgb.callback.CallbackEnv) -> None:
            valid_loss = [v for name, _, v, _ in env.evaluation_result_list if name == "valid"]
            if valid_loss and valid_loss[0] < best["loss"]:
                best.update(iteration=env.iteration + 1, loss=valid_loss[0], results=env.evaluation_result_list)
            if logger.finish_requested():   # "Finish now" on the Monitor page: keep the best round so far
                raise lgb.callback.EarlyStopException(best["iteration"] or env.iteration + 1,
                                                      best["results"] or env.evaluation_result_list)
            # Report every 10 rounds so the dashboard can draw a live learning curve.
            if env.iteration % 10 == 0:
                scores = {f"{data_name}_loss": value for data_name, _, value, _ in env.evaluation_result_list}
                logger.log_epoch({"epoch": env.iteration, **scores, "epoch_time": time.time() - start})
                logger.status("training", progress=env.iteration / self.num_boost_round)

        self.booster = lgb.train(
            self.params, train_set, num_boost_round=self.num_boost_round,
            valid_sets=[train_set, valid_set], valid_names=["train", "valid"],
            callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False), log_progress],
        )
        self.names = names

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        x, _, _ = self._table(data, split)
        scores = self.booster.predict(x, num_iteration=self.booster.best_iteration)
        return scores.reshape(len(data.splits[split]), data.n_stocks)

    def insights(self) -> dict[str, np.ndarray]:
        return {
            "feature_importance": self.booster.feature_importance("gain"),
            "feature_importance_names": np.array(self.names),
        }
