"""Chronos-Bolt (Amazon) as a zero-shot baseline.

Ansari et al., "Chronos: Learning the Language of Time Series", TMLR 2024
(arXiv:2403.07815). Chronos-Bolt is the faster successor. Both are general
time-series foundation models: pre-trained on many kinds of series, not
specifically on stock prices.

Chronos forecasts quantiles, so besides the score (the predicted median return) it also
gives a forecast *distribution*: the 10%-90% range is turned into a normal
distribution (width = range / 2.56), which the Distributions page scores like the
other risk models.

Install:  pip install "chronos-forecasting>=1.4"
Models:   amazon/chronos-bolt-tiny | -mini | -small | -base  (downloaded from Hugging Face)
"""

from __future__ import annotations

import numpy as np
import torch

from stockml.data.dataset import MarketData
from stockml.models.base import Distribution, Predictor
from stockml.models.pretrained import Progress, days_to_score, pick_device, wide_prices


class ChronosModel(Predictor):
    name = "chronos"

    def __init__(self, model_id: str = "amazon/chronos-bolt-small", context_length: int = 256,
                 device: str = "auto", max_days: int | None = 250, batch_size: int = 256, **_):
        self.model_id = model_id
        self.context_length = context_length
        self.device = pick_device(device)
        self.max_days = max_days
        self.batch_size = max(int(batch_size), 1)
        self.pipeline = None
        self.logger = None

    def fit(self, data: MarketData, logger) -> None:
        try:
            from chronos import BaseChronosPipeline
        except ImportError as error:
            raise ImportError('Chronos is not installed: pip install "chronos-forecasting>=1.4"') from error
        self.logger = logger
        logger.status("loading pretrained weights", model_id=self.model_id, device=self.device)
        try:
            self.pipeline = BaseChronosPipeline.from_pretrained(self.model_id, device_map=self.device,
                                                                dtype=torch.float32)
        except TypeError:   # older transformers call it torch_dtype
            self.pipeline = BaseChronosPipeline.from_pretrained(self.model_id, device_map=self.device,
                                                                torch_dtype=torch.float32)
        except OSError as error:
            raise OSError(f"Could not download {self.model_id} from Hugging Face ({error}). Check the internet "
                          "connection, or that the model name is right.") from error

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        close = wide_prices(data, "close").ffill().to_numpy()
        all_days = data.splits[split]
        scored = set(days_to_score(data, split, self.max_days).tolist())
        # NaN = "not scored"; the evaluation skips those days.
        scores = np.full((len(all_days), data.n_stocks), np.nan, dtype=np.float32)
        scale = np.full_like(scores, np.nan)

        progress, done = Progress(self.logger, split, len(scored)), 0
        for row, t in enumerate(all_days):
            if t not in scored:
                continue
            progress(done)
            done += 1
            start = max(0, t - self.context_length + 1)
            context = torch.tensor(close[start: t + 1].T, dtype=torch.float32)   # (N, context)
            # Chronos treats NaN as missing values, so late-listing stocks are fine. The first
            # argument is passed by position: it is called "context" in chronos-forecasting 1.x
            # and "inputs" in 2.x. Stocks go in batches to keep memory in check.
            parts = []
            for first in range(0, len(context), self.batch_size):
                quantiles, _ = self.pipeline.predict_quantiles(
                    context[first: first + self.batch_size], prediction_length=1, quantile_levels=[0.1, 0.5, 0.9]
                )
                parts.append(torch.as_tensor(quantiles)[:, 0, :].float().cpu().numpy())
            with np.errstate(invalid="ignore", divide="ignore"):
                q = np.concatenate(parts) / close[t][:, None] - 1.0              # (N, 3) as returns
            scores[row] = q[:, 1]
            # For a normal distribution the 10%-90% range is 2 x 1.2816 standard deviations.
            scale[row] = np.maximum((q[:, 2] - q[:, 0]) / (2 * 1.2816), 1e-5)
        self._distribution = Distribution(loc=scores.copy(), scale=scale, df=np.full(scores.shape, np.inf))
        return scores

    def predict_distribution(self, data: MarketData, split: str) -> Distribution:
        return self._distribution
