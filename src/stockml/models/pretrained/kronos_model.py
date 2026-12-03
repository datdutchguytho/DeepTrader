"""Kronos as a zero-shot baseline: a foundation model built for candlestick data.

Shi et al., "Kronos: A Foundation Model for the Language of Financial Markets",
AAAI 2026 (arXiv:2508.02739). Code: https://github.com/shiyu-coder/Kronos

Kronos turns each OHLCV candle into discrete tokens with a learned tokenizer and
is pre-trained autoregressively on >12 billion candles from 45 exchanges. Unlike
the general models (Chronos, TimesFM, Moirai) it was trained on market data
only.

Kronos is not on PyPI. Install it next to this repo:

    git clone https://github.com/shiyu-coder/Kronos external/Kronos
    pip install -e ".[pretrained]"     # not Kronos's requirements.txt: it pins old pandas

and set ``repo_path`` (default ``external/Kronos``). Weights are downloaded from
Hugging Face: NeoQuasar/Kronos-mini | Kronos-small | Kronos-base.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.data.dataset import MarketData
from stockml.models.base import Predictor
from stockml.models.pretrained import Progress, days_to_score, pick_device, wide_prices


class KronosModel(Predictor):
    name = "kronos"

    def __init__(self, repo_path: str = "external/Kronos", model_id: str = "NeoQuasar/Kronos-small",
                 tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base", context_length: int = 400,
                 device: str = "auto", sample_count: int = 1, max_days: int | None = 60, batch_size: int = 64, **_):
        self.repo_path = Path(repo_path)
        self.model_id, self.tokenizer_id = model_id, tokenizer_id
        self.context_length = context_length
        self.device = pick_device(device)
        self.logger = None
        self.sample_count = sample_count
        self.max_days = max_days
        self.batch_size = max(int(batch_size), 1)

    def fit(self, data: MarketData, logger) -> None:
        if not (self.repo_path / "model" / "kronos.py").exists():
            raise FileNotFoundError(
                f"Kronos code not found at {self.repo_path.resolve()} (Kronos is not on PyPI). In the repo folder "
                "run: git clone https://github.com/shiyu-coder/Kronos external/Kronos && "
                "pip install einops safetensors huggingface_hub"
            )
        sys.path.insert(0, str(self.repo_path.resolve()))
        try:
            from model import Kronos, KronosPredictor, KronosTokenizer  # from the Kronos repo
        except ImportError as error:
            raise ImportError(f"Kronos's code needs a package that is missing ({error}). Run: pip install -e "
                              "\".[pretrained]\"  (or: pip install einops safetensors huggingface_hub)") from error

        self.logger = logger
        logger.status("loading pretrained weights", model_id=self.model_id, device=self.device)
        try:
            tokenizer = KronosTokenizer.from_pretrained(self.tokenizer_id)
            model = Kronos.from_pretrained(self.model_id)
        except OSError as error:
            raise OSError(f"Could not download {self.model_id} / {self.tokenizer_id} from Hugging Face ({error}). "
                          "Check the internet connection and the model names.") from error
        self.predictor = KronosPredictor(model, tokenizer, device=self.device, max_context=512)

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        tables = {f: wide_prices(data, f) for f in ["open", "high", "low", "close", "volume"]}
        all_days = data.splits[split]
        scored = set(days_to_score(data, split, self.max_days).tolist())
        # NaN = "not scored"; the evaluation skips those days.
        scores = np.full((len(all_days), data.n_stocks), np.nan, dtype=np.float32)

        progress, done = Progress(self.logger, split, len(scored)), 0
        for row, t in enumerate(all_days):
            if t not in scored:
                continue
            progress(done)
            done += 1
            next_date = data.dates[t + 1] if t + 1 < len(data.dates) else data.dates[t] + pd.offsets.BDay()
            start = max(0, t - self.context_length + 1)

            # predict_batch needs equal-length histories: use stocks with a complete window.
            columns, histories = [], []
            for col, ticker in enumerate(data.tickers):
                history = pd.DataFrame({f: tables[f][ticker].iloc[start: t + 1] for f in tables})
                if not history.isna().any().any():
                    columns.append(col)
                    histories.append(history)
            if not histories:
                continue

            forecasts = []
            for first in range(0, len(histories), self.batch_size):   # batches keep memory in check
                batch = histories[first: first + self.batch_size]
                forecasts += self.predictor.predict_batch(
                    df_list=[h.reset_index(drop=True) for h in batch],
                    x_timestamp_list=[pd.Series(h.index) for h in batch],
                    y_timestamp_list=[pd.Series([next_date]) for _ in batch],
                    pred_len=1, T=1.0, top_p=0.9, sample_count=self.sample_count, verbose=False,
                )
            for col, history, forecast in zip(columns, histories, forecasts):
                scores[row, col] = forecast["close"].iloc[0] / history["close"].iloc[-1] - 1.0
        return scores
