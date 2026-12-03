"""LSTM / GRU in the style of Fischer & Krauss (2018).

Each stock is processed on its own by the *same* recurrent network (shared
weights, so every stock-day is a training example). The network reads the
stock's last L days one at a time, keeps a running memory, and the memory after
the last day is mapped to a score.

    x[stock] (L, F) -> LSTM/GRU -> hidden state at day t -> Linear -> score

What the original paper did differently: one input feature (240 standardised
daily returns), 25 LSTM units, and a classification target "beats the median
stock tomorrow". Here the inputs are the shared feature set and the target is
the standardised next-day return, so all models are compared on equal terms.

Note: this model cannot see other stocks. It is the "no cross-stock
information" reference for the attention models.
"""

from __future__ import annotations

import torch
from torch import nn

from stockml.models.stocknet import StockNet
from stockml.models.layers import flatten_stocks


class RecurrentNet(StockNet):
    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 1,
                 dropout: float = 0.1, cell: str = "lstm", **_):
        super().__init__()
        rnn_class = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_class(
            input_size=n_features, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        per_stock, b, n = flatten_stocks(x)      # (B*N, L, F)
        outputs, _ = self.rnn(per_stock)         # (B*N, L, hidden)
        last = outputs[:, -1]                    # memory after reading day t
        return self.head(self.dropout(last)).view(b, n)
