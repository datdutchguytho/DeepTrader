"""Base class for the PyTorch networks (see ``base.py`` for the general interface)."""

from __future__ import annotations

import torch
from torch import nn


class StockNet(nn.Module):
    """Base class for neural networks that score all stocks of a day at once.

    forward(x, market, mask) -> scores
        x      : (B, N, L, F)  stock features for B days, N stocks, L lookback days
        market : (B, L, M)     market features
        mask   : (B, N)        True for stocks that exist on that day
        scores : (B, N)
    """

    def forward(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def insight_tensors(self) -> dict[str, torch.Tensor]:
        """Interpretability tensors from the *last* forward pass, each with a leading
        batch dimension B. The trainer averages them over the test set. Examples:
        ``stock_attention`` (B, N, N), ``temporal_attention`` (B, L), ``feature_gate`` (B, F).
        """
        return {}


class DistributionNet(StockNet):
    """Base class for networks that forecast a *distribution* of tomorrow's return.

    Returns differ a lot in size between stocks and over time, so these networks work
    in "volatility units": the target is ``y_raw / vol`` (tomorrow's return divided by the
    stock's recent volatility, which is roughly unit-sized for every stock). The network
    predicts a Student-t distribution in those units, and ``distribution`` converts it
    back to plain returns. The network therefore only has to learn how tomorrow
    *differs* from the recent past, not the overall level.

    Subclasses implement ``scaled_distribution`` (and may override ``loss``, as FactorVAE
    does). ``forward`` returns the expected return, so ranking metrics keep working.
    """

    def scaled_distribution(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor):
        """Return (loc, scale, df), each (B, N), in volatility units. ``df`` may be None (normal)."""
        raise NotImplementedError

    def distribution(self, x, market, mask, vol):
        """(loc, scale, df) in plain return units."""
        loc, scale, df = self.scaled_distribution(x, market, mask)
        return loc * vol, scale * vol, df

    def forward(self, x, market, mask):
        loc, _, _ = self.scaled_distribution(x, market, mask)
        return loc

    def loss(self, x, market, mask, y_raw, vol) -> torch.Tensor:
        """Training loss. By default the negative log-likelihood of the forecast."""
        return self.predictive_nll(x, market, mask, y_raw, vol)

    def predictive_nll(self, x, market, mask, y_raw, vol) -> torch.Tensor:
        """Negative log-likelihood of the realised returns under the forecast (in volatility
        units). Used for validation and early stopping of every distribution network."""
        loc, scale, df = self.scaled_distribution(x, market, mask)
        target = (y_raw / vol).clamp(-20, 20)  # a 20-sigma day is almost certainly a data error
        if df is None:
            log_p = torch.distributions.Normal(loc, scale).log_prob(target)
        else:
            log_p = torch.distributions.StudentT(df, loc, scale).log_prob(target)
        mask = mask.float()
        return -(log_p * mask).sum() / mask.sum().clamp(min=1)

    def extra_outputs(self) -> dict[str, torch.Tensor]:
        """Optional per-day arrays from the last ``distribution`` call (e.g. factor exposures)."""
        return {}
