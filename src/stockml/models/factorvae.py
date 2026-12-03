"""FactorVAE: a probabilistic factor model learned by a variational autoencoder.

Duan, Wang, Zhang, Wang & Xu, "FactorVAE: A Probabilistic Dynamic Factor Model Based on
Variational Autoencoder for Predicting Cross-Sectional Stock Returns", AAAI 2022.

**The idea.** Finance has long described returns with a *factor model*: each stock's
return = its own part (alpha) + its sensitivities (betas) x a few common factors
(market, sectors, styles) + noise. FactorVAE learns all of that from data, with
uncertainty:

    return_i ~ Normal( mu_alpha_i + sum_k beta_ik * mu_k ,
                       sigma_alpha_i^2 + sum_k beta_ik^2 * sigma_k^2 )

where factor k tomorrow is Normal(mu_k, sigma_k^2). Because all stocks share the same
factors, the model also implies how stocks move *together*:
``cov(i, j) = sum_k beta_ik * beta_jk * sigma_k^2`` (+ sigma_alpha_i^2 when i = j).
That covariance is exactly what a portfolio optimiser needs, so the Portfolio page can
use FactorVAE as its risk model.

**The VAE trick.** Factors are not observed. During training a *factor encoder* is
allowed to look at tomorrow's actual returns and work out which factor values explain
them best (the "posterior"). A *factor predictor* has to guess the factors from today's
information only (the "prior"). Training makes the decoder reconstruct returns from the
posterior factors, and pulls the prior towards the posterior (a KL-divergence penalty).
At prediction time only the prior is used, so nothing from the future leaks in.

    stock features --(Linear, GRU)--> e_i                         feature extractor
    e, tomorrow's returns --(portfolios, Linear)--> posterior    factor encoder  (training only)
    e --(K attention heads over stocks, MLP)--> prior            factor predictor
    e, factors --(alpha layer, beta layer)--> return distribution factor decoder

**Differences from the paper.** Targets are in volatility units (tomorrow's return / the
stock's 20-day volatility, see ``DistributionNet``) instead of raw returns, so a few
volatile stocks do not dominate; the factor predictor uses masked softmax attention
instead of ReLU-normalised cosine attention, which handles missing stocks more simply.
The paper trains on Chinese A-shares with the Alpha158 features; here it uses the
shared feature set.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from stockml.models.layers import flatten_stocks
from stockml.models.stocknet import DistributionNet


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=dim).nan_to_num(0.0)


class FactorVAE(DistributionNet):
    def __init__(self, n_features: int, hidden_size: int = 32, n_factors: int = 8, n_portfolios: int = 32,
                 dropout: float = 0.1, kl_weight: float = 1.0, num_layers: int = 1, **_):
        super().__init__()
        self.kl_weight = kl_weight
        # feature extractor
        self.proj = nn.Sequential(nn.Linear(n_features, hidden_size), nn.LeakyReLU())
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        # factor encoder (posterior; sees tomorrow's returns, training only)
        self.portfolio_weights = nn.Linear(hidden_size, n_portfolios)
        self.post_mu = nn.Linear(n_portfolios, n_factors)
        self.post_sigma = nn.Linear(n_portfolios, n_factors)
        # factor decoder
        self.alpha_hidden = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.LeakyReLU())
        self.alpha_mu = nn.Linear(hidden_size, 1)
        self.alpha_sigma = nn.Linear(hidden_size, 1)
        self.beta = nn.Linear(hidden_size, n_factors)
        # factor predictor (prior): one attention head per factor
        self.queries = nn.Parameter(torch.randn(n_factors, hidden_size) / hidden_size ** 0.5)
        self.keys = nn.Linear(hidden_size, hidden_size)
        self.values = nn.Linear(hidden_size, hidden_size)
        self.prior_hidden = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.LeakyReLU())
        self.prior_mu = nn.Linear(hidden_size, 1)
        self.prior_sigma = nn.Linear(hidden_size, 1)
        self._last: dict[str, torch.Tensor] = {}

    # --------------------------------------------------------------- building blocks --
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, L, F) -> e (B, N, H): one embedding per stock."""
        per_stock, b, n = flatten_stocks(x)
        outputs, _ = self.gru(self.proj(per_stock))
        return self.dropout(outputs[:, -1]).view(b, n, -1)

    def decoder_parts(self, e: torch.Tensor):
        h = self.alpha_hidden(e)
        mu_alpha = self.alpha_mu(h).squeeze(-1)                        # (B, N)
        sigma_alpha = F.softplus(self.alpha_sigma(h)).squeeze(-1) + 1e-3
        beta = self.beta(e)                                           # (B, N, K)
        return mu_alpha, sigma_alpha, beta

    def prior(self, e: torch.Tensor, mask: torch.Tensor):
        """Factor distribution predicted from today's information: (B, K) mean and std."""
        scores = torch.einsum("kh,bnh->bkn", self.queries, self.keys(e)) / e.shape[-1] ** 0.5
        weights = masked_softmax(scores, mask.unsqueeze(1), dim=-1)    # (B, K, N): attention over stocks
        h = self.prior_hidden(torch.einsum("bkn,bnh->bkh", weights, self.values(e)))
        return self.prior_mu(h).squeeze(-1), F.softplus(self.prior_sigma(h)).squeeze(-1) + 1e-3

    def posterior(self, e: torch.Tensor, mask: torch.Tensor, y: torch.Tensor):
        """Factor distribution that best explains tomorrow's returns y (training only)."""
        weights = masked_softmax(self.portfolio_weights(e), mask.unsqueeze(-1), dim=1)  # (B, N, M)
        portfolio_returns = torch.einsum("bnm,bn->bm", weights, y)
        return self.post_mu(portfolio_returns), F.softplus(self.post_sigma(portfolio_returns)) + 1e-3

    @staticmethod
    def returns_given_factors(mu_alpha, sigma_alpha, beta, mu_z, sigma_z):
        loc = mu_alpha + torch.einsum("bnk,bk->bn", beta, mu_z)
        var = sigma_alpha ** 2 + torch.einsum("bnk,bk->bn", beta ** 2, sigma_z ** 2)
        return loc, var.sqrt()

    # ------------------------------------------------------------ DistributionNet API --
    def scaled_distribution(self, x, market, mask):
        e = self.extract(x)
        mu_alpha, sigma_alpha, beta = self.decoder_parts(e)
        mu_z, sigma_z = self.prior(e, mask)
        self._last = {"beta": beta, "sigma_z": sigma_z, "sigma_alpha": sigma_alpha}
        loc, scale = self.returns_given_factors(mu_alpha, sigma_alpha, beta, mu_z, sigma_z)
        return loc, scale, None  # normal distribution

    def distribution(self, x, market, mask, vol):
        loc, scale, df = super().distribution(x, market, mask, vol)
        # Risk model in plain return units: cov = X X' + diag(idio)
        self._last["factor_exposure"] = vol.unsqueeze(-1) * self._last["beta"] * self._last["sigma_z"].unsqueeze(1)
        self._last["idio_var"] = (vol * self._last["sigma_alpha"]) ** 2
        return loc, scale, df

    def extra_outputs(self) -> dict[str, torch.Tensor]:
        return {name: self._last[name] for name in ("factor_exposure", "idio_var") if name in self._last}

    def loss(self, x, market, mask, y_raw, vol) -> torch.Tensor:
        y = (y_raw / vol).clamp(-20, 20) * mask
        e = self.extract(x)
        mu_alpha, sigma_alpha, beta = self.decoder_parts(e)
        mu_post, sigma_post = self.posterior(e, mask, y)
        mu_prior, sigma_prior = self.prior(e, mask)

        # 1. reconstruction: how likely are tomorrow's returns given the posterior factors
        loc, scale = self.returns_given_factors(mu_alpha, sigma_alpha, beta, mu_post, sigma_post)
        log_p = torch.distributions.Normal(loc, scale).log_prob(y)
        m = mask.float()
        reconstruction = -(log_p * m).sum() / m.sum().clamp(min=1)
        # 2. KL divergence: pull the prior (today's guess) towards the posterior
        kl = torch.distributions.kl_divergence(torch.distributions.Normal(mu_post, sigma_post),
                                               torch.distributions.Normal(mu_prior, sigma_prior)).sum(-1).mean()
        return reconstruction + self.kl_weight * kl / mask.shape[1]  # KL per stock, comparable scale
