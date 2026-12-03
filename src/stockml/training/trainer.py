"""One training loop for every neural network in ``models/``.

Per epoch:
  1. shuffle the training days and take gradient steps (one batch = a few days,
     each day containing all stocks);
  2. score the validation days and compute the validation loss and daily rank IC;
  3. keep the weights with the best validation score (early stopping).

Everything is logged through ``RunLogger`` so the dashboard can draw live curves.

Networks that forecast a whole distribution (``DistributionNet``) are trained on their
own ``loss`` (the negative log-likelihood) and early-stopped on the validation loss,
because a ranking score says nothing about whether the predicted spread is right.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from stockml.config import TrainConfig
from stockml.data.dataset import MarketData
from stockml.evaluation.metrics import daily_ic
from stockml.models.stocknet import DistributionNet, StockNet
from stockml.training.run_logger import RunLogger


class DailyDataset(Dataset):
    """PyTorch view of ``MarketData``: item k is the full cross-section of one day."""

    def __init__(self, data: MarketData, split: str):
        self.data = data
        self.day_indices = data.splits[split]

    def __len__(self) -> int:
        return len(self.day_indices)

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        t = int(self.day_indices[k])
        sample = {name: torch.as_tensor(value) for name, value in self.data.window(t).items()}
        sample["day"] = torch.tensor(t)
        return sample


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the stocks that exist (mask = True)."""
    mask = mask.float()
    return ((pred - target) ** 2 * mask).sum() / mask.sum().clamp(min=1)


def masked_ic_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Negative average daily Pearson correlation: directly optimises the ranking."""
    mask = mask.float()
    count = mask.sum(1, keepdim=True).clamp(min=2)
    p = (pred - (pred * mask).sum(1, keepdim=True) / count) * mask
    t = (target - (target * mask).sum(1, keepdim=True) / count) * mask
    corr = (p * t).sum(1) / ((p.pow(2).sum(1) * t.pow(2).sum(1)).sqrt() + 1e-8)
    return -corr.mean()


LOSSES = {"mse": masked_mse, "ic": masked_ic_loss}


class Trainer:
    def __init__(self, net: StockNet, cfg: TrainConfig, logger: RunLogger, device: torch.device):
        self.net = net.to(device)
        self.cfg = cfg
        self.logger = logger
        self.device = device
        self.loss_fn = LOSSES[cfg.loss]
        self.distributional = isinstance(net, DistributionNet)
        # Distribution networks are judged by their likelihood, not by ranking.
        self.monitor = "loss" if self.distributional else cfg.monitor
        self.optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max" if self.monitor == "rank_ic" else "min", factor=cfg.lr_decay_factor,
            patience=cfg.lr_decay_patience
        )

    def _batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: value.to(self.device) for name, value in batch.items()}

    def _loss(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.distributional:
            return self.net.loss(b["x"], b["market"], b["mask"], b["y_raw"], b["vol"])
        return self.loss_fn(self.net(b["x"], b["market"], b["mask"]), b["y"], b["mask"])

    # ------------------------------------------------------------------ training --
    def fit(self, data: MarketData) -> None:
        loader = DataLoader(DailyDataset(data, "train"), batch_size=self.cfg.batch_size, shuffle=True)
        best_score, best_state, bad_epochs, step = -np.inf, None, 0, 0
        n_batches, fit_started = len(loader), time.time()

        finished_early = False
        for epoch in range(1, self.cfg.epochs + 1):
            started = time.time()
            self.net.train()
            losses = []
            for batch_number, batch in enumerate(loader, start=1):
                if self.logger.finish_requested():      # "Finish now" on the Monitor page
                    finished_early = True
                    break
                loss = self._loss(self._batch(batch))
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

                losses.append(loss.item())
                step += 1
                if step % self.cfg.log_every == 0:
                    self.logger.log_step({"step": step, "epoch": epoch, "loss": loss.item(),
                                          "grad_norm": grad_norm.item()})
                    # Progress counts towards the maximum number of epochs; early stopping
                    # usually ends training sooner, so the time left is an upper bound.
                    progress = ((epoch - 1) + batch_number / n_batches) / self.cfg.epochs
                    elapsed = time.time() - fit_started
                    self.logger.status(
                        "training", progress=progress, epoch=epoch, epochs=self.cfg.epochs,
                        batch=batch_number, batches=n_batches, train_loss=float(np.mean(losses)),
                        seconds_left_max=elapsed / progress * (1 - progress),
                    )

            if finished_early and best_state is not None:
                break                     # keep the best epoch so far; skip the half-finished one
            valid = self.evaluate(data, "valid")
            score = valid["rank_ic"] if self.monitor == "rank_ic" else -valid["loss"]
            self.scheduler.step(valid["rank_ic"] if self.monitor == "rank_ic" else valid["loss"])

            improved = score > best_score
            if improved:
                best_score, best_state, bad_epochs = score, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad_epochs += 1

            self.logger.log_epoch({
                "epoch": epoch, "train_loss": float(np.mean(losses)), "valid_loss": valid["loss"],
                "valid_ic": valid["ic"], "valid_rank_ic": valid["rank_ic"],
                "lr": self.optimizer.param_groups[0]["lr"], "epoch_time": time.time() - started,
                "best": improved,
            })
            self.logger.status(
                "training", epoch=epoch, epochs=self.cfg.epochs, progress=epoch / self.cfg.epochs,
                valid_rank_ic=valid["rank_ic"], valid_loss=valid["loss"], epochs_without_improvement=bad_epochs,
                best_valid_rank_ic=best_score if self.monitor == "rank_ic" else None,
            )
            if finished_early:
                break
            if bad_epochs >= self.cfg.patience:
                self.logger.status("training", progress=1.0, stopped_early_at=epoch)
                break

        if finished_early:
            self.logger.status("training", progress=1.0, finished_early_at=epoch)
            print(f"  finished early at epoch {epoch} (Monitor page); keeping the best epoch so far", flush=True)
        if best_state is not None:
            self.net.load_state_dict(best_state)

    # ---------------------------------------------------------------- inference --
    @torch.no_grad()
    def predict(self, data: MarketData, split: str, collect_insights: bool = False,
                mc_samples: int = 0) -> dict:
        """Predictions for every day of a split.

        Returns a dict with ``scores`` (days, N), ``insights`` (averaged insight tensors),
        ``distribution`` ((loc, scale, df) arrays, distribution networks only), ``extras``
        (e.g. factor exposures) and ``uncertainty`` (spread of ``mc_samples`` predictions
        with dropout switched on, or None).
        """
        self.net.eval()
        loader = DataLoader(DailyDataset(data, split), batch_size=self.cfg.batch_size)
        scores, sums, counts = [], {}, 0
        locs, scales, dfs, extras = [], [], [], {}
        for batch in loader:
            b = self._batch(batch)
            if self.distributional:
                loc, scale, df = self.net.distribution(b["x"], b["market"], b["mask"], b["vol"])
                locs.append(loc.cpu().numpy())
                scales.append(scale.cpu().numpy())
                dfs.append(np.full(loc.shape, np.inf) if df is None else df.expand_as(loc).cpu().numpy())
                for name, tensor in self.net.extra_outputs().items():
                    extras.setdefault(name, []).append(tensor.cpu().numpy())
                scores.append(locs[-1])
            else:
                scores.append(self.net(b["x"], b["market"], b["mask"]).cpu().numpy())
            if collect_insights:
                for name, tensor in self.net.insight_tensors().items():
                    if tensor is not None:
                        sums[name] = sums.get(name, 0) + tensor.sum(0).cpu().numpy()
                counts += len(b["x"])

        result = {
            "scores": np.concatenate(scores),
            "insights": {name: total / max(counts, 1) for name, total in sums.items()},
            "distribution": (np.concatenate(locs), np.concatenate(scales), np.concatenate(dfs))
            if self.distributional else None,
            "extras": {name: np.concatenate(parts) for name, parts in extras.items()},
            "uncertainty": self._mc_dropout(loader, mc_samples) if mc_samples else None,
        }
        return result

    @torch.no_grad()
    def _mc_dropout(self, loader: DataLoader, samples: int) -> np.ndarray:
        """Standard deviation of ``samples`` predictions with dropout switched on.

        Each pass drops different neurons, like asking slightly different versions of the
        network. Where they disagree, the model is unsure (Gal & Ghahramani 2016).
        """
        self.net.train()  # train mode = dropout on (the networks here use no batch norm)
        spreads = []
        for batch in loader:
            b = self._batch(batch)
            draws = torch.stack([self.net(b["x"], b["market"], b["mask"]) for _ in range(samples)])
            if self.distributional:  # their forward pass is in volatility units: convert to returns
                draws = draws * b["vol"]
            spreads.append(draws.std(0).cpu().numpy())
        self.net.eval()
        return np.concatenate(spreads)

    def evaluate(self, data: MarketData, split: str) -> dict[str, float]:
        """Validation loss and IC (used for early stopping)."""
        scores = self.predict(data, split)["scores"]
        days = data.splits[split]
        mask = data.mask[days]
        if self.distributional:
            loader = DataLoader(DailyDataset(data, split), batch_size=self.cfg.batch_size)
            self.net.eval()
            with torch.no_grad():  # likelihood of the forecast itself (never uses future data)
                losses = []
                for batch in loader:
                    b = self._batch(batch)
                    losses.append(self.net.predictive_nll(b["x"], b["market"], b["mask"], b["y_raw"], b["vol"]).item())
            loss = float(np.mean(losses))
        else:
            target = torch.as_tensor(data.label[days])
            loss = self.loss_fn(torch.as_tensor(scores), target, torch.as_tensor(mask)).item()
        ic = daily_ic(scores, data.label_raw[days], mask, data.dates[days])
        return {"loss": loss, "ic": ic["ic"].mean(), "rank_ic": ic["rank_ic"].mean()}
