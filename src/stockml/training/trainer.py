"""One training loop for every neural network in ``models/``.

Per epoch:
  1. shuffle the training days and take gradient steps (one batch = a few days,
     each day containing all stocks);
  2. score the validation days and compute the validation loss and daily rank IC;
  3. keep the weights with the best validation score (early stopping).

Everything is logged through ``RunLogger`` so the dashboard can draw live curves.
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
from stockml.models.stocknet import StockNet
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
        self.optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max" if cfg.monitor == "rank_ic" else "min", factor=0.5, patience=2
        )

    def _batch(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        to = lambda name: batch[name].to(self.device)  # noqa: E731
        return to("x"), to("market"), to("mask"), to("y")

    # ------------------------------------------------------------------ training --
    def fit(self, data: MarketData) -> None:
        loader = DataLoader(DailyDataset(data, "train"), batch_size=self.cfg.batch_size, shuffle=True)
        best_score, best_state, bad_epochs, step = -np.inf, None, 0, 0
        n_batches, fit_started = len(loader), time.time()

        for epoch in range(1, self.cfg.epochs + 1):
            started = time.time()
            self.net.train()
            losses = []
            for batch_number, batch in enumerate(loader, start=1):
                x, market, mask, y = self._batch(batch)
                loss = self.loss_fn(self.net(x, market, mask), y, mask)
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

            valid = self.evaluate(data, "valid")
            score = valid["rank_ic"] if self.cfg.monitor == "rank_ic" else -valid["loss"]
            self.scheduler.step(valid["rank_ic"] if self.cfg.monitor == "rank_ic" else valid["loss"])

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
                valid_rank_ic=valid["rank_ic"], epochs_without_improvement=bad_epochs,
                best_valid_rank_ic=best_score if self.cfg.monitor == "rank_ic" else None,
            )
            if bad_epochs >= self.cfg.patience:
                self.logger.status("training", progress=1.0, stopped_early_at=epoch)
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)

    # ---------------------------------------------------------------- inference --
    @torch.no_grad()
    def predict(self, data: MarketData, split: str, collect_insights: bool = False):
        """Scores of shape (days, N); optionally also the averaged insight tensors."""
        self.net.eval()
        loader = DataLoader(DailyDataset(data, split), batch_size=self.cfg.batch_size)
        scores, sums, counts = [], {}, 0
        for batch in loader:
            x, market, mask, _ = self._batch(batch)
            scores.append(self.net(x, market, mask).cpu().numpy())
            if collect_insights:
                for name, tensor in self.net.insight_tensors().items():
                    if tensor is not None:
                        sums[name] = sums.get(name, 0) + tensor.sum(0).cpu().numpy()
                counts += len(x)
        insights = {name: total / max(counts, 1) for name, total in sums.items()}
        return np.concatenate(scores), insights

    def evaluate(self, data: MarketData, split: str) -> dict[str, float]:
        scores, _ = self.predict(data, split)
        days = data.splits[split]
        mask = data.mask[days]
        target = torch.as_tensor(data.label[days])
        loss = self.loss_fn(torch.as_tensor(scores), target, torch.as_tensor(mask)).item()
        ic = daily_ic(scores, data.label_raw[days], mask, data.dates[days])
        return {"loss": loss, "ic": ic["ic"].mean(), "rank_ic": ic["rank_ic"].mean()}
