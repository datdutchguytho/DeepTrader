"""Choose which models to blend, using the validation period only.

Two steps, both measured on the **validation** split (the test period is not looked at, so
a backtest on test stays an honest check of the choice):

1. **Skill filter.** For every model, the daily rank IC: the correlation between the day's
   scores and the next day's returns. A model is kept only if the average is positive, its
   t-statistic (mean / standard error over the days) is at least ``min_t`` (2 ≈ "unlikely to
   be luck"), and its IC summed over the holding period (``horizon`` days, as the Trade
   Advisor uses it) is still positive, i.e. the signal does not reverse. The holding-period
   IC itself is too noisy to test on one validation year, so the test uses the next day.
2. **Forward selection.** Start with the best model; then repeatedly add the model that
   raises the blend's next-day IC the most, as long as it raises it by at least
   ``min_gain`` (relative). A model that is good alone but says the same as one already
   in the blend, or that adds noise, is left out.

Selecting on validation still overfits a little (several models tried on the same days),
which is why the test period is the judge.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stockml.portfolio.signals import load_predictions, rank_zscore


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation per row (on ranks this is the rank IC), NaN-aware."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
    a = a - np.nanmean(a, axis=1, keepdims=True)
    b = b - np.nanmean(b, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    corr[ok.sum(axis=1) <= 5] = np.nan
    return corr


class Validation:
    """Each model's standardised scores and the future returns on the validation days."""

    def __init__(self, exp_dir: Path, models: list[str], horizon: int, split: str = "valid"):
        from stockml.portfolio.advisor import prices_wide

        self.horizon = max(int(horizon), 1)
        self.z = {}
        for model in models:
            frame = load_predictions(exp_dir, model)
            frame = frame[frame["split"] == split]
            if frame.empty:
                continue
            self.z[model] = rank_zscore(frame.pivot(index="date", columns="ticker", values="score"))
        if not self.z:
            raise ValueError("None of these models has validation predictions.")
        index = sorted(set().union(*(z.index for z in self.z.values())))
        columns = sorted(set().union(*(z.columns for z in self.z.values())))
        self.z = {m: z.reindex(index=index, columns=columns) for m, z in self.z.items()}
        close = prices_wide(Path(exp_dir))
        next_return = close.pct_change(fill_method=None).shift(-1).loc[: max(index)]  # no test returns
        self.future = [next_return.shift(-k).reindex(index=index, columns=columns).rank(axis=1).to_numpy()
                       for k in range(self.horizon)]

    def blend(self, models: list[str]) -> pd.DataFrame:
        parts = [self.z[m] for m in models]
        signal = sum(p.fillna(0) for p in parts) / len(parts)
        return signal.where(sum(p.notna().astype(int) for p in parts) > 0)

    def stats(self, models: list[str]) -> dict:
        """Next-day IC (mean, t-statistic, IC/std) and the IC summed over the holding period."""
        ranked = self.blend(models).rank(axis=1).to_numpy()
        lags = [_row_corr(ranked, f) for f in self.future]
        ic = lags[0][np.isfinite(lags[0])]
        if len(ic) < 5:
            return {"ic": np.nan, "t_stat": np.nan, "ic_ir": np.nan, "holding_ic": np.nan, "days": len(ic)}
        std = ic.std(ddof=1)
        return {"ic": float(ic.mean()),
                "t_stat": float(ic.mean() / std * np.sqrt(len(ic))) if std > 0 else np.nan,
                "ic_ir": float(ic.mean() / std) if std > 0 else np.nan,
                "holding_ic": float(sum(np.nanmean(lag) for lag in lags if np.isfinite(lag).any())),
                "days": len(ic)}


def self_reverses(stats: dict, horizon: int) -> bool:
    """Over the holding period the gains of day 1 are given back (IC summed over it <= 0)."""
    return horizon > 1 and not stats["holding_ic"] > 0


def select_models(exp_dir: Path, models: list[str], horizon: int = 21, min_t: float = 2.0,
                  min_gain: float = 0.02) -> dict:
    """The models to blend, and why. Returns ``{"selected", "table", "steps"}``.

    ``table``: per model, IC over the holding period, t-statistic, kept by the filter, and
    the step at which forward selection added it (or why not).
    """
    val = Validation(Path(exp_dir), models, horizon)
    rows = []
    for model in models:
        if model not in val.z:
            rows.append({"model": model, "ic": np.nan, "t_stat": np.nan, "ic_ir": np.nan, "holding_ic": np.nan,
                         "days": 0,
                         "skill": False, "decision": "no validation predictions"})
            continue
        st = val.stats([model])
        if not (np.isfinite(st["ic"]) and st["ic"] > 0):
            why = "dropped: no positive skill"
        elif not st["t_stat"] >= min_t:
            why = f"dropped: t = {st['t_stat']:.1f} < {min_t:g} (could be luck)"
        elif self_reverses(st, val.horizon):
            why = f"dropped: the signal reverses within {val.horizon} days"
        else:
            why = ""
        rows.append({"model": model, **st, "skill": not why, "decision": why})
    table = pd.DataFrame(rows).set_index("model")
    pool = table[table["skill"]].sort_values("ic", ascending=False).index.tolist()
    if not pool:          # nothing passes: fall back to the single best positive model, flagged
        positive = table[table["ic"] > 0].sort_values("ic", ascending=False).index.tolist()
        pool = positive[:1]
        if pool:
            table.loc[pool[0], "decision"] = "kept (best, but not significant)"

    selected, steps = [], []
    if pool:
        selected = [pool[0]]
        best = val.stats(selected)["ic"]
        steps.append({"step": 1, "blend": selected.copy(), "ic": best})
        table.loc[pool[0], "decision"] = table.loc[pool[0], "decision"] or "added first (best alone)"
        remaining = pool[1:]
        while remaining:
            trials = {m: val.stats(selected + [m])["ic"] for m in remaining}
            model, ic = max(trials.items(), key=lambda kv: kv[1])
            if not ic > best * (1 + min_gain):
                for m in remaining:
                    table.loc[m, "decision"] = (f"left out: blend IC {trials[m]:.4f} vs {best:.4f} without it")
                break
            selected.append(model)
            remaining.remove(model)
            table.loc[model, "decision"] = f"added (blend IC {best:.4f} → {ic:.4f})"
            best = ic
            steps.append({"step": len(selected), "blend": selected.copy(), "ic": ic})
    table["selected"] = table.index.isin(selected)
    return {"selected": selected, "table": table.reset_index(), "steps": steps,
            "horizon": horizon, "min_t": min_t, "min_gain": min_gain}
