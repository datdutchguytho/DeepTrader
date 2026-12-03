"""Tests of v0.2: distribution models, their scores, and the portfolio module."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from stockml.config import (BacktestConfig, DataConfig, ExperimentConfig, SyntheticConfig, TrainConfig)
from stockml.data.dataset import build_market_data
from stockml.evaluation.probabilistic import crps, evaluate_distribution
from stockml.models.base import Distribution
from stockml.models.registry import build_predictor
from stockml.training.run_logger import RunLogger


@pytest.fixture(scope="module")
def data():
    synthetic = SyntheticConfig(n_stocks=10, n_days=420, n_sectors=2, n_leaders=2,
                                idio_vol_spread=0.5, idio_garch=0.95, tail_df=4)
    return build_market_data(DataConfig(source="synthetic", synthetic=synthetic, lookback=10))


@pytest.mark.parametrize("df", [np.inf, 4.0])
def test_closed_form_crps_matches_monte_carlo(df):
    rng = np.random.default_rng(0)
    loc, scale, y = 0.1, 1.3, 0.7
    draws = loc + scale * (rng.standard_normal(400_000) if np.isinf(df) else rng.standard_t(df, 400_000))
    # CRPS = E|X - y| - 0.5 E|X - X'|
    monte_carlo = np.abs(draws - y).mean() - 0.5 * np.abs(draws - rng.permutation(draws)).mean()
    exact = crps(np.array([y]), np.array([loc]), np.array([scale]), np.array([df]))[0]
    assert exact == pytest.approx(monte_carlo, rel=0.01)


def test_calibrated_forecast_has_correct_coverage():
    rng = np.random.default_rng(1)
    days, stocks = 300, 20
    scale = rng.uniform(0.01, 0.03, (days, stocks))
    y = scale * rng.standard_t(5, (days, stocks))
    dist = Distribution(loc=np.zeros_like(y), scale=scale, df=np.full_like(y, 5.0))
    result = evaluate_distribution(dist, y, np.ones_like(y, dtype=bool), pd.bdate_range("2020-01-01", periods=days))
    assert result["summary"]["coverage_90"] == pytest.approx(0.9, abs=0.02)
    assert result["summary"]["vol_rank_ic"] > 0.2
    assert result["pit"]["density"].between(0.8, 1.2).all()   # flat PIT histogram


@pytest.mark.parametrize("name", ["ewma_vol", "garch", "gru_t", "factorvae"])
def test_distribution_models_fit_and_forecast(name, data, tmp_path):
    predictor = build_predictor(name, {}, TrainConfig(epochs=2, batch_size=16, mc_dropout_samples=3))
    predictor.fit(data, RunLogger(tmp_path))
    days = len(data.splits["test"])
    scores = predictor.predict(data, "test")
    dist = predictor.predict_distribution(data, "test")
    assert scores.shape == dist.scale.shape == (days, data.n_stocks)
    valid = data.mask[data.splits["test"]]
    assert np.isfinite(dist.scale[valid]).all() and (dist.scale[valid] > 0).all()
    assert (dist.df[valid] > 2).all()
    if name == "factorvae":
        assert {"factor_exposure", "idio_var"} <= set(dist.extras)


def test_factorvae_prediction_does_not_use_future_returns(data, tmp_path):
    predictor = build_predictor("factorvae", {}, TrainConfig(epochs=1, batch_size=16))
    predictor.fit(data, RunLogger(tmp_path))
    before = predictor.predict(data, "test")
    shuffled = dataclasses.replace(data, label=np.random.default_rng(2).permutation(data.label),
                                   label_raw=np.random.default_rng(3).permutation(data.label_raw))
    after = predictor.predict(shuffled, "test")
    np.testing.assert_allclose(before, after, atol=1e-6)


def test_mc_dropout_gives_uncertainty(data, tmp_path):
    predictor = build_predictor("gru", {"dropout": 0.3}, TrainConfig(epochs=1, batch_size=16, mc_dropout_samples=5))
    predictor.fit(data, RunLogger(tmp_path))
    predictor.predict(data, "test")
    sd = predictor.prediction_uncertainty(data, "test")
    valid = data.mask[data.splits["test"]]
    assert sd is not None and (sd[valid] > 0).all()


@pytest.fixture(scope="module")
def experiment(data, tmp_path_factory):
    """A tiny finished experiment with a ranker and a distribution model."""
    from stockml.run import run_model, save_experiment_info
    exp_dir = tmp_path_factory.mktemp("exp")
    cfg = ExperimentConfig(train=TrainConfig(epochs=1, batch_size=16), backtest=BacktestConfig())
    save_experiment_info(exp_dir, cfg, data)
    for name in ("reversal", "ewma_vol"):
        run_model(name, {}, cfg, data, exp_dir)
    return exp_dir


def test_run_saves_distribution_results(experiment):
    summary = json.loads((experiment / "ewma_vol" / "summary.json").read_text())
    assert "nll" in summary["test"]["distribution"]
    assert (experiment / "ewma_vol" / "test_distribution.parquet").exists()
    assert not (experiment / "reversal" / "test_distribution.parquet").exists()


@pytest.mark.parametrize("style", ["long_only", "long_short"])
def test_portfolio_backtest(experiment, style):
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig
    cfg = PortfolioConfig(name=style, models=["reversal"], style=style, max_weight=0.3, n_factors=3,
                          risk_window=60, vol_source="ewma_vol", rebalance_every=5)
    out = run_portfolio(experiment, cfg)
    summary = json.loads((out / "summary.json").read_text())
    assert "optimised" in summary["strategies"]
    weights = pd.read_parquet(out / "weights.parquet")
    per_day = weights.groupby("date")["weight"]
    if style == "long_only":
        assert (weights["weight"] >= -1e-6).all()
        np.testing.assert_allclose(per_day.sum(), 1, atol=1e-3)
    else:
        np.testing.assert_allclose(per_day.sum(), 0, atol=1e-3)
    assert weights["weight"].abs().max() <= 0.3 + 1e-4


def test_optimiser_respects_limits():
    from stockml.portfolio.optimizer import optimise
    from stockml.portfolio.risk import RiskModel
    n = 20
    alpha = np.linspace(-1, 1, n) * 1e-3
    risk = RiskModel(tickers=[str(i) for i in range(n)], exposures=np.zeros((n, 1)), idio=np.full(n, 1e-4))
    w = optimise(alpha, risk, np.zeros(n), "long_only", max_weight=0.1, risk_aversion=1.0, cost=0.0,
                 holding_days=1, gross_exposure=2.0)
    assert w.sum() == pytest.approx(1, abs=1e-4) and w.max() <= 0.1 + 1e-5 and w.min() >= -1e-6
    assert w[-1] > w[0]   # the best stock gets more weight


def test_portfolio_cli_help():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-m", "stockml.portfolio", "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "--risk-aversion" in result.stdout


def test_newest_day_is_forecast(experiment):
    predictions = pd.read_parquet(experiment / "reversal" / "predictions.parquet")
    live = predictions[predictions["split"] == "live"]
    assert len(live) > 0 and live["label"].isna().all()
    assert live["date"].min() > predictions.loc[predictions["split"] == "test", "date"].max()
    assert (experiment / "ewma_vol" / "live_distribution.parquet").exists()


@pytest.mark.parametrize("method", ["deterministic", "probabilistic"])
def test_advisor_respects_budget_and_limits(experiment, method):
    from stockml.portfolio.advisor import AdvisorSettings, advise
    s = AdvisorSettings(models=["reversal"], method=method, vol_model="ewma_vol", budget=10_000, max_weight=0.3,
                        fee_per_trade=1.0, scenarios=500, horizon_days=3)
    result = advise(experiment, s, {})
    assert result["live"]
    trades = result["trades"]
    spent = (trades["target_shares"] * trades["price"]).sum()
    chosen = result["choices"].set_index("choice").loc[result["chosen"]]
    assert spent + chosen["trading_cost"] <= 10_000 + 1e-6 and chosen["cash"] >= -1e-6
    assert (trades["target_weight"] <= 0.3 + 1e-9).all()
    assert (trades["target_shares"] == np.floor(trades["target_shares"])).all()   # whole shares


def test_advisor_does_not_trade_when_costs_are_prohibitive(experiment):
    from stockml.portfolio.advisor import AdvisorSettings, advise
    prices = pd.read_parquet(experiment / "prices.parquet")
    ticker = prices["ticker"].iloc[0]
    s = AdvisorSettings(models=["reversal"], budget=0, cost_bps=500, fee_per_trade=1000, scenarios=500)
    result = advise(experiment, s, {ticker: 10, "NOT_IN_DATA": 5})
    assert not result["switch"] and result["chosen"] == "do nothing"
    assert result["unknown"] == ["NOT_IN_DATA"]


def test_benchmark_from_stooq_zip_and_comparison(experiment, tmp_path, monkeypatch):
    import zipfile

    from stockml.data import benchmarks
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig

    monkeypatch.setattr(benchmarks, "BENCHMARKS_DIR", tmp_path / "benchmarks")
    # an index = the equal-weighted average of the experiment's stocks, stored like Stooq does
    prices = pd.read_parquet(experiment / "prices.parquet")
    close = prices.pivot(index="date", columns="ticker", values="close")
    index = (1 + close.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod() * 100
    header = "<TICKER>,<PER>,<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>"
    rows = [f"SPY.US,D,{d:%Y%m%d},000000,{v},{v},{v},{v},1000,0" for d, v in index.items()]
    path = tmp_path / "d_us_txt.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data/daily/us/nyse etfs/spy.us.txt", "\n".join([header, *rows]))
    assert benchmarks.from_stooq_zip(path, ["SPY", "URTH"]) == {"SPY": "ok", "URTH": "not in the zip"}

    cfg = PortfolioConfig(name="vs_spy", models=["reversal"], max_weight=0.3, n_factors=3, risk_window=60,
                          rebalance_every=5, last_days=40, benchmarks=["SPY"])
    out = run_portfolio(experiment, cfg)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["period"]["days"] == 40 and "SPY" in summary["strategies"]
    # the equal-weight portfolio is (almost) the index: same dates, same returns
    row = next(r for r in summary["relative"] if r["portfolio"] == "equal_weight")
    assert row["correlation"] > 0.99 and abs(row["beta"] - 1) < 0.05
