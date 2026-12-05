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
    summary = json.loads((experiment / "ewma_vol" / "summary.json").read_text(encoding="utf-8"))
    assert "nll" in summary["test"]["distribution"]
    assert (experiment / "ewma_vol" / "test_distribution.parquet").exists()
    assert not (experiment / "reversal" / "test_distribution.parquet").exists()


@pytest.mark.parametrize("method", ["deterministic", "probabilistic"])
def test_portfolio_backtest_replays_the_optimiser(experiment, method):
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig
    cfg = PortfolioConfig(name=method, models=["reversal"], method=method, vol_model="ewma_vol", budget=10_000,
                          fee_per_trade=2.0, max_weight=0.3, rebalance_every=5, scenarios=300)
    out = run_portfolio(experiment, cfg)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    daily = pd.read_parquet(out / "daily.parquet")
    weights = pd.read_parquet(out / "weights.parquet")
    assert {"optimised", "top", "equal_weight"} <= set(summary["strategies"])
    assert (weights["shares"] == np.floor(weights["shares"])).all() and (weights["shares"] > 0).all()
    assert weights.groupby("date")["weight"].sum().max() <= 1 + 1e-9            # never more than the money
    assert (daily["cash_share"] >= -1e-9).all()
    # value bookkeeping: compounding the daily net returns gives the final value
    assert summary["optimised"]["end_value"] == pytest.approx(10_000 * (1 + daily["optimised_net"]).prod(), rel=1e-9)
    # fixed fees are charged: at least 2 per trade
    assert summary["optimised"]["fees_paid"] >= 2.0 * daily["optimised_trades"].sum() - 1e-9
    # trades only on rebalance days
    assert (daily.loc[daily.index % 5 != 0, "optimised_trades"] == 0).all()
    # every decision's forecast is recorded next to what happened, ending where the next decision starts
    calibration = pd.read_parquet(out / "calibration.parquet")
    decisions = len(range(0, len(daily), 5))
    assert len(calibration[calibration["portfolio"] == "optimised"]) == decisions
    assert calibration["pit"].between(0, 1).all() and calibration["p_profit"].between(0, 1).all()
    assert (calibration["q05"] <= calibration["q50"]).all() and (calibration["q50"] <= calibration["q95"]).all()
    first = calibration.iloc[0]
    assert first["realised"] == pytest.approx(daily["value"].iloc[4] / 10_000 - 1)
    assert summary["calibration"]["optimised"]["decisions"] == decisions


def test_backtest_and_optimiser_make_the_same_decision(experiment):
    from stockml.portfolio.advisor import advise
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig
    cfg = PortfolioConfig(name="same", models=["reversal"], budget=10_000, max_weight=0.3, rebalance_every=5,
                          last_days=10)
    out = run_portfolio(experiment, cfg)
    weights = pd.read_parquet(out / "weights.parquet")
    first = weights[weights["date"] == weights["date"].min()].set_index("ticker")["shares"]
    advice = advise(experiment, cfg.advisor_settings(), {}, date=weights["date"].min())
    trades = advice["trades"].set_index("ticker")["target_shares"]
    pd.testing.assert_series_equal(first.sort_index(), trades[trades > 0].sort_index(), check_names=False)


def test_portfolio_cli_help():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-m", "stockml.portfolio", "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "--fee-per-trade" in result.stdout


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

    cfg = PortfolioConfig(name="vs_spy", models=["reversal"], max_weight=0.3, rebalance_every=5, last_days=40,
                          benchmarks=["SPY"])
    out = run_portfolio(experiment, cfg)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["period"]["days"] == 40 and "SPY" in summary["strategies"]
    # the equal-weight portfolio is (almost) the index: same dates, same returns
    row = next(r for r in summary["relative"] if r["portfolio"] == "equal_weight")
    assert row["correlation"] > 0.99 and abs(row["beta"] - 1) < 0.05


def test_cash_interest_and_each_model(experiment):
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig
    from stockml.portfolio.rates import cash_rates, ecb_rate

    assert ecb_rate(["2020-01-01"]).iloc[0] < 0 and cash_rates(["2020-01-01"], "ecb").iloc[0] == 0
    assert abs(ecb_rate(["2026-10-01"]).iloc[0] - 0.025) < 1e-9
    base = dict(models=["reversal", "ewma_vol"], rebalance_every=10, last_days=40, max_weight=0.2,
                allow_cash=True, max_volatility=0.02)
    none = json.loads((run_portfolio(experiment, PortfolioConfig(name="no_interest", **base))
                       / "summary.json").read_text(encoding="utf-8"))
    out = run_portfolio(experiment, PortfolioConfig(name="interest", cash_interest="fixed", cash_rate=0.05,
                                                    each_model=True, **base))
    paid = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert none["optimised"]["interest_earned"] == 0
    assert paid["optimised"]["interest_earned"] > 0
    assert paid["models_alone"] == ["reversal", "ewma_vol"]
    assert {"reversal", "ewma_vol", "optimised"} <= set(paid["strategies"])
    # every model alone is saved like the blend: money, positions, cash, risk and holdings
    import pandas as pd
    daily, weights = pd.read_parquet(out / "daily.parquet"), pd.read_parquet(out / "weights.parquet")
    for model in ("reversal", "ewma_vol"):
        assert {f"{model}_{c}" for c in ("value", "positions", "cash_share", "ex_ante_vol", "fees")} <= set(daily)
        assert paid["extras"][model]["end_value"] == pytest.approx(daily[f"{model}_value"].iloc[-1])
    assert set(weights["portfolio"]) <= {"optimised", "reversal", "ewma_vol"} and len(weights)
    assert paid["extras"]["optimised"]["end_value"] == pytest.approx(paid["optimised"]["end_value"])


def test_portfolio_config_to_cli_round_trip():
    from stockml.portfolio.config import PortfolioConfig
    cfg = PortfolioConfig(name="x", models=["a", "b"], whole_shares=False, cash_interest="ecb", benchmarks=[])
    args = cfg.to_cli()
    assert "--no-whole-shares" in args and args[args.index("--models") + 1:args.index("--models") + 3] == ["a", "b"]


def test_auto_select_drops_models_without_skill(experiment):
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig
    from stockml.portfolio.selection import select_models

    result = select_models(experiment, ["reversal", "ewma_vol"], horizon=5)
    table = result["table"].set_index("model")
    assert set(result["selected"]) <= {"reversal", "ewma_vol"}
    assert all(table.loc[m, "selected"] for m in result["selected"])
    assert table["decision"].astype(bool).all()          # every model has a reason
    out = run_portfolio(experiment, PortfolioConfig(name="auto", models=["reversal", "ewma_vol"], auto_select=True,
                                                    min_t=-100, rebalance_every=10, last_days=40))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["auto_selected"] and summary["blend"] and (out / "selection.parquet").exists()


def test_outside_holdings_are_kept_and_counted(experiment, tmp_path, monkeypatch):
    """An ETF that is not in the dataset: valued, in the risk, never traded."""
    from stockml.data import benchmarks
    from stockml.portfolio.advisor import AdvisorSettings, advise

    monkeypatch.setattr(benchmarks, "BENCHMARKS_DIR", tmp_path / "benchmarks")
    prices = pd.read_parquet(experiment / "prices.parquet")
    close = prices.pivot(index="date", columns="ticker", values="close")
    etf = (1 + close.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod() * 50
    benchmarks.save_benchmark("WORLD.DE", etf.rename("close").rename_axis("date").reset_index(), "test")
    s = AdvisorSettings(models=["reversal"], budget=2_000, max_weight=0.2, scenarios=500, horizon_days=3,
                        fee_per_trade=0.0, cost_bps=0.0)
    result = advise(experiment, s, {"WORLD.DE": 100, "NOT_IN_DATA": 5})
    trades = result["trades"].set_index("ticker")
    assert "WORLD.DE" in trades.index and result["unknown"] == ["NOT_IN_DATA"]
    assert result["held_value"] == pytest.approx(100 * etf.iloc[-1], rel=1e-6)
    # far above max_weight, yet kept unchanged in every choice
    assert trades.loc["WORLD.DE", "target_shares"] == 100 and trades.loc["WORLD.DE", "target_weight"] > 0.2
    assert result["capital"] == pytest.approx(2_000 + result["held_value"])


def test_trade_republic_import(tmp_path, monkeypatch):
    import io
    from pathlib import Path

    from stockml.portfolio import broker_import as bi

    data = (Path(__file__).parent / "data" / "trade_republic_sample.csv").read_bytes()
    rows, summary = bi.read_transactions(data, "export.csv")
    assert summary["mode"] == "transactions" and summary["trades"] == 6
    held = bi.positions(rows).set_index("isin")
    assert held.loc["IE00B4L5Y983", "shares"] == 20 and held.loc["US0378331005", "shares"] == 3.5
    assert "US5949181045" not in held.index                      # bought and sold again
    assert bi.cash_estimate(rows) == pytest.approx(2327.62)
    # the same table as Excel; a German semicolon file with decimal commas; a list of positions
    buffer = io.BytesIO()
    pd.read_csv(io.BytesIO(data)).to_excel(buffer, index=False)
    assert bi.positions(bi.read_transactions(buffer.getvalue(), "export.xlsx")[0])["shares"].sum() == \
        pytest.approx(23.501)
    german = "Datum;Typ;ISIN;Wertpapier;Anzahl\n03.01.2025;Kauf;IE00B4L5Y983;World;20\n" \
             "03.02.2025;Kauf;US0378331005;Apple;5,5\n03.03.2025;Verkauf;US0378331005;Apple;2\n"
    rows, _ = bi.read_transactions(german.encode(), "de.csv")
    assert bi.positions(rows).set_index("isin").loc["US0378331005", "shares"] == 3.5
    assert rows["date"].iloc[0] == pd.Timestamp("2025-01-03")
    listed = bi.positions(bi.read_transactions(b"ticker,shares\nAAPL,3\nEUNL.DE,10\n", "p.csv")[0])
    assert dict(zip(listed["ticker"], listed["shares"])) == {"AAPL": 3, "EUNL.DE": 10}

    # ISIN -> ticker: the built-in list, the saved map, and OpenFIGI (answer mocked)
    monkeypatch.setattr(bi, "ISIN_MAP", tmp_path / "isin_map.csv")
    assert bi.guess_tickers(["IE00B4L5Y983"], set())["IE00B4L5Y983"][0] == "EUNL.DE"
    bi.save_map(pd.DataFrame({"isin": ["us0378331005"], "ticker": ["aapl"], "note": ["Apple"]}))
    assert bi.guess_tickers(["US0378331005"], set()) == {"US0378331005": ("AAPL", "saved")}

    answer = [{"data": [{"ticker": "APC", "exchCode": "GY", "name": "APPLE INC"},
                        {"ticker": "AAPL", "exchCode": "US", "name": "APPLE INC"}]},
              {"data": [{"ticker": "IWDA", "exchCode": "NA", "name": "ISHARES CORE MSCI WORLD"},
                        {"ticker": "EUNL", "exchCode": "GY", "name": "ISHARES CORE MSCI WORLD"}]},
              {"warning": "No identifier found."}]

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(bi.urllib.request, "urlopen", lambda *a, **k: Response(json.dumps(answer).encode()))
    found = bi.openfigi(["US0378331005", "IE00B4L5Y983", "XX0000000000"], {"AAPL"})
    assert found["US0378331005"][0] == "AAPL" and found["IE00B4L5Y983"][0] == "EUNL.DE"
    assert "XX0000000000" not in found


def test_profit_outlook(experiment):
    from stockml.portfolio.advisor import AdvisorSettings, Choice, advise, outlook

    s = AdvisorSettings(models=["reversal"], method="probabilistic", vol_model="ewma_vol", budget=10_000,
                        horizon_days=5, scenarios=500, cash_rate=0.03)
    result = advise(experiment, s, {})
    market, capital = result["market"], result["capital"]
    chosen = result["choice_objects"][result["chosen"]]
    cash_only = Choice("cash", np.zeros(len(market.tickers)), np.zeros(len(market.tickers)), capital, 0.0, 0)
    view = outlook(market, {"chosen": chosen, "cash": cash_only}, capital, days=21, hold_days=5, n=500,
                   seed=s.seed)
    assert view["pnl"]["chosen"].shape == (500, 21) and list(view["day"]) == list(range(1, 22))
    # cash only: no risk, just interest
    assert np.allclose(view["pnl"]["cash"][:, -1], capital * 0.0 * 21 / 252)
    view = outlook(market, {"cash": cash_only}, capital, days=21, hold_days=5, n=10, cash_rate=0.03)
    assert np.allclose(view["pnl"]["cash"][:, -1], capital * 0.03 * 21 / 252)
    # over the holding period it matches the advice's own simulation (same shocks, same edge)
    same = outlook(market, {"chosen": chosen}, capital, days=5, hold_days=5, n=500, seed=s.seed,
                   cash_rate=s.cash_rate)["pnl"]["chosen"][:, -1]
    assert np.allclose(same, result["scenarios_pnl"][chosen.name], rtol=1e-6, atol=1e-6)
    # the spread grows with time, and market growth shifts the outcomes up
    risky = outlook(market, {"c": chosen}, capital, days=63, hold_days=5, n=500)["pnl"]["c"]
    assert risky[:, -1].std() > risky[:, 4].std()
    up = outlook(market, {"c": chosen}, capital, days=63, hold_days=5, n=500, drift=0.001)["pnl"]["c"]
    assert up[:, -1].mean() > risky[:, -1].mean()


def test_outlook_takes_fat_tails_from_a_distribution_model(experiment):
    from stockml.portfolio.advisor import AdvisorSettings, advise, outlook_market

    s = AdvisorSettings(models=["reversal"], method="deterministic", budget=10_000, scenarios=200)
    result = advise(experiment, s, {})
    assert np.isinf(result["market"].df).all()                 # deterministic: normal shocks
    market = outlook_market(experiment, s, result, {}, "ewma_vol")
    assert market.tickers == result["market"].tickers
    assert np.allclose(market.mu, result["market"].mu)          # same centre
    assert not np.allclose(market.vol, result["market"].vol)    # risk from the model
    assert outlook_market(experiment, s, result, {}, "") is result["market"]


def test_money_in_your_own_currency(experiment, tmp_path, monkeypatch):
    from stockml.data import benchmarks, fx
    from stockml.portfolio.advisor import AdvisorSettings, Context
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig

    monkeypatch.setattr(benchmarks, "BENCHMARKS_DIR", tmp_path / "benchmarks")
    close = pd.read_parquet(experiment / "prices.parquet").pivot(index="date", columns="ticker", values="close")
    days = close.index
    rng = np.random.default_rng(1)
    eurusd = pd.Series(1.10 * np.exp(np.cumsum(rng.normal(0, 0.006, len(days)))), index=days)   # USD per EUR
    benchmarks.save_benchmark("EURUSD=X", pd.DataFrame({"date": days, "close": eurusd.to_numpy()}), "test")
    # either direction works: EURUSD=X is inverted to euros per dollar
    assert np.allclose(fx.rate("USD", "EUR").to_numpy(), 1 / eurusd.to_numpy())
    with pytest.raises(FileNotFoundError, match="GBPUSD=X"):
        fx.rate("USD", "GBP")

    plain = Context(experiment, AdvisorSettings(models=["reversal"]))
    euro = Context(experiment, AdvisorSettings(models=["reversal"], home_currency="EUR"))
    assert np.allclose(euro.close.to_numpy(), plain.close.mul(1 / eurusd, axis=0).to_numpy(), equal_nan=True)
    # the currency adds risk: realised volatility in euros is higher (the rate is independent here)
    date = days[-5]
    assert euro.market(date).vol.mean() > plain.market(date).vol.mean()
    assert any("money in EUR" in n for n in euro.market(date).notes)

    # backtest values in euros; a USD benchmark is converted, a euro-listed one is not
    for name in ("SPY", "IWDA.AS"):
        index = (1 + close.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod() * 100
        benchmarks.save_benchmark(name, pd.DataFrame({"date": days, "close": index.to_numpy()}), "test")
    runs = {}
    for home in ("", "EUR"):
        cfg = PortfolioConfig(name=f"fx_{home or 'usd'}", models=["reversal"], max_weight=0.3, rebalance_every=5,
                              last_days=40, benchmarks=["SPY", "IWDA.AS"], home_currency=home)
        runs[home] = pd.read_parquet(run_portfolio(experiment, cfg) / "daily.parquet")
    usd, eur = runs[""], runs["EUR"]
    f = (1 / eurusd).shift(-1) / (1 / eurusd) - 1
    expected = fx.convert_returns(usd["SPY_net"].to_numpy(), f.reindex(usd["date"]).fillna(0).to_numpy())
    assert np.allclose(eur["SPY_net"], expected)
    assert np.allclose(eur["IWDA.AS_net"], usd["IWDA.AS_net"])
    assert not np.allclose(eur["equal_weight_net"], usd["equal_weight_net"])


def test_deflated_sharpe_and_trial_counting(experiment, tmp_path):
    import shutil

    from stockml.portfolio import overfitting
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig

    rng = np.random.default_rng(0)
    # a strategy with real skill (Sharpe ~2.4 a year over 4 years) is very likely real on its own ...
    skilled = rng.normal(0.15 / 100, 1 / 100, 1000)
    alone = overfitting.deflated_sharpe(skilled, [overfitting.sharpe_moments(skilled)["sr"]])
    assert alone["psr"] > 0.95 and alone["trials"] == 1
    # ... but less so as the best of 200 tries whose Sharpe ratios spread widely
    tries = rng.normal(0, 0.05, 200)
    deflated = overfitting.deflated_sharpe(skilled, tries)
    assert deflated["dsr"] < alone["psr"] and deflated["trials"] == 200 and deflated["luck_sharpe"] > 1
    # the expected best of N with no skill grows with N; one trial: no luck threshold
    assert overfitting.expected_max_sharpe(1, 1.0) == 0
    assert 0 < overfitting.expected_best_tstat(5) < overfitting.expected_best_tstat(50) < 3
    # fat left tails make a Sharpe ratio less reliable
    assert overfitting.probabilistic_sharpe(0.05, 500, skew=-2, kurt=10) < overfitting.probabilistic_sharpe(0.05, 500)

    # every backtest adds its portfolios to the trial log; the same settings again is not a new trial
    exp = tmp_path / "exp"
    shutil.copytree(experiment, exp, ignore=shutil.ignore_patterns("portfolios"))
    cfg = PortfolioConfig(name="a", models=["reversal"], max_weight=0.3, rebalance_every=5, last_days=40)
    run_portfolio(exp, cfg)
    first = overfitting.trials(exp, "test")
    assert set(first["portfolio"]) == {"optimised", "top", "equal_weight"}
    run_portfolio(exp, cfg)                                    # rerun: same trials
    assert len(overfitting.trials(exp, "test")) == len(first)
    out = run_portfolio(exp, PortfolioConfig(name="b", models=["reversal"], max_weight=0.2, rebalance_every=5,
                                             last_days=40))
    assert len(overfitting.trials(exp, "test")) == len(first) + 1     # only the blend changed
    assert overfitting.trials(exp, "valid").empty
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["deflated"]["optimised"]["trials"] == len(first) + 1


def test_calibration_scores_honest_and_overconfident_forecasts():
    from stockml.portfolio.backtest import _scored, calibration_summary

    rng = np.random.default_rng(3)
    rows = []
    for name, spread in (("honest", 0.02), ("overconfident", 0.01)):
        for k in range(400):
            centre = rng.normal(0, 0.005)
            outcomes = np.sort(rng.normal(centre, spread, 1000))
            realised = rng.normal(centre, 0.02)                    # the truth always has spread 0.02
            rows.append({**_scored({"date": k, "days": 5, "value": 1.0, "outcomes": outcomes}, realised),
                         "portfolio": name})
    table = pd.DataFrame(rows)
    summary = calibration_summary(table)
    assert 0.85 < summary["honest"]["inside_90"] < 0.95 and summary["honest"]["below_5"] < 0.08
    assert summary["overconfident"]["inside_90"] < 0.7 and summary["overconfident"]["below_5"] > 0.12
    pit = table[table["portfolio"] == "honest"]["pit"]
    assert abs(pit.mean() - 0.5) < 0.05 and abs(pit.std() - (1 / 12) ** 0.5) < 0.03


def test_delisted_stocks_are_paid_out_at_the_delisting_return(experiment, tmp_path):
    import shutil

    from stockml.data.survivorship import report
    from stockml.portfolio.advisor import prices_wide
    from stockml.portfolio.backtest import run_portfolio
    from stockml.portfolio.config import PortfolioConfig

    exp = tmp_path / "exp"
    shutil.copytree(experiment, exp, ignore=shutil.ignore_patterns("portfolios"))
    assert report(prices_wide(exp))["only_survivors"]
    cfg = PortfolioConfig(name="all", models=["reversal"], max_weight=0.3, rebalance_every=5, last_days=40)
    first = run_portfolio(exp, cfg)
    held = pd.read_parquet(first / "weights.parquet")
    # a stock bought on the third decision stops trading two days later (before the next decision)
    days = list(pd.read_parquet(first / "daily.parquet")["date"])
    victim = held.loc[held["date"] == days[10]].sort_values("weight")["ticker"].iloc[-1]
    stop = days[12]
    prices = pd.read_parquet(exp / "prices.parquet")
    prices[~((prices["ticker"] == victim) & (prices["date"] > stop))].to_parquet(exp / "prices.parquet")

    info = report(prices_wide(exp))
    assert not info["only_survivors"] and info["ended_on"] == {victim: str(pd.Timestamp(stop).date())}
    results = {}
    for loss in (0.0, -0.5):
        out = run_portfolio(exp, PortfolioConfig(name=f"gone{loss}", models=["reversal"], max_weight=0.3,
                                                 rebalance_every=5, last_days=40, delisting_return=loss))
        daily = pd.read_parquet(out / "daily.parquet")
        weights = pd.read_parquet(out / "weights.parquet")
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        paid = summary["survivorship"]["paid_out"]["optimised"]
        assert paid > 0                                              # it was held when it stopped
        assert victim not in set(weights.loc[weights["date"] > stop, "ticker"])
        day = daily.index[daily["optimised_delisted"] > 0][0]
        assert daily.loc[day, "date"] > stop and daily.loc[day - 1, "date"] <= stop
        results[loss] = daily.loc[day, "optimised_net"]
    # losing half of the payout shows up as a loss of that size on that day
    assert results[-0.5] - results[0.0] == pytest.approx(-0.5 * paid / daily.loc[day - 1, "value"], rel=0.05)
    # the comparisons lose it too: equal weight drops on the day after the last price
    assert summary["survivorship"]["ended"] == 1


def test_ic_weighted_blend(experiment, tmp_path):
    import shutil

    from stockml.portfolio.advisor import AdvisorSettings, Context
    from stockml.portfolio.selection import ic_weights
    from stockml.portfolio.signals import blended_signal, labels, rank_ic

    exp = tmp_path / "exp"
    shutil.copytree(experiment, exp, ignore=shutil.ignore_patterns("portfolios"))
    base = pd.read_parquet(exp / "reversal" / "predictions.parquet")
    rng = np.random.default_rng(0)
    # "oracle" knows tomorrow (a lot of skill), "copy" repeats it, "noise" knows nothing
    variants = {"oracle": base["label"] + rng.normal(0, base["label"].std() * 2, len(base)),
                "noise": pd.Series(rng.normal(size=len(base)), index=base.index)}
    variants["copy"] = variants["oracle"] + rng.normal(0, 1e-6, len(base))
    for name, score in variants.items():
        (exp / name).mkdir()
        base.assign(score=score.to_numpy()).to_parquet(exp / name / "predictions.parquet")

    found = ic_weights(exp, ["oracle", "noise"], horizon=1)
    assert found["weights"]["oracle"] > 0.9 and found["weights"]["noise"] < 0.1
    assert abs(sum(found["weights"].values()) - 1) < 1e-9
    # two models that say the same thing share the weight one of them would get
    shared = ic_weights(exp, ["oracle", "copy", "noise"], horizon=1)["weights"]
    assert abs(shared["oracle"] - shared["copy"]) < 0.05 and shared["noise"] < 0.1
    # the weighted blend ranks better than the equal one on the (unseen) test period
    y = labels(exp, "oracle", "test")
    equal = rank_ic(blended_signal(exp, ["oracle", "noise"], "test"), y)
    weighted = rank_ic(blended_signal(exp, ["oracle", "noise"], "test", weights=found["weights"]), y)
    assert weighted > equal
    context = Context(exp, AdvisorSettings(models=["oracle", "noise"], blend_weights="ic"))
    assert context.blend_weights == found["weights"]
    assert any("weighted by validation skill" in n for n in context.market(context.signal.index[-1]).notes)
    # no skill anywhere: equal weights
    assert ic_weights(exp, ["noise"], horizon=1)["weights"] == {"noise": 1.0}


def test_tuning_search_on_validation(experiment, data, tmp_path):
    from stockml import tuning

    space = tuning.search_space("lightgbm")
    assert "num_leaves" in space and "lr" not in space
    assert "hidden_size" in tuning.search_space("gru") and "lr" in tuning.search_space("gru")
    rng = np.random.default_rng(0)
    for _ in range(20):
        values = tuning.sample(tuning.search_space("gru"), rng)
        assert 1e-4 <= values["lr"] <= 3e-3 and values["hidden_size"] in (16, 32, 64, 128)
    # training settings of a neural net go under "train"
    assert tuning._split("gru", {"hidden_size": 32, "lr": 1e-3}) == {"hidden_size": 32, "train": {"lr": 1e-3}}

    out = tuning.tune(experiment, "lightgbm", trials=3, seed=1, out=tmp_path / "tune", data=data)
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text(encoding="utf-8").splitlines()]
    best = json.loads((out / "best.json").read_text(encoding="utf-8"))
    assert len(rows) == 3 and rows[0]["settings"] == {}            # trial 0 = the current settings
    assert best["valid_rank_ic"] == max(r["valid_rank_ic"] for r in rows)
    assert best["current_rank_ic"] == rows[0]["valid_rank_ic"]
    assert not (out / "_work").exists()
    # the luck threshold grows with the spread of the trials
    assert tuning.luck_gain([0.01, 0.02, 0.03]) < tuning.luck_gain([0.0, 0.02, 0.04])


def test_paper_trading_follows_the_advice_day_by_day(experiment, tmp_path, monkeypatch):
    import shutil

    from stockml.portfolio import paper
    from stockml.portfolio.advisor import AdvisorSettings, prices_wide

    monkeypatch.setattr(paper, "PAPER_DIR", tmp_path / "paper")
    exp = tmp_path / "exp"
    shutil.copytree(experiment, exp, ignore=shutil.ignore_patterns("portfolios"))
    # "yesterday's" experiment: the last 15 days are not known yet
    full = {m: pd.read_parquet(exp / m / "predictions.parquet") for m in ("reversal",)}
    prices = pd.read_parquet(exp / "prices.parquet")
    days = sorted(full["reversal"]["date"].unique())
    cut = days[-16]
    for m, frame in full.items():
        frame[frame["date"] <= cut].to_parquet(exp / m / "predictions.parquet")
    prices[prices["date"] <= cut].to_parquet(exp / "prices.parquet")

    s = AdvisorSettings(models=["reversal"], horizon_days=5, max_weight=0.3, fee_per_trade=1.0)
    paper.create("p", exp, s, 10_000, follow_newest=False)
    first = paper.step("p")
    assert first["decided"]["date"] == str(pd.Timestamp(cut).date()) and first["marked"] == 1
    assert paper.step("p")["decided"] is None                      # nothing new: no second decision

    # the data grows by 15 days (as after a retrain): mark each day, decide every 5 days
    for m, frame in full.items():
        frame.to_parquet(exp / m / "predictions.parquet")
    prices.to_parquet(exp / "prices.parquet")
    report = paper.step("p")
    assert report["marked"] == 15 and report["decided"] is not None
    log = paper.record("p")
    assert len(log["decisions"]) == 2 and len(log["values"]) == 16
    # the books balance: last value = cash + shares at the last close
    close = prices_wide(exp).ffill().iloc[-1]
    state = log["state"]
    held = state["cash"] + sum(q * close[t] for t, q in state["shares"].items())
    trades_cost = log["decisions"]["costs"].iloc[-1]
    assert log["values"]["value"].iloc[-1] == pytest.approx(held + trades_cost, rel=1e-6)
    # the first decision's outcome is now known: its period has closed
    assert bool(log["decisions"]["closed"].iloc[0]) and np.isfinite(log["decisions"]["realised"].iloc[0])
    with pytest.raises(FileExistsError):
        paper.create("p", exp, s, 1)


def test_equity_premium_and_cash_cap_keep_money_invested(experiment):
    """Without expected market growth, interest on cash beats a small edge; the options fix that."""
    from stockml.portfolio.advisor import AdvisorSettings, advise, outlook

    def invested(**kw):
        s = AdvisorSettings(models=["reversal"], budget=10_000, horizon_days=5, cash_rate=0.10, **kw)
        result = advise(experiment, s, {})
        return result, result["choice_objects"][result["chosen"]]

    _, plain = invested()
    fixed_result, fixed = invested(equity_premium="fixed", premium_rate=0.05)
    _, capped = invested(max_cash=0.1)
    assert plain.weights.sum() < 0.5            # 10% interest: the edge alone never beats cash
    # cash + 5% premium + edge > cash for every stock the models don't dislike (10 stocks x 10% max here)
    assert fixed.weights.sum() > plain.weights.sum() + 0.15
    assert capped.weights.sum() > 0.85          # at most 10% (plus rounding) in cash
    market = fixed_result["market"]
    assert market.premium == pytest.approx(0.15 / 252)
    assert any("expected growth" in n for n in market.notes)
    # the outlook keeps the growth after the holding period instead of letting it run out
    long = outlook(market, {"c": fixed}, fixed_result["capital"], days=63, hold_days=5, n=300)["pnl"]["c"]
    edge_only = market.mu - market.premium * market.horizon
    expected = (edge_only + market.premium * 63) @ (fixed.weights * fixed_result["capital"]) - fixed.cost
    assert long[:, -1].mean() == pytest.approx(expected, rel=0.25, abs=60)


def test_risk_model_defaults_to_the_best_on_validation(experiment):
    """Not garch by name: the distribution model with the lowest validation NLL."""
    import json

    from stockml.dashboard.loaders import distribution_models_by_validation
    from stockml.portfolio.advisor import AdvisorSettings, Context, best_distribution_model

    scores = {}
    for summary in experiment.glob("*/summary.json"):
        nll = (json.loads(summary.read_text(encoding="utf-8")).get("valid") or {}).get("distribution", {}).get("nll")
        if nll is not None:
            scores[summary.parent.name] = nll
    assert scores, "the fixture should train at least one distribution model"
    best = min(scores, key=scores.get)
    assert best_distribution_model(experiment) == best
    ordered, nll = distribution_models_by_validation(experiment)
    assert ordered[0] == best and nll[best] == scores[best]
    context = Context(experiment, AdvisorSettings(models=["reversal"], method="probabilistic"))
    assert context.s.vol_model == best


def test_in_money_against_spy(tmp_path, monkeypatch):
    """Same start money in SPY, from the backtest's column or from the saved prices."""
    import numpy as np
    import pandas as pd

    from stockml.data import benchmarks
    from stockml.portfolio.backtest import benchmark_in_money

    monkeypatch.setattr(benchmarks, "BENCHMARKS_DIR", tmp_path)
    dates = pd.bdate_range("2020-01-01", periods=6)
    daily = pd.DataFrame({"date": dates})
    assert benchmark_in_money(daily, "SPY", 1000) is None          # not saved: nothing to compare
    prices = pd.DataFrame({"date": pd.bdate_range("2019-12-01", periods=40)})
    prices["close"] = 100 * 1.01 ** np.arange(len(prices))
    benchmarks.save_benchmark("SPY", prices, "test")
    value = benchmark_in_money(daily, "SPY", 1000)
    assert len(value) == 6 and abs(value.iloc[-1] - 1000 * 1.01 ** 6) < 1e-6
    daily["SPY_net"] = 0.02                                        # the backtest's own column wins
    assert abs(benchmark_in_money(daily, "SPY", 1000).iloc[-1] - 1000 * 1.02 ** 6) < 1e-6


def test_luck_figures():
    """One huge day: the return without it, and which stock made the money."""
    import numpy as np

    from stockml.portfolio.backtest import luck

    net = np.r_[np.full(10, 0.01), 0.44, np.full(10, -0.005)]
    lk = luck(net, {"CAPR": 3000.0, "AAA": 50.0, "BBB": -120.0})
    assert lk["best_day"] == 10
    assert abs((1 + lk["total_return"]) / (1 + lk["without_best_day"]) - 1.44) < 1e-9
    assert list(lk["top_winners"]) == ["CAPR", "AAA"] and list(lk["top_losers"]) == ["BBB"]


def test_blend_with_a_model_that_forecast_part_of_the_period():
    """Days one model lacks (Chronos with max_days): the others carry the blend."""
    import numpy as np
    import pandas as pd

    from stockml.portfolio.signals import weighted_mean

    days = pd.bdate_range("2024-01-01", periods=10)
    full = pd.DataFrame(np.arange(30.0).reshape(10, 3), index=days, columns=list("ABC"))
    short = full.iloc[-3:] * 0 + 1.0
    mean = weighted_mean([full, short], [1.0, 1.0])
    assert mean.index.equals(days) and mean.notna().all().all()
    assert (mean.iloc[:7] == full.iloc[:7]).all().all()          # only the full model there
    assert (mean.iloc[-1] == (full.iloc[-1] + 1) / 2).all()
