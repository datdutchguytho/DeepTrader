"""Fast checks that the pipeline is correct. Run with:  pytest -q"""

import numpy as np
import pandas as pd
import pytest
import torch

from stockml.config import BacktestConfig, DataConfig, SyntheticConfig, TrainConfig
from stockml.data import features as feat
from stockml.data.dataset import build_market_data
from stockml.data.synthetic import make_synthetic_market
from stockml.evaluation import evaluate
from stockml.models.registry import NEURAL_NETS, build_predictor, load_class
from stockml.training.run_logger import RunLogger


@pytest.fixture(scope="module")
def data():
    cfg = DataConfig(source="synthetic", synthetic=SyntheticConfig(n_stocks=12, n_days=400, n_sectors=3, n_leaders=3), lookback=10)
    return build_market_data(cfg)


def test_features_do_not_look_ahead():
    """Changing prices after day t must not change any feature of day t or earlier."""
    prices, _ = make_synthetic_market(SyntheticConfig(n_stocks=5, n_days=300))
    cutoff = prices["date"].sort_values().unique()[200]

    changed = prices.copy()
    future = changed["date"] > cutoff
    changed.loc[future, ["open", "high", "low", "close"]] *= 1.5
    changed.loc[future, "volume"] *= 3

    original = feat.stock_features(feat.to_wide(prices))
    modified = feat.stock_features(feat.to_wide(changed))
    for name in original:
        before = original[name].loc[:cutoff]
        after = modified[name].loc[:cutoff]
        pd.testing.assert_frame_equal(before, after, check_names=False, obj=name)

    market_before = feat.market_features(feat.to_wide(prices)).loc[:cutoff]
    market_after = feat.market_features(feat.to_wide(changed)).loc[:cutoff]
    pd.testing.assert_frame_equal(market_before, market_after)


def test_extended_features_do_not_look_ahead():
    """Same for the extended set: momentum, peer groups (learned sectors) and market regime."""
    prices, _ = make_synthetic_market(SyntheticConfig(n_stocks=24, n_days=700, n_sectors=4))
    days = prices["date"].sort_values().unique()
    cutoff = days[520]
    changed = prices.copy()
    future = changed["date"] > cutoff
    rng = np.random.default_rng(0)
    shock = pd.Series(rng.uniform(0.5, 2.0, changed["ticker"].nunique()), index=changed["ticker"].unique())
    changed.loc[future, ["open", "high", "low", "close"]] = changed.loc[future, ["open", "high", "low", "close"]] \
        .mul(changed.loc[future, "ticker"].map(shock), axis=0)
    changed.loc[future, "volume"] *= 3
    for make in (feat.extended_stock_features, lambda w: {"regime": feat.regime_features(w)}):
        original, modified = make(feat.to_wide(prices)), make(feat.to_wide(changed))
        for name in original:
            pd.testing.assert_frame_equal(original[name].loc[:cutoff], modified[name].loc[:cutoff],
                                          check_names=False, obj=name)
    # peer groups recover the synthetic sectors (stocks i and i + n_sectors share a sector)
    groups = feat.peer_groups(feat.to_wide(prices)["close"].pct_change(fill_method=None), n_groups=4).iloc[-1]
    sector = np.arange(24) % 4
    pairs = [(i, j) for i in range(24) for j in range(i + 1, 24)]
    agree = np.mean([(groups.iloc[i] == groups.iloc[j]) == (sector[i] == sector[j]) for i, j in pairs])
    assert agree > 0.9


def test_extended_feature_set_builds_and_trains(tmp_path):
    from stockml.config import DataConfig
    from stockml.data.dataset import build_market_data

    data = build_market_data(DataConfig(source="synthetic", feature_set="extended", lookback=10,
                                        synthetic=SyntheticConfig(n_stocks=12, n_days=500, n_sectors=3)))
    assert len(data.stock_feature_names) == len(feat.STOCK_FEATURES) + len(feat.EXTENDED_STOCK_FEATURES)
    assert data.market_features.shape[1] == len(feat.MARKET_FEATURES) + len(feat.REGIME_FEATURES)
    assert np.isfinite(data.stock_features).all() and np.isfinite(data.market_features).all()
    # extended features don't remove days or stocks the basic set can use
    basic = build_market_data(DataConfig(source="synthetic", lookback=10,
                                         synthetic=SyntheticConfig(n_stocks=12, n_days=500, n_sectors=3)))
    assert (data.mask == basic.mask).all()
    for name in ("gru", "lightgbm", "master"):
        predictor = build_predictor(name, {}, TrainConfig(epochs=1, batch_size=16))
        predictor.fit(data, RunLogger(tmp_path / name))
        assert np.isfinite(predictor.predict(data, "test")).all()


def test_label_is_next_day_return():
    prices, _ = make_synthetic_market(SyntheticConfig(n_stocks=3, n_days=50))
    wide = feat.to_wide(prices)
    label = feat.next_day_return(wide)
    close = wide["close"]
    assert np.isclose(label.iloc[10, 0], close.iloc[11, 0] / close.iloc[10, 0] - 1)
    assert label.iloc[-1].isna().all()


def test_splits_are_chronological_and_disjoint(data):
    train, valid, test = (data.splits[s] for s in ("train", "valid", "test"))
    assert train.max() < valid.min() < valid.max() < test.min()
    assert valid.min() - train.max() > 1  # embargo


def test_window_shapes(data):
    sample = data.window(int(data.splits["train"][0]))
    n, l, f = data.n_stocks, data.lookback, len(data.stock_feature_names)
    assert sample["x"].shape == (n, l, f)
    assert sample["market"].shape == (l, len(data.market_feature_names))
    assert sample["y"].shape == (n,)


@pytest.mark.parametrize("name", list(NEURAL_NETS))
def test_neural_nets_forward_and_mask(name, data):
    path, defaults = NEURAL_NETS[name]
    net = load_class(path)(n_features=9, n_market_features=7, n_stocks=data.n_stocks, lookback=data.lookback,
                    **defaults)
    x = torch.randn(2, data.n_stocks, data.lookback, 9)
    market = torch.randn(2, data.lookback, 7)
    mask = torch.ones(2, data.n_stocks, dtype=torch.bool)
    mask[0, -2:] = False
    scores = net(x, market, mask)
    assert scores.shape == (2, data.n_stocks)
    assert torch.isfinite(scores).all()
    for tensor in net.insight_tensors().values():
        assert tensor.shape[0] == 2


@pytest.mark.parametrize("name", ["historical_mean", "reversal", "lightgbm", "gru", "cross_attention"])
def test_models_fit_predict_evaluate(name, data, tmp_path):
    predictor = build_predictor(name, {}, TrainConfig(epochs=1, batch_size=16))
    predictor.fit(data, RunLogger(tmp_path))
    scores = predictor.predict(data, "test")
    assert scores.shape == (len(data.splits["test"]), data.n_stocks)
    result = evaluate(scores, data, "test", BacktestConfig())
    assert -1 <= result["summary"]["rank_ic"] <= 1
    assert len(result["backtest"]) > 0


def test_perfect_scores_give_perfect_rank_ic(data):
    days = data.splits["test"]
    result = evaluate(data.label_raw[days].copy(), data, "test", BacktestConfig())
    assert result["summary"]["rank_ic"] > 0.99


def test_lightgbm_path_does_not_import_torch():
    """On macOS, torch + LightGBM in one process crash (two OpenMP runtimes).
    The LightGBM worker must therefore never import torch."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from stockml.config import DataConfig, SyntheticConfig, TrainConfig\n"
        "from stockml.data.dataset import build_market_data\n"
        "from stockml.models import build_predictor\n"
        "import stockml.run, stockml.evaluation\n"
        "p = build_predictor('lightgbm', {}, TrainConfig())\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_saved_dataset_round_trip(tmp_path, monkeypatch):
    from stockml.config import DataConfig, SyntheticConfig
    from stockml.data import datasets
    from stockml.data.dataset import build_market_data

    monkeypatch.setattr(datasets, "DATASETS_DIR", tmp_path)
    datasets.generate_synthetic("tiny", SyntheticConfig(n_stocks=8, n_days=300, n_sectors=2, n_leaders=2))
    table = datasets.list_datasets()
    assert table.loc[0, "status"] == "ready" and table.loc[0, "tickers"] == 8
    data = build_market_data(DataConfig(source="dataset", dataset="tiny", lookback=10))
    assert data.n_stocks == 8 and data.metadata.get("leaders")


def test_every_setting_is_explained():
    from stockml.config import describe
    assert all(row["explanation"] for row in describe())


def test_shipped_configs_load():
    from pathlib import Path

    from stockml.config import load_config
    for path in Path("configs").glob("*.yaml"):
        load_config(path)


def test_stooq_import_picks_liquid_stocks(tmp_path, monkeypatch):
    import zipfile

    import numpy as np
    import pandas as pd

    from stockml.data import datasets

    monkeypatch.setattr(datasets, "DATASETS_DIR", tmp_path / "datasets")
    dates = pd.bdate_range("2020-01-01", periods=300)
    header = "<TICKER>,<PER>,<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>"
    path = tmp_path / "d_us_txt.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for i, (folder, price, volume) in enumerate([("nyse stocks", 50, 1e6), ("nasdaq stocks", 20, 1e5),
                                                      ("nasdaq stocks", 1, 1e9), ("nasdaq etfs", 100, 1e9)]):
            rows = [f"T{i}.US,D,{d:%Y%m%d},000000,{price},{price},{price},{price * (1 + 0.01 * np.sin(k))},{volume},0"
                    for k, d in enumerate(dates)]
            archive.writestr(f"data/daily/us/{folder}/1/t{i}.us.txt", "\n".join([header, *rows]))
    assert datasets.stooq_categories(path) == {"nasdaq etfs": 1, "nasdaq stocks": 2, "nyse stocks": 1}
    datasets.import_stooq("s", path, top=1, start="2020-01-01")
    prices, _ = datasets.load_dataset("s")
    # T2 trades most but is a penny stock, T3 is an ETF: the most traded real stock is T0
    assert prices["ticker"].unique().tolist() == ["T0"]


def test_stooq_import_reports_why_stocks_are_missing(tmp_path, monkeypatch, capsys):
    import json
    import zipfile

    import pandas as pd

    from stockml.data import datasets

    monkeypatch.setattr(datasets, "DATASETS_DIR", tmp_path / "datasets")
    header = "<TICKER>,<PER>,<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>"
    path = tmp_path / "d_us_txt.zip"
    files = [("nyse stocks", "aaa", "2020-01-01", 1e6), ("nasdaq stocks", "aaa", "2020-01-01", 1e7),  # same ticker
             ("nasdaq stocks", "bbb", "2020-01-01", 1e5), ("nyse stocks", "late", "2020-06-01", 1e9)]
    with zipfile.ZipFile(path, "w") as archive:
        for folder, ticker, first, volume in files:
            rows = [f"{ticker.upper()}.US,D,{d:%Y%m%d},000000,10,10,10,{10 + k % 3},{volume},0"
                    for k, d in enumerate(pd.bdate_range(first, "2021-06-30"))]
            archive.writestr(f"data/daily/us/{folder}/1/{ticker}.us.txt", "\n".join([header, *rows]))
    datasets.import_stooq("s", path, top=10, start="2020-01-01")
    prices, meta = datasets.load_dataset("s")
    assert sorted(prices["ticker"].unique()) == ["AAA", "BBB"]
    assert not prices.duplicated(["date", "ticker"]).any()
    assert prices.loc[prices["ticker"] == "AAA", "volume"].iloc[0] == 1e7   # the more traded file wins
    saved = json.loads((tmp_path / "datasets" / "s" / "meta.json").read_text(encoding="utf-8"))
    assert saved["candidates"] == 2 and saved["removed"]["same ticker in another folder"] == 1
    assert "only 2 qualify" in capsys.readouterr().out


def test_y_scale_handles_negative_losses():
    import plotly.graph_objects as go
    from stockml.dashboard.charts import y_scale

    fig = go.Figure([go.Scatter(x=[1, 2, 3], y=[-0.01, -0.05, -0.06], name="train"),
                     go.Scatter(x=[1, 2, 3], y=[-0.02, -0.03, -0.031], name="validation")])
    fig.update_yaxes(title_text="loss")
    y_scale(fig, "log")
    assert fig.layout.yaxis.type == "log" and min(min(t.y) for t in fig.data) > 0
    fig = go.Figure([go.Scatter(x=[1, 2], y=[5.0, 1.0], name="train"),
                     go.Scatter(x=[1, 2], y=[1.2, 1.1], name="validation")])
    y_scale(fig, "zoom", focus="validation")
    low, high = fig.layout.yaxis.range
    assert 1.0 < low < 1.1 and 1.2 < high < 1.3


def test_format_duration():
    from stockml.timefmt import format_duration
    assert format_duration(42) == "42 s"
    assert format_duration(381) == "6 min 21 s"
    assert format_duration(7500) == "2 h 05 min"
    assert format_duration(100000) == "1 d 3 h"
    assert format_duration(None) == "" and format_duration(float("nan")) == ""


def test_finish_now_keeps_a_usable_model(data, tmp_path):
    """'Finish now' on the Monitor page: training stops at once and the model still predicts."""
    from stockml.models.lightgbm_model import LightGBMModel
    from stockml.training.run_logger import FINISH_FILE, RunLogger

    logger = RunLogger(tmp_path / "lgb")
    (tmp_path / "lgb" / FINISH_FILE).write_text("now", encoding="utf-8")
    model = LightGBMModel(num_boost_round=500)
    model.fit(data, logger)
    assert model.booster.current_iteration() <= 2
    assert np.isfinite(model.predict(data, "test")).any()


def test_advice_flags_bad_settings_and_fixes_them():
    from stockml.advice import check, merge_fixes
    from stockml.config import ExperimentConfig

    cfg = ExperimentConfig()
    cfg.models = {"master": {"d_model": 50}, "gru": {"foo": 1}, "lightgbm": {}}
    cfg.train.patience = 40
    advice = check(cfg, n_stocks=50, n_days=1500)
    text = " ".join(a.message for a in advice)
    assert advice[0].level == "error" and "not divisible" in advice[0].message
    assert "Unknown hyper-parameter" in text and "patience" in text
    fixes = merge_fixes(advice)
    assert fixes["models"]["master"]["d_model"] % 4 == 0 and fixes["train"]["patience"] < 30
    cfg.models["master"]["d_model"] = fixes["models"]["master"]["d_model"]
    cfg.train.patience = fixes["train"]["patience"]
    assert not [a for a in check(cfg, 50, 1500) if a.level == "error" and a.topic == "master"]


def test_docs_parse_for_the_dashboard(tmp_path):
    """Every document parses; maths is balanced; links to other docs and images are resolved."""
    import re

    from stockml.dashboard import docs as library

    found = library.documents()
    assert {"scores", "optimisation", "models-overview", "models-master"} <= {d.slug for d in found}
    for doc in found:
        parsed = library.parse(doc.path)
        assert parsed.headings and parsed.headings[0].level == 1, doc.path
        anchors = [h.anchor for h in parsed.headings]
        assert len(anchors) == len(set(anchors))
        text = doc.path.read_text(encoding="utf-8")
        prose = re.sub(r"```.*?```", "", text, flags=re.S)
        prose = re.sub(r"`[^`]*`", "", prose)
        assert prose.count("$$") % 2 == 0, f"unbalanced $$ in {doc.path}"
        assert prose.replace("$$", "").count("$") % 2 == 0, f"unbalanced $ in {doc.path}"
        for _, target, _ in parsed.links:
            assert target.exists(), f"{doc.path} links to missing {target}"

    page = tmp_path / "docs" / "page.md"
    page.parent.mkdir()
    (tmp_path / "docs" / "other.md").write_text("# Other\n", encoding="utf-8")
    page.write_text("# Title\n\nSee [the other](other.md#part) and [web](https://x.org).\n\n"
                    "```bash\n# not a heading\n```\n\n![a chart](img.png)\n\n## Part $x$\n## Part $y$\n", encoding="utf-8")
    parsed = library.parse(page)
    assert [b.kind for b in parsed.blocks] == ["heading", "text", "image", "heading", "heading"]
    assert "**the other** ↗" in parsed.blocks[1].text and "https://x.org" in parsed.blocks[1].text
    assert parsed.links[0][1].resolve() == (tmp_path / "docs" / "other.md").resolve()
    assert [h.anchor for h in parsed.headings] == ["title", "part", "part-2"]
    assert library.search(library.documents(), "Grinold")


def test_model_catalogue_matches_the_code_and_presets_are_valid():
    from stockml.advice import defaults_of
    from stockml.config import PER_MODEL_TRAIN
    from stockml.models.params import SPECS, changed, flatten
    from stockml.models.registry import ALL_MODELS

    assert set(SPECS) == set(ALL_MODELS)
    for name, spec in SPECS.items():
        code = {k: v for k, v in defaults_of(name).items() if v is not None and k != "cell"}
        own = {p.name: p.default for p in spec.params if not (spec.neural and p.group == "Training")}
        for key, value in code.items():
            assert key in own, f"{name}.{key} is missing from the Models page"
            assert own[key] == value or tuple(own[key]) == value, f"{name}.{key}: {own[key]} != {value}"
        for label, preset in spec.presets.items():
            unknown = set(flatten(preset)) - {p.name for p in spec.params}
            assert not unknown, f"{name} preset {label}: {unknown}"
            assert set(preset.get("train", {})) <= set(PER_MODEL_TRAIN)
        assert changed(spec, spec.defaults()) == {}
    master = SPECS["master"]
    assert changed(master, {**master.defaults(), "d_model": 32, "batch_size": 2}) == {
        "d_model": 32, "train": {"batch_size": 2}}


def test_per_model_training_settings(tmp_path):
    import pytest

    from stockml import model_settings
    from stockml.advice import check, merge_fixes
    from stockml.config import config_from_dict, train_for

    cfg = config_from_dict({"train": {"epochs": 10, "patience": 3, "batch_size": 8},
                            "models": {"lstm": {}, "master": {"d_model": 32, "train": {"batch_size": 2,
                                                                                      "lr": 0.5}}}})
    assert train_for(cfg, "lstm").batch_size == 8
    assert train_for(cfg, "master").batch_size == 2 and train_for(cfg, "master").epochs == 10
    fixes = merge_fixes(check(cfg, 50, 2000))
    assert fixes["models"]["master"]["train"]["lr"] == 1e-3 and "lr" not in fixes["train"]
    with pytest.raises(ValueError):
        train_for(config_from_dict({"models": {"lstm": {"train": {"device": "cpu"}}}}), "lstm")

    path = tmp_path / "model_settings.yaml"
    model_settings.save({"master": {"d_model": 32, "train": {"batch_size": 2}}, "lstm": {}}, path)
    saved = model_settings.load(path)
    assert saved == {"master": {"d_model": 32, "train": {"batch_size": 2}}}
    merged = model_settings.apply({"master": {"dropout": 0.2, "train": {"lr": 1e-4}}, "gru": {}}, saved)
    assert merged["master"] == {"dropout": 0.2, "d_model": 32, "train": {"lr": 1e-4, "batch_size": 2}}
    assert merged["gru"] == {}


def test_walk_forward_folds_never_look_ahead(tmp_path):
    import json

    from stockml.config import config_from_dict
    from stockml.data.dataset import build_market_data
    from stockml.run import run_model
    from stockml.walk_forward import make_folds

    cfg = config_from_dict({"data": {"source": "synthetic", "lookback": 10, "walk_forward_folds": 3,
                                     "synthetic": {"n_stocks": 15, "n_days": 900}},
                            "models": {"reversal": {}}})
    data = build_market_data(cfg.data)
    folds, notes = make_folds(data, 3, embargo=1)
    assert len(folds) == 3 and not notes
    assert np.array_equal(folds[-1].splits["test"], data.splits["test"])          # last = ordinary split
    for fold in folds:
        s = fold.splits
        assert s["train"].max() < s["valid"].min() <= s["valid"].max() < s["test"].min()
    tests = np.concatenate([f.splits["test"] for f in folds])
    assert np.all(np.diff(tests) > 0)                                             # consecutive, no overlap
    assert len(make_folds(data, 50)[0]) < 50 and make_folds(data, 50)[1]          # too many: dropped, noted

    run_model("reversal", {}, cfg, data, tmp_path)
    summary = json.loads((tmp_path / "reversal" / "summary.json").read_text(encoding="utf-8"))
    wf = summary["walk_forward"]
    assert len(wf["folds"]) == 3 and wf["combined"]["n_days"] > summary["test"]["n_days"]
    assert wf["folds"][-1]["rank_ic"] == pytest.approx(summary["test"]["rank_ic"])


def test_zero_shot_model_reports_progress(data, tmp_path, monkeypatch):
    """Chronos does not train: the status must show it forecasting day by day (fake weights here)."""
    import json
    import sys
    import types

    import torch

    class FakePipeline:
        def predict_quantiles(self, context, prediction_length, quantile_levels):
            last = torch.nan_to_num(context[:, -1:])
            return torch.stack([last * 0.99, last, last * 1.01], dim=-1), None

    fake = types.ModuleType("chronos")
    fake.BaseChronosPipeline = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakePipeline())
    monkeypatch.setitem(sys.modules, "chronos", fake)
    from stockml.models.pretrained.chronos_model import ChronosModel
    from stockml.training.run_logger import RunLogger

    logger = RunLogger(tmp_path / "chronos")
    model = ChronosModel(device="cpu", max_days=7)
    model.fit(data, logger)
    scores = model.predict(data, "test")
    assert np.isfinite(scores[-7:]).any() and np.isnan(scores[:-7]).all()
    status = json.loads((tmp_path / "chronos" / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "training" and status["batches"] == 7 and 0.5 < status["progress"] <= 1.0
    assert status["batch"] == "test day 6" and status["seconds_left_max"] >= 0


def test_models_load_the_prepared_data_instead_of_rebuilding_it(tmp_path, monkeypatch):
    """With thousands of stocks the features take minutes: build once, every model loads them."""
    import subprocess
    import sys

    from pathlib import Path

    from stockml import run as run_module
    from stockml.config import load_config

    ROOT = Path(__file__).resolve().parents[1]
    calls = []
    real = run_module.build_market_data
    monkeypatch.setattr(run_module, "build_market_data", lambda cfg: calls.append(1) or real(cfg))
    cfg = load_config(ROOT / "configs" / "synthetic.yaml")
    data = real(cfg.data)
    exp = tmp_path / "exp"
    exp.mkdir()
    run_module.save_experiment_info(exp, cfg, data)
    run_module.save_data_cache(exp, data)
    loaded = run_module.load_data(exp, cfg, RunLogger(exp / "random"))
    assert not calls and np.array_equal(loaded.stock_features, data.stock_features, equal_nan=True)
    run_module.drop_data_cache(exp)
    run_module.load_data(exp, cfg, RunLogger(exp / "random"))
    assert calls == [1]                      # no cache (e.g. a retry later): rebuilt
    # a whole run removes the cache at the end
    result = subprocess.run([sys.executable, "-m", "stockml.run", "--config", str(ROOT / "configs" / "synthetic.yaml"),
                             "--models", "random", "reversal", "--exp-dir", str(tmp_path / "full")],
                            capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "saving the prepared features" in result.stdout
    assert not (tmp_path / "full" / run_module.DATA_CACHE).exists()
    assert (tmp_path / "full" / "reversal" / "metrics.json").exists() or (tmp_path / "full" / "reversal").exists()
