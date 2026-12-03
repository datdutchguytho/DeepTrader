"""Every model's hyper-parameters: meaning, default, sensible range, and presets.

The Models page builds its forms from this catalogue, and ``tests/test_pipeline.py`` checks
that every default here equals the default in the model's code. Settings are grouped:

* **Architecture**: the size and shape of the network;
* **Regularisation**: what keeps it from memorising noise;
* **Training**: how it is fitted (for the neural networks: per-model overrides of the shared
  ``train`` section, see ``PER_MODEL_TRAIN`` in config.py);
* **Prediction**: what happens after fitting (how many days are scored, on which hardware).

No heavy imports: the dashboard reads this on every change.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

from stockml.config import PER_MODEL_TRAIN, TrainConfig

GROUPS = ["Architecture", "Regularisation", "Training", "Prediction"]
FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "vol_20", "range_hl", "ret_oc", "volume_z", "ma_gap_20"]


@dataclass
class Param:
    name: str
    default: Any
    help: str
    group: str = "Architecture"
    kind: str = ""                 # int | float | bool | choice | text | lags | optional_int (derived if empty)
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list | None = None
    log: bool = False              # a value you'd change by factors of 10 (learning rate, ...)

    def __post_init__(self):
        if not self.kind:
            if self.choices:
                self.kind = "choice"
            elif isinstance(self.default, bool):
                self.kind = "bool"
            elif isinstance(self.default, int):
                self.kind = "int"
            elif isinstance(self.default, float):
                self.kind = "float"
            else:
                self.kind = "text"


@dataclass
class ModelSpec:
    name: str
    family: str
    summary: str
    doc: str                                  # docs slug (Docs page ?doc=...)
    params: list[Param] = field(default_factory=list)
    neural: bool = False                      # uses the shared training loop (train overrides apply)
    presets: dict[str, dict] = field(default_factory=dict)

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}


# ----------------------------------------------------------------- shared pieces --
def _dropout(default: float = 0.1) -> Param:
    return Param("dropout", default, "Share of neurons switched off at random during training. Fights "
                 "overfitting; daily stock data is so noisy that 0.1-0.3 is usual. Also what MC dropout "
                 "uses to measure uncertainty.", "Regularisation", min=0.0, max=0.8, step=0.05)


def _hidden(default: int, name: str = "hidden_size") -> Param:
    return Param(name, default, "Width of the network: the length of the vector that summarises each "
                 "stock. Bigger = can learn more, but overfits sooner on noisy data. 16-128; must be "
                 "divisible by the number of attention heads.", "Architecture", min=4, max=1024, step=4)


def _heads(default: int, name: str = "n_heads", what: str = "across stocks") -> Param:
    return Param(name, default, f"Attention heads {what}: each head can learn a different kind of "
                 "relation (sector peers, leaders, similar volatility). The width is split over the "
                 "heads, so it must divide it.", "Architecture", min=1, max=16)


def _ff_mult() -> Param:
    return Param("ff_mult", 2, "Width of the feed-forward layer inside each attention block, as a "
                 "multiple of the model width. Transformers often use 4; 2 is lighter.", "Architecture",
                 min=1, max=8)


def _embedding() -> Param:
    return Param("use_stock_embedding", True, "Add a learned identity vector per stock, so the model can "
                 "learn that a *particular* stock leads another. Off = the model only compares what the "
                 "stocks' recent histories look like.", "Architecture")


TRAIN_HELP = {f.name: f.metadata.get("help", "") for f in fields(TrainConfig)}
TRAIN_LIMITS = {
    "epochs": dict(min=1, max=1000), "batch_size": dict(min=1, max=256),
    "lr": dict(min=1e-6, max=0.1, log=True), "weight_decay": dict(min=0.0, max=1.0, log=True),
    "patience": dict(min=1, max=200), "lr_decay_factor": dict(min=0.05, max=1.0, step=0.05),
    "lr_decay_patience": dict(min=1, max=50), "grad_clip": dict(min=0.0, max=100.0, step=0.5),
    "seed": dict(min=0, max=2**31 - 1), "mc_dropout_samples": dict(min=0, max=200),
}


def train_params() -> list[Param]:
    """The training settings a neural network may override (defaults = the shared section)."""
    out = []
    for f in fields(TrainConfig):
        if f.name in PER_MODEL_TRAIN:
            out.append(Param(f.name, f.default, TRAIN_HELP[f.name], "Training",
                             choices=f.metadata.get("choices"), **TRAIN_LIMITS.get(f.name, {})))
    return out


# --------------------------------------------------------------------- catalogue --
SPECS: dict[str, ModelSpec] = {}


def _add(spec: ModelSpec) -> None:
    SPECS[spec.name] = spec


_add(ModelSpec("random", "Baseline", "Random scores: shows what pure luck looks like for your data.",
               "models-baselines", [
                   Param("seed", 0, "Random seed. Change it to see how much a lucky draw can score.", "Prediction",
                         min=0, max=2**31 - 1)]))
_add(ModelSpec("historical_mean", "Baseline", "Each stock's average return over the training period.",
               "models-baselines"))
_add(ModelSpec("momentum", "Baseline", "Winners keep winning: the score is the stock's recent return.",
               "models-baselines", [
                   Param("feature", "ret_20", "Which return to rank on: ret_20 (a month), ret_60 (a quarter), "
                         "ret_5 (a week).", "Architecture", choices=FEATURES)],
               presets={"Month (default)": {"feature": "ret_20"}, "Quarter": {"feature": "ret_60"}}))
_add(ModelSpec("reversal", "Baseline", "Losers bounce back: the score is minus the recent return.",
               "models-baselines", [
                   Param("feature", "ret_5", "Which return to reverse: ret_5 (a week, default), ret_1 (one "
                         "day: the classic daily reversal).", "Architecture", choices=FEATURES)],
               presets={"Week (default)": {"feature": "ret_5"}, "One day": {"feature": "ret_1"}}))

_add(ModelSpec("lightgbm", "Boosted trees", "Gradient-boosted trees on the features of the last days.",
               "models-lightgbm", [
                   Param("lags", (0, 1, 2, 4, 9), "Which past days' features each row gets (0 = today). Every "
                         "lag adds 9 columns. Must be shorter than the lookback.", "Architecture", kind="lags"),
                   Param("num_leaves", 31, "Leaves per tree: how many groups a tree can split the stocks "
                         "into. More = more interactions, more overfitting.", "Architecture", min=2, max=1024),
                   Param("max_depth", -1, "Maximum depth of a tree; -1 = limited by num_leaves only.",
                         "Architecture", min=-1, max=64),
                   Param("min_data_in_leaf", 200, "Rows a leaf must contain. High values average over many "
                         "stock-days, which noisy data needs.", "Regularisation", min=1, max=100_000),
                   Param("feature_fraction", 0.8, "Share of columns each tree may use.", "Regularisation",
                         min=0.1, max=1.0, step=0.05),
                   Param("bagging_fraction", 0.8, "Share of rows each tree is fitted on.", "Regularisation",
                         min=0.1, max=1.0, step=0.05),
                   Param("lambda_l1", 0.0, "L1 penalty on leaf values (pushes small ones to 0).",
                         "Regularisation", min=0.0, max=100.0, step=0.1),
                   Param("lambda_l2", 1.0, "L2 penalty on leaf values (shrinks them).", "Regularisation",
                         min=0.0, max=100.0, step=0.1),
                   Param("min_gain_to_split", 0.0, "A split must reduce the loss by at least this much.",
                         "Regularisation", min=0.0, max=10.0, step=0.01),
                   Param("learning_rate", 0.02, "How much each tree contributes. Smaller = more trees "
                         "needed, usually a bit better.", "Training", min=0.001, max=0.5, log=True),
                   Param("num_boost_round", 1000, "Maximum number of trees.", "Training", min=10, max=20_000),
                   Param("early_stopping_rounds", 50, "Stop after this many trees without a better "
                         "validation loss; the best round is kept.", "Training", min=5, max=1000),
                   Param("objective", "regression", "regression = squared error; huber = less sensitive "
                         "to extreme returns.", "Training", choices=["regression", "huber"]),
               ],
               presets={"Fast": {"num_boost_round": 300, "learning_rate": 0.05},
                        "Default": {},
                        "Careful (slower)": {"learning_rate": 0.01,
                                                                      "num_boost_round": 3000,
                                                                      "min_data_in_leaf": 500,
                                                                      "lambda_l2": 5.0}}))

_RNN = [
    _hidden(64), Param("num_layers", 1, "Stacked recurrent layers. 1-2 is plenty for daily data.",
                       "Architecture", min=1, max=6),
    _dropout(0.1),
]
for _cell, _what in (("lstm", "Long short-term memory network"), ("gru", "Gated recurrent unit network")):
    _add(ModelSpec(_cell, "Recurrent", f"{_what}, one stock at a time (Fischer & Krauss 2018).",
                   "models-lstm-gru", [Param(p.name, p.default, p.help, p.group, p.kind, p.min, p.max, p.step,
                                             p.choices, p.log) for p in _RNN],
                   neural=True,
                   presets={"Small (CPU, noisy data)": {"hidden_size": 16, "dropout": 0.2},
                            "Default": {},
                            "Large (GPU)": {"hidden_size": 128, "num_layers": 2, "dropout": 0.2}}))

_add(ModelSpec("itransformer", "Attention", "Every stock is one token; stocks attend to each other "
               "(Liu et al. 2024).", "models-itransformer", [
                   _hidden(64, "d_model"), _heads(4), Param("n_layers", 2, "Attention blocks stacked.",
                                                            "Architecture", min=1, max=8),
                   _ff_mult(), _embedding(), _dropout(0.1)],
               neural=True,
               presets={"Small (CPU, against overfitting)": {"d_model": 32, "n_layers": 1, "dropout": 0.3},
                        "Default": {}, "Large (GPU)": {"d_model": 128, "n_heads": 8, "n_layers": 3}}))
_add(ModelSpec("dtml", "Attention", "Attention-LSTM per stock + market context + attention across stocks "
               "(Yoo et al. 2021).", "models-dtml", [
                   _hidden(64), _heads(4),
                   Param("market_weight", 0.1, "How strongly the market summary is added to every stock "
                         "(β in the paper).", "Architecture", min=0.0, max=2.0, step=0.05),
                   _dropout(0.1)],
               neural=True,
               presets={"Small (CPU)": {"hidden_size": 32}, "Default": {},
                        "Large (GPU)": {"hidden_size": 128, "n_heads": 8}}))
_add(ModelSpec("master", "Attention", "Market-gated features; attention over time, then across stocks "
               "(Li et al. 2024).", "models-master", [
                   _hidden(64, "d_model"), _heads(4, "t_heads", "over the days of a stock"),
                   _heads(2, "s_heads", "across stocks"), _ff_mult(),
                   Param("gate_temperature", 5.0, "Softens the market gate: higher = feature weights closer "
                         "to equal, lower = the market state can switch features on and off.",
                         "Architecture", min=0.1, max=50.0, step=0.5),
                   _dropout(0.3)],
               neural=True,
               presets={"Small (CPU, many stocks)": {"d_model": 32, "t_heads": 2, "s_heads": 2,
                                                     "train": {"batch_size": 2}},
                        "Default": {},
                        "Paper (GPU)": {"d_model": 256, "t_heads": 4, "s_heads": 2, "dropout": 0.5,
                                        "ff_mult": 4}}))
_add(ModelSpec("cross_attention", "Attention", "This lab's design: a GRU per stock, then attention "
               "across all stocks.", "models-cross-attention", [
                   _hidden(64), _heads(4),
                   Param("n_layers", 1, "Attention blocks stacked.", "Architecture", min=1, max=8),
                   Param("encoder_layers", 1, "GRU layers in the per-stock encoder.", "Architecture", min=1, max=4),
                   _ff_mult(), _embedding(),
                   Param("use_cross_attention", True, "Off = the ablation `cross_attention_off`: no looking "
                         "across stocks.", "Architecture"),
                   _dropout(0.1)],
               neural=True,
               presets={"Small (CPU)": {"hidden_size": 32},
                        "Default": {},
                        "Patient (finds weak links late)": {"train": {"patience": 15, "epochs": 80}},
                        "Large (GPU)": {"hidden_size": 128, "n_heads": 8, "n_layers": 2}}))
_add(ModelSpec("cross_attention_off", "Attention (ablation)", "cross_attention without the attention "
               "across stocks: the control experiment.", "models-cross-attention", [
                   _hidden(64), _heads(4),
                   Param("n_layers", 1, "Unused without attention (kept equal to cross_attention).",
                         "Architecture", min=1, max=8),
                   Param("encoder_layers", 1, "GRU layers in the per-stock encoder.", "Architecture", min=1, max=4),
                   _ff_mult(), _embedding(),
                   Param("use_cross_attention", False, "Must stay off: that is what this model is.",
                         "Architecture"),
                   _dropout(0.1)],
               neural=True))
_add(ModelSpec("gru_t", "Distribution", "A GRU that forecasts a Student-t distribution of tomorrow's "
               "return (DeepAR-style).", "models-gru-t", [
                   _hidden(32), Param("num_layers", 1, "Stacked GRU layers.", "Architecture", min=1, max=4),
                   Param("min_df", 2.5, "Lowest tail parameter ν allowed. Lower = fatter tails possible; "
                         "must stay above 2 for the variance to exist.", "Architecture", min=2.05, max=30.0,
                         step=0.05),
                   _dropout(0.1)],
               neural=True,
               presets={"Default": {}, "Larger": {"hidden_size": 64, "num_layers": 2}}))
_add(ModelSpec("factorvae", "Distribution", "A learned factor model with uncertainty; also gives "
               "correlations (Duan et al. 2022).", "models-factorvae", [
                   _hidden(32), Param("num_layers", 1, "Stacked GRU layers in the feature extractor.",
                                      "Architecture", min=1, max=4),
                   Param("n_factors", 8, "Latent factors K: the shared drivers (market, sectors, styles).",
                         "Architecture", min=1, max=64),
                   Param("n_portfolios", 32, "Learned portfolios the posterior uses to read the factors "
                         "from tomorrow's returns. At least n_factors, at most the number of stocks.",
                         "Architecture", min=2, max=512),
                   Param("kl_weight", 1.0, "Weight of the KL term that teaches the prior to match the "
                         "posterior. Higher = prior closer to posterior, lower = better fit of the returns.",
                         "Regularisation", min=0.0, max=10.0, step=0.1),
                   _dropout(0.1)],
               neural=True,
               presets={"Default": {}, "More factors": {"n_factors": 16, "n_portfolios": 64}}))

_add(ModelSpec("ewma_vol", "Volatility", "RiskMetrics: exponentially weighted volatility.", "models-volatility", [
    Param("lam", 0.94, "Decay λ: weight of yesterday's variance. 0.94 = RiskMetrics' daily value (half-life "
          "~11 days); 0.97 = slower.", "Architecture", min=0.5, max=0.999, step=0.005)],
    presets={"RiskMetrics daily (0.94)": {"lam": 0.94}, "Slow (0.97)": {"lam": 0.97}}))
_add(ModelSpec("garch", "Volatility", "GARCH(1,1) with Student-t shocks, fitted per stock.", "models-volatility", [
    Param("min_days", 250, "Training days a stock needs for its own GARCH fit; with fewer it uses EWMA.",
          "Training", min=50, max=5000)]))

_add(ModelSpec("chronos", "Pretrained", "Amazon's time-series foundation model, zero-shot.",
               "models-pretrained", [
                   Param("model_id", "amazon/chronos-bolt-small", "Which Chronos-Bolt: tiny (9M parameters), "
                         "mini (21M), small (48M), base (205M). Bigger = slower, not always better on returns.",
                         "Architecture", choices=["amazon/chronos-bolt-tiny", "amazon/chronos-bolt-mini",
                                                  "amazon/chronos-bolt-small", "amazon/chronos-bolt-base"]),
                   Param("context_length", 256, "Past days of closes each forecast sees.", "Architecture",
                         min=16, max=2048),
                   Param("max_days", 250, "Only score the last N days of each period (0 = all). Scoring "
                         "every day for many stocks is slow on a CPU.", "Prediction", kind="optional_int",
                         min=0, max=5000),
                   Param("batch_size", 256, "Stocks per forward pass. Lower it if memory runs out.",
                         "Prediction", min=1, max=4096),
                   Param("device", "auto", "Hardware: auto = the Mac GPU (mps) or an NVIDIA GPU (cuda) if there is one, else the CPU.", "Prediction", choices=["auto", "cpu", "cuda", "mps"])],
               presets={"Quick look (tiny, last year)": {"model_id": "amazon/chronos-bolt-tiny", "max_days": 250},
                        "Default": {}}))
_add(ModelSpec("kronos", "Pretrained", "Foundation model trained on 12 billion candles, zero-shot.",
               "models-pretrained", [
                   Param("model_id", "NeoQuasar/Kronos-small", "Which Kronos: mini (4M parameters), small "
                         "(25M), base (102M).", "Architecture",
                         choices=["NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-small", "NeoQuasar/Kronos-base"]),
                   Param("tokenizer_id", "NeoQuasar/Kronos-Tokenizer-base", "The candle tokenizer; mini uses "
                         "Kronos-Tokenizer-2k.", "Architecture",
                         choices=["NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-Tokenizer-2k"]),
                   Param("context_length", 400, "Past candles each forecast sees (max 512 for small/base).",
                         "Architecture", min=16, max=2048),
                   Param("sample_count", 1, "Sampled futures averaged per forecast. More = steadier, slower.",
                         "Prediction", min=1, max=64),
                   Param("max_days", 60, "Only score the last N days of each period (0 = all).", "Prediction",
                         kind="optional_int", min=0, max=5000),
                   Param("batch_size", 64, "Stocks per forward pass. Lower it if the worker is killed for "
                         "lack of memory.", "Prediction", min=1, max=1024),
                   Param("device", "auto", "Hardware: auto = the Mac GPU (mps) or an NVIDIA GPU (cuda) if there is one, else the CPU.", "Prediction", choices=["auto", "cpu", "cuda", "mps"]),
                   Param("repo_path", "external/Kronos", "Where Kronos's code was cloned.", "Prediction")],
               presets={"Mini (fast)": {"model_id": "NeoQuasar/Kronos-mini",
                                        "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-2k"},
                        "Default": {}}))

for _spec in SPECS.values():
    if _spec.neural:
        _spec.params += train_params()


def changed(spec: ModelSpec, values: dict) -> dict:
    """Only the values that differ from the defaults ({"train": {...}} for training overrides)."""
    out, train = {}, {}
    for name, value in values.items():
        param = next((p for p in spec.params if p.name == name), None)
        if param is None or value == param.default or (isinstance(param.default, tuple)
                                                        and tuple(value) == param.default):
            continue
        (train if param.group == "Training" and spec.neural and name in PER_MODEL_TRAIN else out)[name] = value
    if train:
        out["train"] = train
    return out


def flatten(params: dict) -> dict:
    """{..., "train": {...}} -> one flat dict (the form's view)."""
    params = dict(params or {})
    train = params.pop("train", None) or {}
    return {**params, **train}


def count_parameters(model: str, params: dict, n_stocks: int = 100, lookback: int = 20) -> int | None:
    """Number of trainable weights of a neural network with these settings.

    Runs in a separate Python process so the dashboard never imports PyTorch itself.
    Returns None for models that are not neural networks or when building fails.
    """
    import json
    import subprocess
    import sys

    if model not in SPECS or not SPECS[model].neural:
        return None
    arch = {k: list(v) if isinstance(v, tuple) else v for k, v in (params or {}).items() if k != "train"}
    code = ("import json,sys,importlib;from stockml.models.registry import NEURAL_NETS;"
            "from stockml.data.features import STOCK_FEATURES,MARKET_FEATURES;"
            "a=json.loads(sys.argv[1]);path,preset=NEURAL_NETS[a['model']];m,c=path.split(':');"
            "cls=getattr(importlib.import_module(m),c);"
            "net=cls(n_features=len(STOCK_FEATURES),n_market_features=len(MARKET_FEATURES),"
            "n_stocks=a['n_stocks'],lookback=a['lookback'],**{**preset,**a['params']});"
            "print(sum(p.numel() for p in net.parameters() if p.requires_grad))")
    payload = json.dumps({"model": model, "params": arch, "n_stocks": n_stocks, "lookback": lookback})
    try:
        out = subprocess.run([sys.executable, "-c", code, payload], capture_output=True, text=True, timeout=120)
        return int(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else None
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None
