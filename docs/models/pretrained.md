# Pretrained models and published reference numbers

Code: `src/stockml/models/pretrained/` · names: `chronos`, `kronos`

## How they are used here

Foundation models are **not trained on your data** (zero-shot). For every test day,
each stock's recent price history goes in, a forecast of tomorrow's close comes out,
and the forecast return $\hat P_{t+1}/P_t - 1$ is the stock's score. The scores are
evaluated exactly like every other model's.

They are slow (one forecast per stock per day), so `max_days` limits scoring to the
last N days of each split. Unscored days are skipped by the evaluation, so compare on
the same number of days (set the other models' test period to match, or read the
leaderboard's `n_days`).

## Running them: what to expect

* **They do not train.** After the weights are downloaded and loaded, a zero-shot model
  forecasts every scored day of the validation and test periods (and the live day) for every
  stock. That is where the time goes. The Monitor page shows it as "valid day 12" / "test
  day 40" of N, with an estimate of the time left. There are no training-loss curves.
* **Scored days**: `max_days` (Chronos 250, Kronos 60) keeps only the last N days of each
  period. Kronos samples token by token, so it is far slower than Chronos: with 1000 stocks
  start with a smaller universe or `max_days: 20`.
* **Device**: `device: auto` (the default) uses the Mac GPU (MPS), an NVIDIA GPU, or the
  CPU. Operations MPS lacks fall back to the CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`, set by
  the dashboard's jobs). Set `device: cpu` if the GPU gives errors.
* **"You are sending unauthenticated requests to the HF Hub"** is only a warning: the models
  are public and download without an account. A free Hugging Face token gives higher rate
  limits and faster downloads: create one at huggingface.co → Settings → Access Tokens, then
  run `hf auth login` once (or `export HF_TOKEN=hf_...` before starting the dashboard).
* **"MallocStackLogging: can't turn off malloc stack logging because it was not enabled"**
  is macOS noise when a process inherits that variable (e.g. started from an IDE); harmless,
  and the dashboard's jobs no longer pass it on.

## The maths

Both models are used zero-shot. For each scored day $t$, each stock's last `context_length` days of
history go in, a forecast of tomorrow's close $\hat P_{i,t+1}$ comes out, and

$$
s_{i,t} = \frac{\hat P_{i,t+1}}{P_{i,t}} - 1
$$

**Chronos-Bolt** forecasts quantiles. The score uses the median $\hat P^{(0.5)}$; the 10% and 90% quantiles
define a normal forecast distribution (a normal's 10–90% range is $2 \times 1.2816 = 2.563$ standard deviations):

$$
r_{i,t+1} \sim \mathcal N\!\Big(\hat r^{(0.5)}_{i,t},\; \Big(\frac{\hat r^{(0.9)}_{i,t} - \hat r^{(0.1)}_{i,t}}{2.563}\Big)^2\Big),
\qquad \hat r^{(q)} = \hat P^{(q)}_{i,t+1}/P_{i,t} - 1
$$

**Kronos** tokenises each candle $(O, H, L, C, V)$ into a coarse and a fine token and predicts the next
candle autoregressively (temperature 1, top-p 0.9); with `sample_count` > 1 the forecast is the
average of that many sampled candles. Days outside the last
`max_days` of a split are not scored (NaN) and are skipped by the evaluation.

## Kronos — built for candlestick data

Shi, Y., Fu, Z., Chen, S., Zhao, B., Xu, W., Zhang, C. & Li, J. *Kronos: A Foundation
Model for the Language of Financial Markets.* AAAI 2026 (arXiv:2508.02739).
Code and weights: <https://github.com/shiyu-coder/Kronos> · Hugging Face `NeoQuasar/Kronos-*`

* **Tokenizer**: each OHLCV candle is quantised into a coarse and a fine discrete token
  (a learned hierarchical codebook), preserving price–volume interactions.
* **Model**: decoder-only Transformer trained autoregressively on more than 12 billion
  candles from 45 exchanges, i.e. on market data only.
* **Reported**: in zero-shot tests, +93% RankIC over the best general time-series
  foundation model and +87% over the best non-pretrained baseline on their price-forecasting benchmark.
* Sizes: Kronos-mini (4.1M parameters, context 2048), Kronos-small (24.7M, 512), Kronos-base, Kronos-large (not public).

Install (not on PyPI):

```bash
git clone https://github.com/shiyu-coder/Kronos external/Kronos     # in the repo folder
pip install -e ".[pretrained]"        # einops, safetensors, huggingface_hub (+ chronos)
```

Don't `pip install -r external/Kronos/requirements.txt`: it pins old versions of pandas
and huggingface_hub that can break this project. Then uncomment `kronos:` in
`configs/us_stocks.yaml`. The Train page warns before training if the code or packages are
missing.

Settings: `batch_size` (stocks per forward pass, default 64; lower it if the worker is killed
for lack of memory), `max_days` (only the last N test days, default 60, as Kronos is slow on
a CPU), `context_length`, `sample_count`, `device` (`cuda` / `mps` if you have one).

## Chronos-Bolt — general time-series model

Ansari, A. F. et al. *Chronos: Learning the Language of Time Series.* TMLR 2024
(arXiv:2403.07815). Code: <https://github.com/amazon-science/chronos-forecasting>

* T5-style model pre-trained on many kinds of time series (energy, traffic, retail,
  weather, synthetic…), not specifically finance. Chronos-Bolt is the faster successor.
* `pip install -e ".[pretrained]"` (or `pip install "chronos-forecasting>=1.4"`), then uncomment
  `chronos:` in a config. Works with chronos-forecasting 1.x and 2.x (2.x renamed the
  forecast argument, which made this wrapper fail before 0.3.0).
* Settings: `model_id` (`amazon/chronos-bolt-tiny|mini|small|base`), `batch_size` (256),
  `max_days`, `context_length`, `device`.

## Other foundation models worth comparing (not wrapped yet)

| Model | Paper | Notes |
|---|---|---|
| TimesFM 2.5 (Google) | Das et al., ICML 2024, arXiv:2310.10688 | decoder-only, strong general baseline |
| Moirai 2.0 (Salesforce) | Woo et al., ICML 2024, arXiv:2402.02592 | universal multivariate forecaster |
| FinCast | arXiv:2508.19609 | foundation model trained on financial series |

To add one, copy `chronos_model.py`: load the model in `fit`, forecast in `predict`,
and register the name in `models/registry.py`.

## What the literature says about foundation models on returns

* **General models are a decent default, not a breakthrough.** A 2026 benchmark
  (Noguer i Alonso & Pereira Franklin, arXiv:2606.27100) found Moirai-2.0 and
  TimesFM-2.5 the most consistent, a supervised iTransformer still winning on some
  assets, and improvements over a random walk "sparse and small".
* **Finance-specific pretraining matters.** Rahimikia, Ni & Wang (arXiv:2511.18578)
  report that off-the-shelf TSFMs did poorly zero-shot and after fine-tuning, while
  models pre-trained from scratch on financial data did substantially better.

## Published reference numbers (different data! for orientation only)

Qlib benchmark, CSI300 (China A-shares), daily, test 2017–2020
(<https://github.com/microsoft/qlib/tree/main/examples/benchmarks>):

| Model | Features | Rank IC |
|---|---|---|
| LightGBM | Alpha360 | 0.0499 |
| LightGBM | Alpha158 | 0.0469 |
| HIST | Alpha360 | 0.0667 |

To compare your implementation with these, you need the same data (Qlib CN data),
features (Alpha158/Alpha360) and periods. Numbers from different markets, universes
or periods are not comparable: Chinese A-shares are generally considered more
predictable than US large caps.

## References

* Kronos, Chronos, TimesFM, Moirai papers (above).
* Noguer i Alonso, M. & Pereira Franklin, R. (2026). *Pretrained Time-Series Foundation Models for Financial Return Forecasting.* arXiv:2606.27100.
* Rahimikia, E., Ni, H. & Wang, W. (2025). *Re(Visiting) Time Series Foundation Models in Finance.* arXiv:2511.18578.
* Xu, W. et al. (2021). *HIST: A Graph-based Framework for Stock Trend Forecasting via Mining Concept-Oriented Shared Information.* arXiv:2110.13716.

## Chronos as a distribution model (v0.2)

Chronos samples many possible futures. Besides the median (its score), the 10% and 90%
quantiles of those samples now define a normal distribution with
scale $(q_{90} - q_{10}) / 2.563$, so Chronos also appears on the **Distributions** page and
can be used as `vol_source` for a portfolio. This path is untested in the repository's
CI (it needs the Hugging Face model download); please report problems.
