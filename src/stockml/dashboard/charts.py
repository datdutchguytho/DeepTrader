"""Plotly figures for the dashboard. Each function takes plain DataFrames and
returns a figure, so they can also be used in notebooks.

Colour rules (kept consistent on every page):
* each model always has the same colour, whatever is selected (colour follows the
  entity, not its rank); baselines are greys with dashed lines;
* magnitudes (attention, importance) use one blue ramp, light -> dark;
* signed values (correlations, IC) use blue <-> red around a grey zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Validated categorical palette, in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREYS = ["#4d4d4d", "#7a7a7a", "#a3a3a3", "#c4c4c4"]
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f29a9a"], [1.0, "#b42324"]]

MODEL_COLORS = {
    "lightgbm": SERIES[0], "lstm": SERIES[1], "gru": SERIES[2], "itransformer": SERIES[3],
    "dtml": SERIES[4], "master": SERIES[5], "cross_attention": SERIES[6], "cross_attention_off": SERIES[7],
    "random": GREYS[3], "historical_mean": GREYS[2], "momentum": GREYS[1], "reversal": GREYS[0],
    "chronos": "#2b2b2b", "kronos": "#5c3d99", "market": "#191919",
    # distribution models (drawn dotted): related models share a colour, e.g. gru_t with gru
    "ewma_vol": GREYS[1], "garch": SERIES[5], "gru_t": SERIES[2], "factorvae": SERIES[4],
    # portfolios
    "optimised": SERIES[0], "blend": "#191919", "top": GREYS[1], "top_bottom": GREYS[1], "equal_weight": GREYS[0],
    # benchmarks (dash-dot)
    "SPY": "#191919", "URTH": SERIES[3], "ACWI": SERIES[1], "VT": SERIES[5], "QQQ": SERIES[6],
}
BENCHMARK_NAMES = {"SPY", "URTH", "ACWI", "VT", "QQQ", "IWDA.AS", "VWCE.DE", "^GSPC"}
BASELINES = {"random", "historical_mean", "momentum", "reversal", "market", "ewma_vol", "top", "top_bottom",
             "equal_weight"}
DISTRIBUTION_MODELS = {"garch", "gru_t", "factorvae"}


def model_color(model: str) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    # Unknown (user-added) models get a stable colour derived from their name.
    return SERIES[sum(map(ord, model)) % len(SERIES)]


def _line_style(model: str) -> dict:
    dash = ("dash" if model in BASELINES else "dot" if model in DISTRIBUTION_MODELS
            else "dashdot" if model in BENCHMARK_NAMES or model.isupper() else "solid")
    return {"color": model_color(model), "width": 2, "dash": dash}


def layout(fig: go.Figure, title: str, height: int = 380, **axes) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, y=0.99, yanchor="top", yref="container", x=0, xanchor="left"),
        height=height + 40, margin=dict(l=10, r=10, t=100, b=10),
        hovermode="x unified" if axes.pop("unified", False) else "closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        **axes,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zerolinecolor="rgba(128,128,128,0.4)")
    return fig


def lines(frames: dict[str, pd.Series], title: str, y_title: str, percent: bool = False) -> go.Figure:
    """One line per model. ``frames`` maps model -> Series indexed by x."""
    fig = go.Figure()
    for model, series in frames.items():
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name=model, mode="lines",
                                 line=_line_style(model)))
    return layout(fig, title, yaxis_title=y_title, unified=True,
                   yaxis_tickformat=".0%" if percent else None)


Y_SCALES = ["linear", "log", "zoom"]


def y_scale(fig: go.Figure, scale: str = "linear", focus: str | None = None) -> go.Figure:
    """Change the y axis of a line chart.

    * ``linear``: unchanged.
    * ``log``: logarithmic. Losses can be zero or negative (IC loss, log-likelihood), which a
      log axis cannot show; then every curve is drawn as its distance above the lowest value
      (minus a small margin), so improvements near the minimum stay visible, and the axis
      title says so.
    * ``zoom``: fit the y range to the trace named ``focus`` (e.g. the validation loss), so a
      curve on a different scale (training loss) doesn't flatten it.
    """
    traces = [t for t in fig.data if getattr(t, "y", None) is not None and len(t.y)]
    if scale == "log" and traces:
        values = np.concatenate([np.asarray(t.y, dtype=float) for t in traces])
        values = values[np.isfinite(values)]
        if len(values) and values.min() <= 0:
            spread = float(values.max() - values.min()) or 1.0
            floor = float(values.min()) - 0.01 * spread
            for t in traces:
                t.y = np.asarray(t.y, dtype=float) - floor
            title = fig.layout.yaxis.title.text or "value"
            fig.update_yaxes(title_text=f"{title} − ({floor:.4g}), log")
        fig.update_yaxes(type="log")
    elif scale == "zoom":
        chosen = [t for t in traces if t.name == focus] or traces[-1:]
        if chosen:
            values = np.asarray(chosen[0].y, dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                low, high = float(values.min()), float(values.max())
                pad = 0.08 * (high - low or abs(high) or 1.0)
                fig.update_yaxes(range=[low - pad, high + pad])
    return fig


# --------------------------------------------------------------------- data page --
def candlestick(prices: pd.DataFrame, ticker: str) -> go.Figure:
    df = prices[prices["ticker"] == ticker].set_index("date")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"],
                                 close=df["close"], name=ticker,
                                 increasing_line_color=SERIES[0], decreasing_line_color=SERIES[7]), row=1, col=1)
    fig.add_trace(go.Bar(x=df.index, y=df["volume"], name="volume", marker_color=GREYS[2]), row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, showlegend=False)
    fig.update_yaxes(title_text="price", row=1, col=1)
    fig.update_yaxes(title_text="volume", row=2, col=1)
    return layout(fig, f"{ticker}: daily candles and volume", height=520)


def normalised_prices(close: pd.DataFrame, tickers: list[str]) -> go.Figure:
    first = close[tickers].apply(lambda s: s / s.dropna().iloc[0])
    fig = go.Figure()
    for i, ticker in enumerate(tickers):
        fig.add_trace(go.Scatter(x=first.index, y=first[ticker], name=ticker, mode="lines",
                                 line=dict(color=SERIES[i % len(SERIES)], width=2)))
    return layout(fig, "Growth of 1 unit invested", yaxis_title="value", unified=True)


def return_histogram(returns: pd.Series, title: str) -> go.Figure:
    returns = returns.dropna()
    fig = go.Figure(go.Histogram(x=returns, nbinsx=120, histnorm="probability density",
                                 name="actual", marker_color=SERIES[0], opacity=0.8))
    grid = np.linspace(returns.quantile(0.001), returns.quantile(0.999), 200)
    sigma, mu = returns.std(), returns.mean()
    normal = np.exp(-0.5 * ((grid - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    fig.add_trace(go.Scatter(x=grid, y=normal, name="normal distribution", line=dict(color=SERIES[7], width=2)))
    kurtosis = returns.kurt()
    return layout(fig, f"{title} (excess kurtosis {kurtosis:.1f}: fat tails)",
                   xaxis_title="daily return", yaxis_title="density", xaxis_tickformat=".1%")


def correlation_heatmap(matrix: pd.DataFrame, title: str, x_title: str = "", y_title: str = "",
                        zmax: float | None = None) -> go.Figure:
    zmax = zmax or float(np.nanmax(np.abs(matrix.values)))
    fig = go.Figure(go.Heatmap(z=matrix.values, x=matrix.columns, y=matrix.index, colorscale=DIVERGING,
                               zmin=-zmax, zmax=zmax, colorbar=dict(title="corr"),
                               hovertemplate="%{y} → %{x}: %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return layout(fig, title, height=600, xaxis_title=x_title, yaxis_title=y_title)


def bar(values: pd.Series, title: str, x_title: str = "", y_title: str = "", color: str = SERIES[0],
        horizontal: bool = False, signed: bool = False, fmt: str | None = None) -> go.Figure:
    colors = [SERIES[0] if v >= 0 else SERIES[7] for v in values.values] if signed else color
    if horizontal:
        trace = go.Bar(y=values.index.astype(str), x=values.values, orientation="h", marker_color=colors)
    else:
        trace = go.Bar(x=values.index.astype(str), y=values.values, marker_color=colors)
    fig = go.Figure(trace)
    fig.update_traces(marker_line_width=0)
    height = max(380, 22 * len(values)) if horizontal else 380
    fig = layout(fig, title, height=height, xaxis_title=x_title, yaxis_title=y_title)
    if fmt:
        (fig.update_xaxes if horizontal else fig.update_yaxes)(tickformat=fmt)
    return fig


# ----------------------------------------------------------------- training page --
def learning_curves(epochs: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure()
    for column, color, name in [("train_loss", SERIES[0], "train"), ("valid_loss", SERIES[1], "validation")]:
        if column in epochs:
            fig.add_trace(go.Scatter(x=epochs["epoch"], y=epochs[column], name=name, mode="lines+markers",
                                     line=dict(color=color, width=2), marker=dict(size=8)))
    if "best" in epochs and epochs["best"].any():
        best = epochs[epochs["best"] == True].iloc[-1]  # noqa: E712
        fig.add_vline(x=best["epoch"], line_dash="dot", line_color=GREYS[1],
                      annotation_text="kept weights", annotation_position="top")
    return layout(fig, f"{model}: loss per epoch", xaxis_title="epoch (boosting round for LightGBM)",
                   yaxis_title="loss", unified=True)


def step_losses(steps: pd.DataFrame, model: str, column: str = "loss") -> go.Figure:
    smooth = steps[column].rolling(20, min_periods=1).mean()
    fig = go.Figure([
        go.Scatter(x=steps["step"], y=steps[column], name="per batch", mode="lines",
                   line=dict(color=SEQUENTIAL[1], width=1)),
        go.Scatter(x=steps["step"], y=smooth, name="moving average (20)", mode="lines",
                   line=dict(color=SEQUENTIAL[5], width=2)),
    ])
    label = "training loss" if column == "loss" else "gradient norm (before clipping)"
    return layout(fig, f"{model}: {label} per batch", xaxis_title="step", yaxis_title=label, unified=True)


# ------------------------------------------------------------------ results page --
def ic_leaderboard(board: pd.DataFrame, daily: dict[str, pd.DataFrame]) -> go.Figure:
    """Mean rank IC per model with a 95% confidence interval."""
    rows = []
    for model, ic in daily.items():
        values = ic["rank_ic"].dropna()
        rows.append((model, values.mean(), 1.96 * values.std() / np.sqrt(max(len(values), 1))))
    rows.sort(key=lambda r: r[1])
    fig = go.Figure(go.Bar(
        y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h",
        error_x=dict(type="data", array=[r[2] for r in rows], color=GREYS[0], thickness=1.5),
        marker_color=[model_color(r[0]) for r in rows], marker_line_width=0,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    return layout(fig, "Mean daily rank IC ± 95% confidence interval",
                   height=max(380, 34 * len(rows)), xaxis_title="rank IC")


def cumulative_returns(backtests: dict[str, pd.DataFrame], column: str, title: str,
                       include_market: bool = False) -> go.Figure:
    series = {m: (1 + bt[column]).cumprod() - 1 for m, bt in backtests.items()}
    if include_market and backtests:
        first = next(iter(backtests.values()))
        series["market"] = (1 + first["market"]).cumprod() - 1
    return lines(series, title, "cumulative return", percent=True)


def drawdowns(backtests: dict[str, pd.DataFrame], column: str) -> go.Figure:
    series = {}
    for model, bt in backtests.items():
        wealth = (1 + bt[column]).cumprod()
        series[model] = wealth / wealth.cummax() - 1
    return lines(series, "Drawdown: loss from the previous peak", "drawdown", percent=True)


def rolling_metric(frames: dict[str, pd.Series], window: int, title: str, y_title: str) -> go.Figure:
    return lines({m: s.rolling(window, min_periods=window // 2).mean() for m, s in frames.items()},
                 title, y_title)


def ic_distributions(daily: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for model, ic in daily.items():
        fig.add_trace(go.Box(y=ic["rank_ic"], name=model, marker_color=model_color(model),
                             boxmean=True, boxpoints=False))
    fig.add_hline(y=0, line_color=GREYS[1])
    return layout(fig, "Distribution of daily rank IC (dashed line in box = mean)",
                   yaxis_title="daily rank IC", showlegend=False)


def monthly_heatmap(ic: pd.Series, model: str) -> go.Figure:
    monthly = ic.groupby([ic.index.year, ic.index.month]).mean().unstack()
    monthly.columns = [pd.Timestamp(2000, m, 1).strftime("%b") for m in monthly.columns]
    zmax = float(np.nanmax(np.abs(monthly.values))) or 1.0
    fig = go.Figure(go.Heatmap(z=monthly.values, x=monthly.columns, y=monthly.index.astype(str),
                               colorscale=DIVERGING, zmin=-zmax, zmax=zmax, colorbar=dict(title="rank IC"),
                               hovertemplate="%{y} %{x}: %{z:.3f}<extra></extra>"))
    fig.update_yaxes(type="category")
    return layout(fig, f"{model}: mean rank IC per month (red = worked, blue = failed)",
                   height=max(260, 60 * len(monthly)))


def quantile_bars(quantiles: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for model, q in quantiles.items():
        means = q.mean() * 1e4
        fig.add_trace(go.Bar(x=means.index, y=means.values, name=model, marker_color=model_color(model),
                             marker_line_width=0))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    return layout(fig, "Next-day return by score quantile (Q1 = lowest scores)", yaxis_title="basis points per day")


def quantile_wealth(quantiles: pd.DataFrame, model: str) -> go.Figure:
    wealth = (1 + quantiles.fillna(0)).cumprod() - 1
    ramp = [SEQUENTIAL[i] for i in np.linspace(1, len(SEQUENTIAL) - 1, len(wealth.columns)).astype(int)]
    fig = go.Figure()
    for column, color in zip(wealth.columns, ramp):
        fig.add_trace(go.Scatter(x=wealth.index, y=wealth[column], name=column, mode="lines",
                                 line=dict(color=color, width=2)))
    return layout(fig, f"{model}: cumulative return of each score quantile (no costs)",
                   yaxis_title="cumulative return", yaxis_tickformat=".0%", unified=True)


def gross_vs_net(backtest: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure()
    for column, color, name in [("long_short_gross", SERIES[0], "before costs"),
                                ("long_short_net", SERIES[1], "after costs"),
                                ("long_only_net", SERIES[2], "long-only top stocks, after costs"),
                                ("market", GREYS[0], "equal-weight market")]:
        fig.add_trace(go.Scatter(x=backtest.index, y=(1 + backtest[column]).cumprod() - 1, name=name,
                                 mode="lines", line=dict(color=color, width=2)))
    return layout(fig, f"{model}: what transaction costs do to the strategy",
                   yaxis_title="cumulative return", yaxis_tickformat=".0%", unified=True)


def score_scatter(predictions: pd.DataFrame, model: str, sample: int = 4000) -> go.Figure:
    df = predictions.sample(min(sample, len(predictions)), random_state=0)
    fig = px.scatter(df, x="score", y="label", opacity=0.35, hover_data=["date", "ticker"])
    fig.update_traces(marker=dict(size=8, color=model_color(model)))
    # Binned means show the relationship better than the noisy cloud.
    bins = pd.qcut(predictions["score"], 20, duplicates="drop")
    binned = predictions.groupby(bins, observed=True).agg(score=("score", "mean"), label=("label", "mean"))
    fig.add_trace(go.Scatter(x=binned["score"], y=binned["label"], name="average per score bin",
                             mode="lines+markers", line=dict(color=GREYS[0], width=2), marker=dict(size=8)))
    return layout(fig, f"{model}: score vs realised next-day return", xaxis_title="model score",
                   yaxis_title="next-day return", yaxis_tickformat=".1%", height=450)


def valid_vs_test(board_valid: pd.DataFrame, board_test: pd.DataFrame) -> go.Figure:
    merged = board_valid[["Model", "Rank IC"]].merge(board_test[["Model", "Rank IC"]], on="Model",
                                                      suffixes=(" (validation)", " (test)"))
    fig = go.Figure(go.Scatter(
        x=merged["Rank IC (validation)"], y=merged["Rank IC (test)"], mode="markers+text",
        text=merged["Model"], textposition="top center",
        marker=dict(size=12, color=[model_color(m) for m in merged["Model"]],
                    line=dict(color="white", width=2)),
    ))
    low = float(min(merged.iloc[:, 1:].min().min(), 0))
    high = float(max(merged.iloc[:, 1:].max().max(), 0.01))
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="test = validation",
                             line=dict(color=GREYS[2], dash="dot")))
    return layout(fig, "Validation vs test rank IC (below the diagonal = over-fitted)", xaxis_title="validation rank IC",
                   yaxis_title="test rank IC", showlegend=False, height=450)


# ------------------------------------------------------------------ insight page --
def attention_heatmap(matrix: np.ndarray, tickers: list[str], title: str,
                      truth: dict[str, list[str]] | None = None) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=matrix, x=tickers, y=tickers, colorscale=[[i / 6, c] for i, c in enumerate(SEQUENTIAL)],
        colorbar=dict(title="weight"),
        hovertemplate="%{y} looks at %{x}: %{z:.3f}<extra></extra>",
    ))
    if truth:  # mark the planted leader -> follower links of the synthetic market
        xs, ys = [], []
        shown = set(tickers)  # only links between stocks that are in the heatmap
        for leader, followers in truth.items():
            visible = [f for f in followers if f in shown] if leader in shown else []
            xs += [leader] * len(visible)
            ys += visible
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="true leader → follower link",
                                 marker=dict(symbol="circle-open", size=10, color=SERIES[1],
                                             line=dict(width=2))))
    fig.update_yaxes(autorange="reversed", title="target stock (query)")
    fig.update_xaxes(title="stock it looks at (key)")
    return layout(fig, title, height=680)


def temporal_weights(weights: np.ndarray, model: str) -> go.Figure:
    lags = [f"t-{len(weights) - 1 - i}" if i < len(weights) - 1 else "t" for i in range(len(weights))]
    fig = go.Figure(go.Bar(x=lags, y=weights, marker_color=SERIES[0], marker_line_width=0))
    fig.add_hline(y=1 / len(weights), line_dash="dot", line_color=GREYS[1], annotation_text="uniform")
    return layout(fig, f"{model}: average attention over the lookback days", xaxis_title="day in window",
                   yaxis_title="weight")


# ------------------------------------------------------------- distributions page --
def calibration_curve(coverage: dict[str, pd.DataFrame]) -> go.Figure:
    """Observed vs promised share of outcomes inside the central intervals."""
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfectly calibrated",
                               line=dict(color=GREYS[2], width=1, dash="dash"), hoverinfo="skip"))
    for model, table in coverage.items():
        fig.add_trace(go.Scatter(x=table["nominal"], y=table["observed"], name=model, mode="lines+markers",
                                 line=_line_style(model), marker=dict(size=8),
                                 hovertemplate=model + ": %{x:.0%} interval holds %{y:.1%}<extra></extra>"))
    return layout(fig, "Calibration: share of outcomes inside the predicted interval",
                  xaxis_title="interval size (promised share)", yaxis_title="observed share",
                  xaxis_tickformat=".0%", yaxis_tickformat=".0%")


def pit_histograms(pits: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for model, table in pits.items():
        fig.add_trace(go.Scatter(x=table["bin"], y=table["density"], name=model, mode="lines",
                                 line={**_line_style(model), "shape": "hvh"},
                                 hovertemplate=model + " %{x:.2f}: %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=GREYS[2], dash="dash", width=1),
                  annotation_text="calibrated", annotation_position="top left")
    return layout(fig, "PIT histogram (flat = calibrated; U = too narrow; hump = too wide)",
                  xaxis_title="forecast probability of a return at or below the actual one",
                  yaxis_title="density")


def volatility_over_time(daily: dict[str, pd.DataFrame], window: int = 20) -> go.Figure:
    """Average predicted standard deviation per model vs the realised spread of returns."""
    fig = go.Figure()
    first = next(iter(daily.values()))
    realised = first.set_index("date")["realised_std"].rolling(window, min_periods=1).mean()
    fig.add_trace(go.Scatter(x=realised.index, y=realised.values, name="realised", mode="lines",
                             line=dict(color="#191919", width=2)))
    for model, table in daily.items():
        series = table.set_index("date")["pred_std"].rolling(window, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name=model, mode="lines", line=_line_style(model)))
    return layout(fig, f"Predicted vs realised daily volatility (average over stocks, {window}-day mean)",
                  yaxis_title="daily standard deviation", yaxis_tickformat=".1%", unified=True)


def var_exceedances(daily: dict[str, pd.DataFrame], level: str = "var5", window: int = 60) -> go.Figure:
    target = 0.05 if level == "var5" else 0.01
    fig = go.Figure()
    for model, table in daily.items():
        series = table.set_index("date")[f"{level}_exceed"].rolling(window, min_periods=10).mean()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name=model, mode="lines", line=_line_style(model)))
    fig.add_hline(y=target, line=dict(color=GREYS[2], dash="dash", width=1),
                  annotation_text=f"target {target:.0%}", annotation_position="top left")
    return layout(fig, f"How often returns fell below the predicted {target:.0%} worst case ({window}-day average)",
                  yaxis_title="share of stock-days", yaxis_tickformat=".0%", unified=True)


def fan_chart(frame: pd.DataFrame, ticker: str, model: str) -> go.Figure:
    """One stock: predicted 50% and 90% ranges with the returns that happened."""
    from scipy import stats

    f = frame[frame["ticker"] == ticker].sort_values("date")
    df = f["df"].astype(float).to_numpy()

    def quantile(q: float) -> np.ndarray:
        normal = stats.norm.ppf(q) * np.ones(len(f))
        t = stats.t.ppf(q, np.where(np.isfinite(df), df, 1e6))
        return f["loc"].to_numpy() + f["scale"].to_numpy() * np.where(np.isfinite(df), t, normal)

    fig = go.Figure()
    for low, high, alpha, label in [(0.05, 0.95, 0.15, "90% range"), (0.25, 0.75, 0.3, "50% range")]:
        fig.add_trace(go.Scatter(x=f["date"], y=quantile(high), mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f["date"], y=quantile(low), mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=f"rgba(37,125,224,{alpha})", name=label, hoverinfo="skip"))
    outside = (f["label"] < quantile(0.05)) | (f["label"] > quantile(0.95))
    fig.add_trace(go.Scatter(x=f["date"][~outside], y=f["label"][~outside], mode="markers", name="actual return",
                             marker=dict(color=GREYS[0], size=4), hovertemplate="%{x|%Y-%m-%d}: %{y:.2%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=f["date"][outside], y=f["label"][outside], mode="markers",
                             name=f"outside the 90% range ({outside.mean():.0%} of days)",
                             marker=dict(color=SERIES[7], size=6), hovertemplate="%{x|%Y-%m-%d}: %{y:.2%}<extra></extra>"))
    return layout(fig, f"{model}: forecast ranges for {ticker} and what happened", height=440,
                  yaxis_title="next-day return", yaxis_tickformat=".1%")


# ------------------------------------------------------------------- portfolio page --
def wealth(daily: pd.DataFrame, strategies: list[str], column: str = "net") -> go.Figure:
    fig = go.Figure()
    for name in strategies:
        curve = (1 + daily.set_index("date")[f"{name}_{column}"]).cumprod()
        fig.add_trace(go.Scatter(x=curve.index, y=curve.values, name=name, mode="lines", line=_line_style(name)))
    return layout(fig, f"Growth of 1 ({'after' if column == 'net' else 'before'} trading costs)",
                  yaxis_title="value", unified=True)


def portfolio_drawdowns(daily: pd.DataFrame, strategies: list[str]) -> go.Figure:
    fig = go.Figure()
    for name in strategies:
        curve = (1 + daily.set_index("date")[f"{name}_net"]).cumprod()
        drawdown = curve / curve.cummax() - 1
        fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values, name=name, mode="lines", line=_line_style(name)))
    return layout(fig, "Drawdown: loss from the previous peak", yaxis_title="drawdown",
                  yaxis_tickformat=".0%", unified=True)


def predicted_vs_realised_risk(daily: pd.DataFrame, strategies: list[str] | None = None,
                               window: int = 60) -> go.Figure:
    """Realised volatility (solid) and the risk model's forecast (dotted), one colour per portfolio.

    ``daily`` needs ``<name>_net`` and ``<name>_ex_ante_vol`` (older backtests: ``ex_ante_vol``
    for ``optimised``).
    """
    d = daily.set_index("date")
    strategies = strategies or ["optimised"]
    fig = go.Figure()
    for name in strategies:
        column = f"{name}_ex_ante_vol" if f"{name}_ex_ante_vol" in d else "ex_ante_vol"
        if f"{name}_net" not in d or column not in d:
            continue
        color = model_color(name)
        realised = d[f"{name}_net"].rolling(window, min_periods=20).std() * np.sqrt(252)
        predicted = (d[column] * np.sqrt(252)).rolling(window, min_periods=1).mean()
        one = len(strategies) == 1
        fig.add_trace(go.Scatter(x=realised.index, y=realised.values, mode="lines", legendgroup=name,
                                 name=f"realised ({window}-day)" if one else f"{name} realised",
                                 line=dict(color="#191919" if one else color, width=2)))
        fig.add_trace(go.Scatter(x=predicted.index, y=predicted.values, mode="lines", legendgroup=name,
                                 name="predicted by the risk model" if one else f"{name} predicted",
                                 line=dict(color=SERIES[0] if one else color, width=2, dash="dot")))
    return layout(fig, "Does the risk model get the volatility right? (annualised; dotted = predicted)",
                  yaxis_title="volatility", yaxis_tickformat=".0%", unified=True)


def portfolio_series(daily: pd.DataFrame, strategies: list[str], what: str, title: str, y_title: str,
                     fmt: str | None = None, bars: bool = False) -> go.Figure:
    """One line (or group of bars) per portfolio of column ``<name>_<what>``."""
    d = daily.set_index("date")
    fig = go.Figure()
    for name in strategies:
        if f"{name}_{what}" not in d:
            continue
        s = d[f"{name}_{what}"]
        if bars:
            s = s[s != 0]
            fig.add_trace(go.Bar(x=s.index, y=s.values, name=name, marker_color=model_color(name),
                                 marker_line_width=0))
        else:
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines", line=_line_style(name)))
    fig = layout(fig, title, yaxis_title=y_title, unified=True, yaxis_tickformat=fmt)
    if bars:
        fig.update_layout(barmode="group", bargap=0.15)
    return fig


def holdings_bar(weights: pd.Series, title: str) -> go.Figure:
    weights = weights.sort_values()
    colors = [SERIES[0] if w > 0 else SERIES[7] for w in weights]
    fig = go.Figure(go.Bar(x=weights.values, y=weights.index, orientation="h", marker_color=colors,
                           hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    return layout(fig, title, height=max(300, 18 * len(weights)), xaxis_tickformat=".1%")


# ------------------------------------------------------------------- optimiser page --
CHOICE_COLORS = {"do nothing": GREYS[2], "keep holdings, invest new cash": GREYS[0],
                 "rebalance (cost-aware)": SERIES[0], "invest": SERIES[0],
                 "full switch to ideal": SERIES[1], "ideal ignoring costs": SERIES[1]}


def profit_distributions(pnl: dict[str, np.ndarray], horizon: int) -> go.Figure:
    """Simulated profit or loss of each choice over the holding period (after costs)."""
    fig = go.Figure()
    values = np.concatenate(list(pnl.values()))
    low, high = np.quantile(values, [0.002, 0.998])
    for name, outcome in pnl.items():
        color = CHOICE_COLORS.get(name, SERIES[2])
        fig.add_trace(go.Histogram(x=np.clip(outcome, low, high), name=name, histnorm="probability",
                                   nbinsx=60, marker_color=color, opacity=0.45,
                                   hovertemplate="%{x:,.0f}: %{y:.1%}<extra>" + name + "</extra>"))
        var = np.quantile(outcome, 0.05)
        fig.add_vline(x=var, line=dict(color=color, width=1, dash="dot"))
    fig.add_vline(x=0, line=dict(color="#191919", width=1))
    fig.update_layout(barmode="overlay")
    return layout(fig, f"Simulated profit / loss after costs over {horizon} days (dotted: worst 5%)",
                  xaxis_title="profit (money)", yaxis_title="share of outcomes", yaxis_tickformat=".0%")


def weights_comparison(trades: pd.DataFrame, limit: int = 30) -> go.Figure:
    """Current, recommended and ideal weight per stock."""
    rows = trades.head(limit).iloc[::-1]
    fig = go.Figure()
    for column, name, color in [("current_weight", "current", GREYS[1]), ("target_weight", "recommended", SERIES[0]),
                                ("ideal_weight", "ideal (no costs)", SERIES[1])]:
        fig.add_trace(go.Bar(y=rows["ticker"], x=rows[column], name=name, orientation="h", marker_color=color,
                             hovertemplate="%{y}: %{x:.1%}<extra>" + name + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    return layout(fig, "Weights: current, recommended and ideal", height=max(320, 26 * len(rows)),
                  xaxis_tickformat=".0%")


def efficient_frontier(points: pd.DataFrame, choices: pd.DataFrame, risk: str) -> go.Figure:
    """Best expected return for each risk limit (without costs), and where each choice lies."""
    label = {"volatility": "volatility over the holding period", "cvar_5": "average loss in the worst 5%"}[risk]
    fig = go.Figure(go.Scatter(x=points[risk], y=points["expected_return"], mode="lines+markers", name="frontier",
                               line=dict(color=GREYS[1], width=2), marker=dict(size=8)))
    for _, row in choices.iterrows():
        fig.add_trace(go.Scatter(x=[row[risk]], y=[row["expected_return"]], mode="markers", name=row["choice"],
                                 marker=dict(size=12, color=CHOICE_COLORS.get(row["choice"], SERIES[2]),
                                             line=dict(color="white", width=2))))
    return layout(fig, "Efficient frontier: more risk, more expected return", xaxis_title=label,
                  yaxis_title="expected return (after costs for the choices)", xaxis_tickformat=".1%",
                  yaxis_tickformat=".2%")


# ------------------------------------------------------------------ profit outlook --
PROFIT, LOSS = "#2370cd", "#b42324"          # the diverging poles: gain blue, loss red


def _density(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian kernel density (Silverman's bandwidth), evaluated on ``grid``."""
    values = values[np.isfinite(values)]
    sd = values.std()
    iqr = np.subtract(*np.quantile(values, [0.75, 0.25]))
    bandwidth = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * len(values) ** -0.2 or 1.0
    z = (grid[:, None] - values[None, :]) / bandwidth
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (len(values) * bandwidth * np.sqrt(2 * np.pi))


def profit_density(outcomes: dict[str, np.ndarray], label: str) -> go.Figure:
    """Distribution of the profit after ``label``: the first portfolio filled (blue = profit,
    red = loss), the others as lines in their own colour."""
    every = np.concatenate(list(outcomes.values()))
    low, high = np.quantile(every, [0.002, 0.998])
    pad = 0.05 * (high - low)
    grid = np.linspace(low - pad, high + pad, 400)
    fig = go.Figure()
    for i, (name, pnl) in enumerate(outcomes.items()):
        y = _density(pnl, grid)
        chance = float(np.mean(pnl > 0))
        if i == 0:
            for mask, color, part in ((grid <= 0, LOSS, "loss"), (grid >= 0, PROFIT, "profit")):
                if mask.any():
                    fig.add_trace(go.Scatter(x=grid[mask], y=y[mask], fill="tozeroy", mode="lines",
                                             line=dict(color=color, width=2), opacity=0.9,
                                             name=f"{name}: {part} ({chance if part == 'profit' else 1 - chance:.0%})",
                                             hovertemplate="%{x:,.0f}<extra></extra>"))
            median = float(np.median(pnl))
            fig.add_vline(x=median, line=dict(color="#191919", width=1, dash="dot"),
                          annotation_text=f"median {median:+,.0f}", annotation_position="top right")
        else:
            fig.add_trace(go.Scatter(x=grid, y=y, mode="lines", name=f"{name} (profit {chance:.0%})",
                                     line=dict(color=CHOICE_COLORS.get(name, GREYS[0]), width=2, dash="dash"),
                                     hovertemplate="%{x:,.0f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=GREYS[0], width=1))
    fig = layout(fig, f"Profit or loss after {label} (in money, after costs)", xaxis_title="profit",
                 yaxis_title="likelihood")
    fig.update_yaxes(showticklabels=False)
    fig.update_xaxes(tickformat=",.0f")
    return fig


def profit_fan(day: np.ndarray, pnl: np.ndarray, name: str) -> go.Figure:
    """Range of the profit over time: median, middle 50% and 90% of the simulated outcomes."""
    q = np.quantile(pnl, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    fig = go.Figure()
    for lo, hi, alpha, label in ((0, 4, 0.15, "90% of outcomes"), (1, 3, 0.3, "middle 50%")):
        fig.add_trace(go.Scatter(x=day, y=q[hi], mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=day, y=q[lo], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=f"rgba(35,112,205,{alpha})", name=label, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=day, y=q[2], mode="lines", name="median", line=dict(color=PROFIT, width=2),
                             hovertemplate="day %{x}: %{y:+,.0f}<extra>median</extra>"))
    fig.add_trace(go.Scatter(x=day, y=q[0], mode="lines", name="5% worst case", line=dict(color=LOSS, width=1.5,
                                                                                          dash="dot"),
                             hovertemplate="day %{x}: %{y:+,.0f}<extra>5% worst</extra>"))
    fig.add_hline(y=0, line=dict(color=GREYS[0], width=1))
    fig = layout(fig, f"{name}: range of the profit day by day", xaxis_title="trading days from now",
                 yaxis_title="profit", unified=True)
    fig.update_yaxes(tickformat=",.0f")
    return fig


def profit_chance(day: np.ndarray, pnl: dict[str, np.ndarray]) -> go.Figure:
    """Chance of being in profit after each day, per portfolio."""
    fig = go.Figure()
    for i, (name, values) in enumerate(pnl.items()):
        fig.add_trace(go.Scatter(x=day, y=(values > 0).mean(axis=0), mode="lines", name=name,
                                 line=dict(color="#191919" if i == 0 else CHOICE_COLORS.get(name, GREYS[0]),
                                           width=2, dash="solid" if i == 0 else "dash"),
                                 hovertemplate="day %{x}: %{y:.0%}<extra>" + name + "</extra>"))
    fig.add_hline(y=0.5, line=dict(color=GREYS[2], width=1, dash="dot"), annotation_text="coin flip",
                  annotation_position="bottom right")
    fig = layout(fig, "Chance of being in profit, day by day", xaxis_title="trading days from now",
                 yaxis_title="chance of profit", unified=True, yaxis_tickformat=".0%")
    fig.update_yaxes(range=[0, 1])
    return fig


def fold_ic(folds: pd.DataFrame) -> go.Figure:
    """Rank IC of every model in every walk-forward test period (grouped bars)."""
    fig = go.Figure()
    labels = folds.drop_duplicates("fold").set_index("fold").apply(
        lambda r: f"{r['test_start'][:7]} → {r['test_end'][:7]}", axis=1)
    for model, part in folds.groupby("model", sort=False):
        fig.add_trace(go.Bar(x=[labels[f] for f in part["fold"]], y=part["rank_ic"], name=model,
                             marker_color=model_color(model), marker_line_width=0,
                             customdata=part["rank_ic_tstat"],
                             hovertemplate="%{x}: %{y:+.4f} (t %{customdata:.1f})<extra>" + model + "</extra>"))
    fig.add_hline(y=0, line=dict(color=GREYS[0], width=1))
    fig = layout(fig, "Rank IC per walk-forward test period", xaxis_title="test period", yaxis_title="rank IC")
    fig.update_layout(barmode="group", bargap=0.2)
    return fig


def calibration_reliability(calibration: pd.DataFrame, names: list[str], bins: int = 5) -> go.Figure:
    """Predicted chance of profit (in equal-count groups) vs how often there was a profit."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfectly calibrated",
                             line=dict(color=GREYS[2], width=1, dash="dot"), hoverinfo="skip"))
    for name in names:
        part = calibration[calibration["portfolio"] == name]
        if part.empty:
            continue
        # equal-count groups: forecasts cluster near 50%, fixed bins would put them all in one
        groups = part.groupby(pd.qcut(part["p_profit"].rank(method="first"), min(bins, len(part)), labels=False))
        table = groups.agg(predicted=("p_profit", "mean"), actual=("profit", "mean"), n=("profit", "size"))
        fig.add_trace(go.Scatter(x=table["predicted"], y=table["actual"], mode="lines+markers", name=name,
                                 line=dict(color=model_color(name), width=2),
                                 marker=dict(size=np.clip(6 + 2 * np.sqrt(table["n"]), 8, 22),
                                             line=dict(color="white", width=2)),
                                 customdata=table["n"],
                                 hovertemplate="predicted %{x:.0%} → profit %{y:.0%} of the time "
                                               "(%{customdata} decisions)<extra>" + name + "</extra>"))
    fig = layout(fig, "Predicted chance of profit vs how often it happened", xaxis_title="predicted chance",
                 yaxis_title="share with a profit", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])
    return fig


def calibration_pit(calibration: pd.DataFrame, names: list[str], bins: int = 10) -> go.Figure:
    """Where each outcome fell among the predicted ones (PIT): flat = right spread and centre."""
    fig = go.Figure()
    for name in names:
        part = calibration[calibration["portfolio"] == name]
        if part.empty:
            continue
        counts, edges = np.histogram(part["pit"], bins=bins, range=(0, 1))
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts / max(len(part), 1),
                             name=name, marker_color=model_color(name), marker_line_width=0,
                             hovertemplate="%{x:.0%}: %{y:.0%} of the outcomes<extra>" + name + "</extra>"))
    fig.add_hline(y=1 / bins, line=dict(color=GREYS[0], width=1, dash="dot"), annotation_text="ideal",
                  annotation_position="top right")
    fig = layout(fig, "Where the outcome fell in the predicted range (flat = honest)",
                 xaxis_title="← worse than predicted · percentile of the forecast · better than predicted →",
                 yaxis_title="share of decisions", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    fig.update_layout(barmode="group", bargap=0.1)
    return fig
