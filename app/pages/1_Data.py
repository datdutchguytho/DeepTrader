"""Step 1: get price data. Download it, upload a CSV, or generate a synthetic market; then explore it.

Datasets are saved under data/datasets/<name>/ and picked by name on the Train page,
so the slow part (downloading) happens once, not at every training run.
"""

import json
import time
from dataclasses import fields
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import _paths  # noqa: F401  (finds the stockml package; see app/_paths.py)

from stockml import jobs
from stockml.config import SyntheticConfig
from stockml.dashboard import charts
from stockml.dashboard.ui import page_setup, show
from stockml.data import benchmarks, datasets
from stockml.data import features as feat
from stockml.data.universe import UNIVERSES

page_setup("Data", "🗂️", "Step 1 of 3: create a dataset once, then train on it as often as you like.")

# Downloads made with earlier versions (data/cache/) become datasets automatically.
datasets.import_old_downloads()

tab_list, tab_stooq, tab_download, tab_upload, tab_synthetic, tab_bench, tab_explore = st.tabs(
    ["📋 Your datasets", "📦 Import Stooq zip", "⬇️ Download from Yahoo", "📤 Upload CSV", "🧪 Generate synthetic",
     "📏 Benchmarks", "🔍 Explore a dataset"]
)


# ------------------------------------------------------------------ the list --
@st.fragment(run_every=2)
def dataset_list() -> None:
    table = datasets.list_datasets()
    if table.empty:
        st.info("No datasets yet. Download real prices, upload a CSV or generate a synthetic market "
                "using the tabs above.")
        return
    # missing values (e.g. a failed download) as empty text; all text keeps Streamlit's table converter happy
    table[["tickers", "days"]] = table[["tickers", "days"]].astype("Int64")  # 150, not 150.0
    st.dataframe(table.astype(object).where(table.notna(), "").astype(str), hide_index=True, width="stretch")
    for name in table[table["status"] == "ready"]["name"]:
        meta = datasets._read_json(datasets.dataset_dir(name) / "meta.json")
        if meta.get("source") == "stooq" and meta.get("top") and meta.get("n_tickers", 0) < meta["top"]:
            reasons = ", ".join(f"{reason}: {count}" for reason, count in meta.get("removed", {}).items() if count)
            st.caption(f"ℹ️ **{name}**: {meta['n_tickers']} of the {meta['top']} requested stocks. Only "
                       f"{meta.get('candidates', '?')} stocks in the zip qualify"
                       + (f" (removed: {reasons})" if reasons else "")
                       + ". Stooq only has companies that are still listed, and each must trade from the start "
                         "date on: a later start date or a lower minimum price gives more.")
    for name in table[table["status"] == "downloading"]["name"]:
        show_download_progress(name)
    for name in table[~table["status"].isin(["ready", "downloading"])]["name"]:
        folder = datasets.dataset_dir(name)
        with st.expander(f"❌ {name}: failed — log"):
            st.code(jobs.tail(folder / "download.log", 15) or "(no log)", language=None)
            st.caption("No data usually means no internet connection, a typo in a ticker, or Yahoo "
                       "temporarily blocking requests (try again in a few minutes).")
            if st.button("Delete", key=f"delete_{name}"):
                datasets.delete_dataset(name)
                st.rerun()


def show_download_progress(name: str) -> None:
    folder = datasets.dataset_dir(name)
    progress = datasets._read_json(folder / "progress.json")
    job = datasets._read_json(folder / "job.json")
    alive = jobs.is_alive(job.get("pid"))
    done, total = progress.get("done", 0), max(progress.get("total", 1), 1)
    st.progress(done / total, text=f"Building **{name}**: {done}/{total}"
                + ("" if alive else " — the download process stopped; see the log below"))
    st.code(jobs.tail(folder / "download.log", 12) or "starting ...", language=None)


with tab_list:
    st.markdown("A **dataset** is a table of daily prices (open, high, low, close, volume) for a set of "
                "stocks. Pick one on the **Train** page.")
    dataset_list()
    names = datasets.list_datasets()["name"].tolist() if datasets.DATASETS_DIR.exists() else []
    if names:
        with st.expander("Delete a dataset"):
            doomed = st.selectbox("Dataset to delete", names, key="delete_choice")
            if st.button("Delete permanently", key="delete_any"):
                datasets.delete_dataset(doomed)
                st.rerun()


# ----------------------------------------------------------------- stooq --
@st.cache_data(show_spinner="Reading the zip's folder list ...")
def zip_categories(path: str, mtime: float) -> dict[str, int]:
    return datasets.stooq_categories(path)


with tab_stooq:
    st.markdown("Stooq's free bulk files (stooq.com → *Historical data* → *Database*, e.g. `d_us_txt.zip`) hold "
                "daily prices for thousands of US stocks and ETFs. This picks the **most traded stocks**: "
                "ranked by median daily dollar volume over the first year of the period you choose, among "
                "stocks above a minimum price. Using only that first year avoids picking stocks with hindsight. "
                "Takes a few minutes; it runs in the background.")
    zip_path = st.text_input("Path to the zip on this computer", "~/Downloads/d_us_txt.zip",
                             help="The dashboard runs on your computer, so it can read the file where it is. "
                                  "No upload needed (the zip is too big for the browser anyway).")
    resolved = Path(zip_path).expanduser()
    if not resolved.is_file():
        st.warning(f"No file at `{resolved}`.")
    else:
        try:
            found = zip_categories(str(resolved), resolved.stat().st_mtime)
        except Exception as error:
            st.error(f"Could not read the zip: {error}")
            found = {}
        if found:
            st.caption("Folders in the zip: " + ", ".join(f"{k} ({v})" for k, v in found.items()))
            with st.form("stooq"):
                stock_folders = [c for c in found if c in datasets.STOOQ_STOCK_FOLDERS] or list(found)[:1]
                chosen_folders = st.multiselect("Folders", list(found), default=stock_folders,
                                                help="'stocks' folders hold companies; 'etfs' hold funds. "
                                                     "Mixing them is usually not what you want.")
                c1, c2, c3, c4 = st.columns(4)
                top = c1.number_input("Number of stocks", 10, 5000, 1000, step=100,
                                      help="Memory and training time grow with this. 1000 works on a laptop "
                                           "for LightGBM, GRU and cross_attention; MASTER needs batch size 2.")
                start = c2.date_input("From", date(2005, 1, 1), min_value=date(1970, 1, 1))
                end = c3.date_input("Until", date.today())
                min_price = c4.number_input("Minimum price ($)", 0.0, 100.0, 5.0,
                                            help="Penny stocks behave differently and are hard to trade.")
                name = st.text_input("Dataset name", "", placeholder="empty = us_top<number of stocks>")
                submitted = st.form_submit_button("Import", type="primary")
            if submitted:
                name = name.strip() or f"us_top{top}"
                folder = datasets.dataset_dir(name)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "progress.json").write_text(json.dumps({"state": "downloading", "done": 0, "total": 1,
                                                                          "source": "stooq"}), encoding="utf-8")
                pid = jobs.launch(["-m", "stockml.data.datasets", "stooq", "--name", name, "--zip", str(resolved),
                                   "--top", str(top), "--start", str(start), "--end", str(end),
                                   "--min-price", str(min_price), "--categories", *chosen_folders],
                                  folder / "download.log")
                (folder / "job.json").write_text(json.dumps({"pid": pid}), encoding="utf-8")
                st.success(f"Import of **{name}** started. Progress is shown on the **Your datasets** tab.")
    st.caption("From a terminal: `python -m stockml.data.datasets stooq --name us_top1000 "
               "--zip ~/Downloads/d_us_txt.zip --top 1000 --start 2005-01-01`")


# -------------------------------------------------------------- download --
with tab_download:
    st.markdown("Daily prices from **Yahoo Finance** (free, via the `yfinance` package), adjusted for "
                "splits and dividends. 50 stocks over 15 years take about a minute. "
                "Note: today's index members are used for the whole history, which flatters returns a "
                "little (survivorship bias, see `docs/data.md`).")
    with st.form("download"):
        preset = st.selectbox("Stocks", [*UNIVERSES, "my own list"],
                              format_func=lambda u: {"us_large_cap_50": "50 large US stocks (us_large_cap_50)",
                                                     "dow_30": "Dow Jones 30 (dow_30)",
                                                     "us_sector_etfs": "11 US sector ETFs (us_sector_etfs)"}
                              .get(u, u))
        own = st.text_input("My own list (used when 'my own list' is chosen above)",
                            placeholder="AAPL MSFT NVDA AMZN GOOGL META")
        c1, c2, c3 = st.columns(3)
        start = c1.date_input("From", date(2010, 1, 1), min_value=date(1990, 1, 1))
        end = c2.date_input("Until", date.today())
        name = c3.text_input("Dataset name", preset if preset != "my own list" else "my_stocks")
        submitted = st.form_submit_button("Download", type="primary")
    if submitted:
        tickers = own.replace(",", " ").upper().split() if preset == "my own list" else list(UNIVERSES[preset])
        try:
            folder = datasets.dataset_dir(name)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        if not tickers:
            st.error("Enter at least one ticker.")
        else:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "progress.json").write_text(json.dumps({"state": "downloading", "done": 0,
                                                              "total": len(tickers), "source": "yahoo"}), encoding="utf-8")
            pid = jobs.launch(["-m", "stockml.data.datasets", "download", "--name", name,
                               "--start", str(start), "--end", str(end), "--tickers", *tickers],
                              folder / "download.log")
            (folder / "job.json").write_text(json.dumps({"pid": pid}), encoding="utf-8")
            st.success(f"Download of **{name}** started in the background. Progress is shown on the "
                       "**Your datasets** tab (you can leave this page).")
            time.sleep(1)
    st.caption("From a terminal: `python -m stockml.data.datasets download --name us_large_cap_50 "
               "--universe us_large_cap_50 --start 2010-01-01`")


# ---------------------------------------------------------------- upload --
with tab_upload:
    st.markdown("A CSV with one row per stock per day and the columns "
                "`date, ticker, open, high, low, close, volume` (prices adjusted for splits and dividends).")
    with st.form("upload"):
        upload = st.file_uploader("CSV file", type=["csv"])
        name = st.text_input("Dataset name", "my_csv")
        submitted = st.form_submit_button("Save as dataset", type="primary")
    if submitted and upload is not None:
        try:
            frame = pd.read_csv(upload)
            folder = datasets.save_dataset(name, frame, "csv", {"file": upload.name})
            st.success(f"Saved **{name}**: {frame['ticker'].nunique()} tickers.")
        except Exception as error:  # show the reason (e.g. missing columns) instead of a traceback
            st.error(f"Could not read that file: {error}")


# ------------------------------------------------------------- synthetic --
with tab_synthetic:
    st.markdown("A fake market where some **leader** stocks move the rest of their sector one day later, "
                "plus a small short-term reversal. Because the true pattern is known, you can check "
                "whether a model finds it (the Model Insights page compares its attention with the "
                "truth).")
    with st.form("synthetic"):
        defaults = SyntheticConfig()
        values = {}
        columns = st.columns(4)
        for i, spec in enumerate(fields(SyntheticConfig)):
            default = getattr(defaults, spec.name)
            widget = columns[i % 4]
            label, help_text = spec.name.replace("_", " "), spec.metadata["help"]
            if isinstance(default, float):
                values[spec.name] = widget.number_input(label, value=default, step=0.05, help=help_text)
            else:
                values[spec.name] = widget.number_input(label, value=default, step=1, help=help_text)
        name = st.text_input("Dataset name", "synthetic_lead_0.4")
        submitted = st.form_submit_button("Generate", type="primary")
    if submitted:
        try:
            with st.spinner("Generating ..."):
                datasets.generate_synthetic(name, SyntheticConfig(**values))
            st.success(f"Saved **{name}**.")
        except ValueError as error:
            st.error(str(error))


# ------------------------------------------------------------- benchmarks --
with tab_bench:
    st.markdown("**Benchmarks** are index funds to compare a portfolio with, e.g. the S&P 500 or a world ETF. "
                "Pick them on the **Strategy Backtest** page. Use the same source as your stocks where you can, and a "
                "dollar-listed fund for US stocks (otherwise the EUR/USD rate is mixed in).")
    st.dataframe(pd.DataFrame([{"ticker": k, "index": v} for k, v in benchmarks.SUGGESTED.items()]),
                 hide_index=True, width="stretch")
    saved = benchmarks.list_benchmarks()
    if not saved.empty:
        st.markdown("**Saved benchmarks**")
        st.dataframe(saved.astype(str), hide_index=True, width="stretch")
    left, middle, right = st.columns(3)
    with left.form("bench_stooq"):
        st.markdown("**From the Stooq zip** (offline; its *etfs* folders hold SPY, URTH, ACWI, VT, QQQ)")
        bench_zip = st.text_input("Path to the zip", "~/Downloads/d_us_txt.zip")
        bench_tickers = st.text_input("Tickers", "SPY URTH ACWI")
        if st.form_submit_button("Copy from zip"):
            try:
                st.write(benchmarks.from_stooq_zip(bench_zip, bench_tickers.split()))
            except Exception as error:
                st.error(f"{type(error).__name__}: {error}")
    with middle.form("bench_yahoo"):
        st.markdown("**From Yahoo Finance** (internet; prices include dividends)")
        yahoo_tickers = st.text_input("Tickers", "SPY URTH ACWI")
        yahoo_start = st.date_input("From", date(2005, 1, 1))
        if st.form_submit_button("Download"):
            with st.spinner("Downloading ..."):
                st.write(benchmarks.from_yahoo(yahoo_tickers.split(), str(yahoo_start)))
    with right.form("bench_csv"):
        st.markdown("**From a CSV** with columns `date, close`")
        csv_ticker = st.text_input("Name", "MYINDEX")
        csv_file = st.file_uploader("CSV", type="csv")
        if st.form_submit_button("Save") and csv_file is not None:
            try:
                table = pd.read_csv(csv_file)
                table.columns = [c.strip().lower() for c in table.columns]
                benchmarks.save_benchmark(csv_ticker, table, "csv upload")
                st.success(f"Saved {csv_ticker.upper()}.")
            except Exception as error:
                st.error(f"{type(error).__name__}: {error}")

# --------------------------------------------------------------- explore --
@st.cache_data(show_spinner="Loading dataset ...")
def load(name: str, created: str):  # ``created`` busts the cache when a dataset is replaced
    return datasets.load_dataset(name)


with tab_explore:
    table = datasets.list_datasets()
    ready = table[table["status"] == "ready"] if not table.empty else table
    if ready.empty:
        st.info("Create a dataset first.")
    else:
        name = st.selectbox("Dataset", ready["name"].tolist(), key="explore_dataset")
        prices, truth = load(name, str(ready.set_index("name").loc[name, "created"]))
        wide = feat.to_wide(prices)
        close = wide["close"]
        returns = close.pct_change(fill_method=None)
        tickers = list(close.columns)

        cols = st.columns(4)
        cols[0].metric("Stocks", len(tickers))
        cols[1].metric("Trading days", len(close))
        cols[2].metric("From", str(close.index.min().date()))
        cols[3].metric("Until", str(close.index.max().date()))
        from stockml.data.survivorship import report as survivorship_report
        survivors = survivorship_report(close)
        if survivors["only_survivors"]:
            st.info(f"**Survivorship bias.** {survivors['verdict']}", icon="⚠️")
        else:
            with st.expander(f"{survivors['ended']} stocks stop trading early (delisted or merged)"):
                st.caption(survivors["verdict"])
                st.dataframe(pd.DataFrame(list(survivors["ended_on"].items()), columns=["ticker", "last day"]),
                             hide_index=True)

        st.subheader("One stock")
        ticker = st.selectbox("Stock", tickers)
        show(charts.candlestick(prices, ticker))
        left, right = st.columns(2)
        with left:
            show(charts.return_histogram(returns[ticker], f"{ticker}: daily returns"))
        with right:
            vol = returns.rolling(60).std() * np.sqrt(252)
            market_vol = returns.mean(axis=1).rolling(60).std() * np.sqrt(252)
            show(charts.lines({ticker: vol[ticker], "market": market_vol},
                              "Rolling 60-day volatility (annualised)", "volatility", percent=True))

        st.subheader("All stocks")
        chosen = st.multiselect("Compare", tickers, default=tickers[:5], max_selections=8)
        if chosen:
            show(charts.normalised_prices(close, chosen))

        # Heatmaps with 1000 x 1000 cells are unreadable and slow: use the most traded stocks.
        MAX_HEATMAP = 60
        if len(tickers) > MAX_HEATMAP:
            liquid = (close * wide["volume"]).median().nlargest(MAX_HEATMAP).index
            st.caption(f"The heatmaps below use the {MAX_HEATMAP} most traded of the {len(tickers)} stocks.")
        else:
            liquid = close.columns
        order = st.radio("Order stocks in heatmaps", ["clustered", "alphabetical"], horizontal=True)
        corr = returns[liquid].corr()
        if order == "clustered":
            from scipy.cluster.hierarchy import leaves_list, linkage
            leaves = leaves_list(linkage(np.nan_to_num(corr.values), "average"))
            corr = corr.iloc[leaves, leaves]
        show(charts.correlation_heatmap(corr, "Same-day correlation of daily returns (co-movement, NOT predictive)"))

        # Lead-lag: does stock A's return yesterday correlate with stock B's return today?
        # Remove the market first so the matrix is not dominated by the common factor.
        excess = returns.sub(returns.mean(axis=1), axis=0)
        yesterday = excess[liquid].shift(1)
        lead_lag = pd.DataFrame(
            {follower: yesterday.corrwith(excess[follower]) for follower in corr.index}, index=corr.index
        ).loc[corr.index, corr.index]
        values = lead_lag.to_numpy(copy=True)
        np.fill_diagonal(values, np.nan)  # a stock "leading itself" is just autocorrelation
        lead_lag = pd.DataFrame(values, index=lead_lag.index, columns=lead_lag.columns)
        show(charts.correlation_heatmap(
            lead_lag, "Lead-lag: corr(row stock's excess return yesterday, column stock's excess return today)",
            x_title="follower (today)", y_title="leader (yesterday)",
        ))
        st.caption("This is the predictable cross-stock structure that the attention models try to learn. "
                   "In real markets these values are tiny (|corr| < 0.05) and unstable; in the synthetic "
                   "market the planted leaders show up as bright rows.")

        left, right = st.columns(2)
        with left:
            acf = pd.Series({f"lag {k}": excess.apply(lambda s: s.autocorr(k)).mean() for k in range(1, 11)})
            show(charts.bar(acf, "Average autocorrelation of excess returns (negative lag 1 = reversal)",
                            y_title="autocorrelation", signed=True))
        with right:
            label = returns.shift(-1)
            table_ic = {}
            for feature, values in feat.stock_features(wide).items():
                daily = [values.loc[d].corr(label.loc[d], method="spearman") for d in values.index[::5]]
                table_ic[feature] = np.nanmean(daily)
            show(charts.bar(pd.Series(table_ic).sort_values(), "Each feature on its own: average daily rank IC "
                            "with next-day return", x_title="rank IC", horizontal=True, signed=True))

        availability = close[liquid].notna().astype(int).resample("ME").mean()
        show(charts.go.Figure(charts.go.Heatmap(
            z=availability.T.values, x=availability.index, y=availability.columns,
            colorscale=[[0, "#efefef"], [1, charts.SERIES[0]]], showscale=False,
            hovertemplate="%{y} %{x|%b %Y}: %{z:.0%} of days<extra></extra>",
        )).update_layout(title="Data availability per month (grey = missing)", height=max(300, 14 * len(liquid))))

        with st.expander("Features the models receive"):
            st.table(pd.DataFrame({"description": {**feat.STOCK_FEATURES, **feat.MARKET_FEATURES}}))
            st.markdown("**Added with `feature_set: extended`** (Train page → Features)")
            st.table(pd.DataFrame({"description": {**feat.EXTENDED_STOCK_FEATURES, **feat.REGIME_FEATURES}}))
            st.caption("Stock features are standardised across stocks every day. Market features are "
                       "standardised with training-period statistics.")
        if truth:
            with st.expander("Ground truth of the synthetic market"):
                st.json(truth)
