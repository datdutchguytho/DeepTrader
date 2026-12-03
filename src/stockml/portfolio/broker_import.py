"""Import holdings from a broker export (Trade Republic first), and map ISINs to tickers.

Trade Republic's transaction export (app: Profile → Account statements → Transaction export,
CSV; the same table saved as Excel works too) has one row per booking with, among others,
``datetime, category, type, asset_class, name, symbol (the ISIN), shares, price, amount, fee,
tax, currency``. Trades are ``category = TRADING`` with ``type = BUY / SELL`` (savings plans
and saveback are BUYs too). Positions are the sum of bought minus sold shares per ISIN.

Other files work when they have recognisable columns: an ISIN (or ticker) column and a
quantity column, plus optionally a date and a buy/sell column. Without a buy/sell column the
file is read as a list of positions (one row per holding).

The dataset knows stocks by ticker (``AAPL``), brokers by ISIN (``US0378331005``). The map
between them is kept in ``data/isin_map.csv`` (editable on the Trade Advisor page) and can be
filled automatically from OpenFIGI (free, needs internet).
"""

from __future__ import annotations

import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ISIN_MAP = Path("data/isin_map.csv")
ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")

# Column names seen in exports, lower case (English, German, Dutch, French).
SYNONYMS = {
    "date": ["datetime", "date", "datum", "time", "zeit", "date de transaction", "transaction date", "trade date"],
    "isin": ["symbol", "isin", "isin code", "wkn/isin", "security id"],
    "ticker": ["ticker", "tickersymbol"],
    "name": ["name", "wertpapier", "product", "product name", "security", "instrument", "titel", "produkt",
             "naam", "description", "beschreibung"],
    "shares": ["shares", "quantity", "anzahl", "aantal", "stück", "stueck", "units", "qty", "quantité",
               "number of shares", "position"],
    "type": ["type", "typ", "transaction type", "transaktionstyp", "side", "action", "art", "soort"],
    "category": ["category", "kategorie"],
    "asset_class": ["asset_class", "asset class", "anlageklasse"],
    "amount": ["amount", "betrag", "bedrag", "total", "montant", "value"],
    "fee": ["fee", "fees", "gebühr", "gebühren", "kosten", "commission"],
    "tax": ["tax", "taxes", "steuer", "steuern", "belasting"],
    "price": ["price", "kurs", "koers", "prijs", "prix"],
    "currency": ["currency", "währung", "valuta", "devise"],
}
BUY_WORDS = ("buy", "kauf", "koop", "achat", "purchase", "savings_plan", "sparplan", "saveback")
SELL_WORDS = ("sell", "verkauf", "verkoop", "vente", "sale")

# Common UCITS ETFs on Trade Republic -> Yahoo ticker (euro listings). Checked; extend as needed.
KNOWN = {
    "IE00B4L5Y983": ("EUNL.DE", "iShares Core MSCI World (Acc)"),
    "IE00BK5BQT80": ("VWCE.DE", "Vanguard FTSE All-World (Acc)"),
    "IE00B3RBWM25": ("VWRL.AS", "Vanguard FTSE All-World (Dist)"),
    "IE00B5BMR087": ("SXR8.DE", "iShares Core S&P 500 (Acc)"),
    "IE00B3XXRP09": ("VUSA.AS", "Vanguard S&P 500 (Dist)"),
    "IE00BFMXXD54": ("VUAA.DE", "Vanguard S&P 500 (Acc)"),
    "IE00BKM4GZ66": ("IS3N.DE", "iShares Core MSCI EM IMI (Acc)"),
}

# Bloomberg exchange codes (as returned by OpenFIGI) -> Yahoo suffix, in order of preference
EXCHANGES = {"US": "", "UN": "", "UW": "", "UQ": "", "GY": ".DE", "GR": ".DE", "NA": ".AS", "LN": ".L",
             "FP": ".PA", "IM": ".MI", "SW": ".SW", "SE": ".SW", "BB": ".BR", "SM": ".MC", "AV": ".VI",
             "ID": ".IR", "DC": ".CO", "SS": ".ST", "FH": ".HE", "NO": ".OL"}


# ------------------------------------------------------------------------ reading --
def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """A CSV (comma, semicolon or tab; decimal point or comma) or an Excel sheet as a table."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        # the sheet with the most recognisable columns
        return max(sheets.values(), key=lambda t: len(_columns(t)))
    text = data.decode("utf-8-sig", errors="replace")
    best = None
    for sep in (",", ";", "\t"):
        try:
            table = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
        except (pd.errors.ParserError, ValueError):
            continue
        if best is None or len(_columns(table)) > len(_columns(best)):
            best = table
    if best is None:
        raise ValueError("Could not read the file as CSV.")
    return best


def _columns(table: pd.DataFrame) -> dict[str, str]:
    """Our name -> the file's column, for the columns we recognise."""
    lower = {str(c).strip().lower(): c for c in table.columns}
    found = {}
    for ours, names in SYNONYMS.items():
        for n in names:
            if n in lower and lower[n] not in found.values():
                found[ours] = lower[n]
                break
    return found


def _number(values: pd.Series) -> pd.Series:
    """Numbers written as 1,234.5 or 1.234,5 or 1234,5."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    text = values.astype(str).str.strip().str.replace(" ", "").str.replace(" ", "")
    text = text.str.replace(r"[€$£]|EUR|USD", "", regex=True)
    comma_decimal = text.str.contains(r",\d{1,6}$") & ~text.str.contains(r"\.\d{1,6}$")
    text = text.where(~comma_decimal, text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    text = text.where(comma_decimal, text.str.replace(",", "", regex=False))
    return pd.to_numeric(text, errors="coerce")


def _dates(values: pd.Series) -> pd.Series:
    """ISO timestamps, or European day-first dates (03.01.2025, 03-01-2025)."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values).dt.tz_localize(None) if values.dt.tz is not None else values
    text = values.astype(str).str.strip()
    day_first = text.str.match(r"^\d{1,2}[./-]\d{1,2}[./-]\d{2,4}").mean() > 0.5
    return pd.to_datetime(text, errors="coerce", utc=True, dayfirst=day_first, format="mixed").dt.tz_localize(None)


def read_transactions(data: bytes, filename: str) -> tuple[pd.DataFrame, dict]:
    """Normalised rows: date, kind (buy / sell / position / cash), isin, ticker, name, asset_class,
    shares (always >= 0), amount, fee, tax, currency. Plus a summary dict for the page."""
    table = read_table(data, filename)
    cols = _columns(table)
    if "isin" not in cols and "ticker" not in cols:
        raise ValueError("No ISIN or ticker column found. Columns in the file: " + ", ".join(map(str, table.columns)))
    out = pd.DataFrame(index=table.index)
    out["date"] = _dates(table[cols["date"]]) if "date" in cols else pd.NaT
    for c in ("isin", "ticker", "name", "asset_class", "currency"):
        out[c] = table[cols[c]].astype(str).str.strip().replace({"nan": "", "None": ""}) if c in cols else ""
    out["isin"] = out["isin"].str.upper()
    # a "symbol" column holds ISINs for securities but tickers for crypto
    not_isin = ~out["isin"].str.match(ISIN_RE.pattern) & (out["isin"] != "")
    out.loc[not_isin & (out["ticker"] == ""), "ticker"] = out.loc[not_isin, "isin"]
    out.loc[not_isin, "isin"] = ""
    for c in ("shares", "amount", "fee", "tax"):
        out[c] = _number(table[cols[c]]) if c in cols else np.nan

    if "type" in cols:
        kind = table[cols["type"]].astype(str).str.strip().str.lower()
        category = table[cols["category"]].astype(str).str.upper() if "category" in cols else None
        is_buy = kind.str.contains("|".join(BUY_WORDS))
        is_sell = kind.str.contains("|".join(SELL_WORDS))
        is_buy &= ~is_sell                          # "Verkauf" contains "kauf"
        if category is not None:   # Trade Republic: only TRADING rows move shares
            trading = category.eq("TRADING")
            is_buy &= trading
            is_sell &= trading
        out["kind"] = np.select([is_buy, is_sell], ["buy", "sell"], "cash")
        # files where sells are negative quantities with a neutral type
        neutral = (out["kind"] == "cash") & out["shares"].notna() & (out["isin"] != "") & (category is None)
        out.loc[neutral, "kind"] = np.where(out.loc[neutral, "shares"] < 0, "sell", "buy")
        mode = "transactions"
    else:
        out["kind"] = np.where(out["shares"].notna(), "position", "cash")
        mode = "positions"
    out["shares"] = out["shares"].abs()
    summary = {"rows": len(out), "mode": mode, "columns": cols,
               "trades": int(out["kind"].isin(["buy", "sell"]).sum()),
               "first": out["date"].min(), "last": out["date"].max()}
    return out, summary


def positions(rows: pd.DataFrame) -> pd.DataFrame:
    """Shares held now per security: bought - sold (or the listed positions)."""
    held = rows[rows["kind"].isin(["buy", "sell", "position"]) & rows["shares"].notna()].copy()
    if held.empty:
        return pd.DataFrame(columns=["isin", "ticker", "name", "asset_class", "shares", "trades", "last_trade"])
    held["key"] = np.where(held["isin"] != "", held["isin"], held["ticker"].str.upper())
    held["signed"] = np.where(held["kind"] == "sell", -held["shares"], held["shares"])
    grouped = held.groupby("key", sort=False).agg(
        isin=("isin", "first"), ticker=("ticker", "first"), name=("name", "last"),
        asset_class=("asset_class", "last"), shares=("signed", "sum"), trades=("signed", "size"),
        last_trade=("date", "max"))
    grouped["shares"] = grouped["shares"].round(6)
    return grouped[grouped["shares"] > 1e-6].reset_index(drop=True)


def cash_estimate(rows: pd.DataFrame) -> float | None:
    """Sum of all cash movements (Trade Republic: ``amount`` is signed, fees and taxes are separate).

    An estimate: check it against the balance in the app.
    """
    if rows["amount"].isna().all() or (rows["kind"] == "position").any():
        return None
    total = rows["amount"].fillna(0).sum() - rows["fee"].fillna(0).abs().sum() + rows["tax"].fillna(0).sum()
    return float(total)


# ------------------------------------------------------------------- ISIN -> ticker --
def load_map() -> pd.DataFrame:
    if ISIN_MAP.exists():
        table = pd.read_csv(ISIN_MAP, dtype=str).fillna("")
        return table[["isin", "ticker", "note"]] if "note" in table else table.assign(note="")
    return pd.DataFrame(columns=["isin", "ticker", "note"])


def save_map(table: pd.DataFrame) -> None:
    table = table[table["isin"].astype(str).str.strip() != ""].copy()
    table["isin"] = table["isin"].str.strip().str.upper()
    table["ticker"] = table["ticker"].astype(str).str.strip().str.upper()
    old = load_map()
    merged = pd.concat([old[~old["isin"].isin(table["isin"])], table[["isin", "ticker", "note"]]])
    ISIN_MAP.parent.mkdir(parents=True, exist_ok=True)
    merged.sort_values("isin").to_csv(ISIN_MAP, index=False)


def guess_tickers(isins: list[str], universe: set[str]) -> dict[str, tuple[str, str]]:
    """isin -> (ticker, where it came from) from the saved map and the built-in list."""
    saved = load_map().set_index("isin")
    out = {}
    for isin in isins:
        if isin in saved.index and saved.loc[isin, "ticker"]:
            out[isin] = (saved.loc[isin, "ticker"], "saved")
        elif isin in KNOWN:
            out[isin] = (KNOWN[isin][0], "built-in list")
    return out


def openfigi(isins: list[str], universe: set[str], api_key: str | None = None) -> dict[str, tuple[str, str]]:
    """isin -> (Yahoo ticker, description) from OpenFIGI. Prefers a ticker that is in the dataset,
    then a US listing, then European exchanges. Without an API key: 25 requests a minute of 10 ISINs."""
    out = {}
    for start in range(0, len(isins), 10):
        batch = isins[start:start + 10]
        body = json.dumps([{"idType": "ID_ISIN", "idValue": i} for i in batch]).encode()
        request = urllib.request.Request("https://api.openfigi.com/v3/mapping", data=body, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  **({"X-OPENFIGI-APIKEY": api_key} if api_key else {})})
        with urllib.request.urlopen(request, timeout=20) as response:
            answers = json.loads(response.read())
        for isin, answer in zip(batch, answers):
            listings = [d for d in answer.get("data", []) if d.get("ticker")]
            if not listings:
                continue
            in_universe = [d for d in listings if d["ticker"].replace("/", "-").upper() in universe]
            if in_universe:
                d = in_universe[0]
                out[isin] = (d["ticker"].replace("/", "-").upper(), f"{d.get('name', '')} (in the dataset)")
                continue
            ranked = sorted((d for d in listings if d.get("exchCode") in EXCHANGES),
                            key=lambda d: list(EXCHANGES).index(d["exchCode"]))
            if ranked:
                d = ranked[0]
                ticker = d["ticker"].replace("/", "-").upper() + EXCHANGES[d["exchCode"]]
                out[isin] = (ticker, f"{d.get('name', '')} ({d['exchCode']})")
    return out


def classify(tickers: list[str], universe: set[str]) -> dict[str, str]:
    """ticker -> 'in the dataset' / 'outside, prices saved' / 'outside, no prices yet'."""
    from stockml.data.benchmarks import BENCHMARKS_DIR, _path

    out = {}
    for t in tickers:
        if not t:
            out[t] = "no ticker"
        elif t in universe:
            out[t] = "in the dataset"
        else:
            try:
                out[t] = "outside, prices saved" if _path(t).exists() else "outside, no prices yet"
            except ValueError:
                out[t] = "not a valid ticker"
    return out


def fetch_prices(tickers: list[str], currency: str = "USD", start: str = "2000-01-01") -> dict[str, str]:
    """Download daily prices from Yahoo (adjusted for dividends) into the benchmark store,
    converted to the dataset's currency, so outside holdings can be valued and risk-modelled.
    Returns ticker -> 'ok ...' or the reason it failed."""
    import yfinance as yf

    from stockml.data.benchmarks import save_benchmark

    result = {}
    for ticker in tickers:
        try:
            raw = yf.download(ticker, start=start, auto_adjust=True, progress=False)
            if raw.empty:
                result[ticker] = "no data: check the ticker on finance.yahoo.com"
                continue
            close = raw["Close"]
            close = (close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close).dropna()
            close.index = pd.to_datetime(close.index).tz_localize(None)
            try:
                listed = (yf.Ticker(ticker).fast_info.get("currency") or currency).upper()
            except Exception:  # noqa: BLE001 - metadata is optional
                listed = currency
            note = f"yahoo (adjusted), {listed}"
            if listed == "GBP" and ticker.upper().endswith(".L") and close.median() > 500:
                close, listed = close / 100, "GBP"      # London quotes in pence
            if listed != currency:
                fx = yf.download(f"{listed}{currency}=X", start=start, auto_adjust=True, progress=False)["Close"]
                fx = (fx.iloc[:, 0] if isinstance(fx, pd.DataFrame) else fx).dropna()
                fx.index = pd.to_datetime(fx.index).tz_localize(None)
                close = close * fx.reindex(close.index, method="ffill")
                note += f" converted to {currency}"
            save_benchmark(ticker, close.dropna().rename("close").rename_axis("date").reset_index(), note)
            result[ticker] = f"ok ({note})"
        except Exception as error:  # noqa: BLE001 - report per ticker
            result[ticker] = f"{type(error).__name__}: {error}"
    return result
