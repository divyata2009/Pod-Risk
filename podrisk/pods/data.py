"""Market data (Yahoo, FRED), pod positions, and DuckDB persistence."""
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
ETFS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC", "XLU"]
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"


def synthetic(tickers, start):
    """Random one-factor market for offline demos. NOT real data."""
    idx = pd.bdate_range(start, "2026-12-29")
    rng = np.random.default_rng(7)
    market = rng.normal(0.0002, 0.007, (len(idx), 1))
    r = 0.6 * market + rng.normal(0, 0.007, (len(idx), len(tickers)))
    px = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), idx, tickers)
    adv = pd.DataFrame(5e8, idx, tickers)
    return px, adv, pd.Series(0.02 / 252, idx)


def load_market(tickers, start, demo=False):
    """Return adjusted prices, lagged dollar ADV and lagged daily risk-free rate."""
    if demo:
        return synthetic(tickers, start)
    import yfinance as yf
    try:
        raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
        px, vol = raw["Close"][tickers], raw["Volume"][tickers]
        tbill = pd.read_csv(FRED, index_col=0, parse_dates=True).iloc[:, 0]
    except Exception as exc:
        raise RuntimeError(f"Download failed ({exc}). Retry or use demo mode.") from exc
    missing = [t for t in tickers if px[t].count() < 300]
    if missing:
        raise RuntimeError(f"Insufficient price history for: {missing}")
    # Common history only; fill at most 3-day holes, never backfill.
    px = px.ffill(limit=3).dropna()
    adv = (px * vol.reindex(px.index)).rolling(60, min_periods=20).median().shift(1)
    rf = pd.to_numeric(tbill, errors="coerce").reindex(px.index, method="ffill")
    return px, adv, rf.ffill().shift(1).fillna(0) / 100 / 252


def demo_signals(px):
    """Four stand-in pods. Weights are targets decided at each close."""
    r = px.pct_change()
    vol = r.rolling(60).std()

    def scale(s):  # inverse-vol weights with unit gross exposure
        s = s / vol
        return s.div(s.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

    mom = px.pct_change(252).rank(axis=1, pct=True) - 0.5
    rev = -(px.pct_change(5).sub(px.pct_change(5).mean(axis=1), axis=0))
    trend = np.sign(px / px.rolling(200).mean() - 1)
    defensive = 1 / vol
    out = {"Momentum": scale(mom), "Reversal": scale(rev.rolling(3).mean()),
           "Trend": scale(trend), "Defensive": scale(defensive)}
    # Weekly trading for the fast pod keeps turnover realistic.
    out["Reversal"] = out["Reversal"].iloc[::5].reindex(px.index).ffill()
    return out


def read_positions(path):
    """Your projects' positions: long CSV with date,pod,ticker,weight (signal at close)."""
    df = pd.read_csv(path, parse_dates=["date"])
    need = {"date", "pod", "ticker", "weight"}
    if not need <= set(df.columns):
        raise ValueError(f"Positions file needs columns {sorted(need)}")
    if df[list(need)].isna().any().any():
        raise ValueError("Positions file contains missing values")
    if df.duplicated(["date", "pod", "ticker"]).any():
        raise ValueError("Duplicate (date, pod, ticker) rows")
    if not np.isfinite(df.weight).all() or df.weight.abs().max() > 10:
        raise ValueError("Weights must be finite fractions of pod capital (|w| <= 10)")
    return df


def align_positions(df, index, tickers):
    """Each snapshot is complete: omitted tickers are flat. Carry at most 31 days."""
    out = {}
    for pod, g in df.groupby("pod"):
        wide = g.pivot(index="date", columns="ticker", values="weight").fillna(0)
        wide = wide.reindex(columns=tickers, fill_value=0)
        out[pod] = wide.reindex(index, method="ffill",
                                tolerance=pd.Timedelta("31D")).fillna(0)
    return out


def persist(tables, path="platform.duckdb"):
    try:
        with duckdb.connect(str(Path(path))) as con:
            for name, frame in tables.items():
                con.register("tmp", frame.rename_axis("date").reset_index())
                con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM tmp')
                con.unregister("tmp")
    except duckdb.Error as exc:
        log.warning("DuckDB save skipped: %s", exc)
