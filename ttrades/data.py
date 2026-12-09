"""Chargement de donnees OHLCV : yfinance ou CSV local."""
from __future__ import annotations

import pandas as pd

REQUIRED = {"open", "high", "low", "close", "volume"}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    if "adj_close" in df.columns:
        df["close"] = df["adj_close"]
    df = df.loc[:, ~df.columns.duplicated()]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes: {missing}")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df[["open", "high", "low", "close", "volume"]]


def fetch_yfinance(symbol: str, interval: str = "1h", period: str = "720d") -> pd.DataFrame:
    import yfinance as yf

    valid = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo"}
    if interval not in valid:
        raise ValueError(f"intervalle invalide {interval!r}, choisir dans {sorted(valid)}")
    raw = yf.download(symbol, interval=interval, period=period, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"Aucune donnee recue pour {symbol} ({interval}, {period})")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return _normalize(raw)


def load_csv(path: str, time_column: str = "time") -> pd.DataFrame:
    df = pd.read_csv(path)
    if time_column in df.columns:
        df[time_column] = pd.to_datetime(df[time_column], utc=True, errors="coerce")
        df = df.set_index(time_column)
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df = df.set_index("date")
    return _normalize(df)


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = df.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return out.dropna(subset=["open", "close"])
