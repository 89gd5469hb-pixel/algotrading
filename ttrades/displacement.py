"""Displacement et Fair Value Gaps (FVG), dans l'esprit du modele fractal de TTrades.

FVG haussier   : low[i] > high[i-2]  -> gap entre high[i-2] et low[i]
FVG baissier   : high[i] < low[i-2]  -> gap entre low[i-2] et high[i]

Le FVG est "consomme" (filled) des que le prix revient le mitiguer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_fvgs(df: pd.DataFrame, min_size_atr: float = 0.25, atr_period: int = 14) -> pd.DataFrame:
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = df["atr"].to_numpy(float) if "atr" in df.columns else _atr(df, atr_period)
    n = len(df)

    bull_top = np.full(n, np.nan)
    bull_bot = np.full(n, np.nan)
    bear_top = np.full(n, np.nan)
    bear_bot = np.full(n, np.nan)

    for i in range(2, n):
        size = max(atr[i] * min_size_atr, 1e-12)
        if low[i] - high[i - 2] >= size:
            bull_bot[i] = high[i - 2]
            bull_top[i] = low[i]
        elif low[i - 2] - high[i] >= size:
            bear_bot[i] = high[i]
            bear_top[i] = low[i - 2]

    out = df.copy()
    out["bull_fvg_top"] = bull_top
    out["bull_fvg_bottom"] = bull_bot
    out["bear_fvg_top"] = bear_top
    out["bear_fvg_bottom"] = bear_bot
    return out


def active_fvg_after(df: pd.DataFrame, signal_index: int, direction: str, max_bars: int = 30):
    """Dernier FVG non mitige dans le sens du trade, apparu apres signal_index."""
    bull_top = df["bull_fvg_top"].to_numpy(float)
    bull_bot = df["bull_fvg_bottom"].to_numpy(float)
    bear_top = df["bear_fvg_top"].to_numpy(float)
    bear_bot = df["bear_fvg_bottom"].to_numpy(float)
    low = df["low"].to_numpy(float)
    high = df["high"].to_numpy(float)
    n = len(df)

    best = None
    for i in range(signal_index + 1, min(signal_index + 1 + max_bars, n)):
        if direction == "long":
            if not np.isnan(bull_top[i]) and not np.isnan(bull_bot[i]):
                filled = np.any(low[i + 1 : min(i + 1 + max_bars, n)] <= bull_bot[i])
                if not filled:
                    best = ("long", i, float(bull_bot[i]), float(bull_top[i]))
        else:
            if not np.isnan(bear_top[i]) and not np.isnan(bear_bot[i]):
                filled = np.any(high[i + 1 : min(i + 1 + max_bars, n)] >= bear_top[i])
                if not filled:
                    best = ("short", i, float(bear_bot[i]), float(bear_top[i]))
    return best


def _atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    prev = np.roll(close, 1)
    prev[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    return pd.Series(tr).ewm(alpha=1.0 / period, min_periods=period).mean().to_numpy(float)
