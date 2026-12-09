"""Structure de marche : BOS (Break of Structure) et CHoCH (Change of Character).

Le biais est construit uniquement sur les cassures de niveaux fractaux CONFIRMES,
dans l'ordre chronologique (aucun lookahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fractals import confirmed_swing_levels

UP, DOWN, NEUTRAL = 1, -1, 0


def market_structure(df: pd.DataFrame) -> pd.DataFrame:
    levels = confirmed_swing_levels(df)
    close = levels["close"].to_numpy(float)
    fh = levels["fractal_high"].to_numpy(float)
    fl = levels["fractal_low"].to_numpy(float)
    n = len(levels)

    trend = np.zeros(n, dtype=int)
    event = np.zeros(n, dtype=object)
    event[:] = ""

    current = NEUTRAL
    for i in range(n):
        if not np.isnan(fh[i]) and close[i] > fh[i]:
            event[i] = "choch" if current == DOWN else "bos"
            current = UP
        elif not np.isnan(fl[i]) and close[i] < fl[i]:
            event[i] = "choch" if current == UP else "bos"
            current = DOWN
        trend[i] = current

    out = levels.copy()
    out["trend"] = trend
    out["structure_event"] = event
    out["atr"] = _atr(levels)
    return out


def _atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    atr = pd.Series(tr).ewm(alpha=1.0 / period, min_periods=period).mean().to_numpy(float)
    return atr
