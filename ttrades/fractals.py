"""Detection des fractales (swing highs / swing lows) du modele TTrades.

Une fractale est confirmee uniquement `length` bougies apres son sommet/creux :
aucune information future n'est utilisee au moment de la decision (pas de lookahead).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fractal:
    index: int
    time: pd.Timestamp
    price: float
    kind: str


def detect_fractals(df: pd.DataFrame, length: int = 3) -> pd.DataFrame:
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    n = len(df)

    is_swing_high = np.zeros(n, dtype=bool)
    is_swing_low = np.zeros(n, dtype=bool)

    for i in range(length, n - length):
        left_h = highs[i - length : i]
        right_h = highs[i + 1 : i + length + 1]
        if highs[i] > left_h.max() and highs[i] >= right_h.max() and np.count_nonzero(right_h == highs[i]) == 0:
            is_swing_high[i] = True
        left_l = lows[i - length : i]
        right_l = lows[i + 1 : i + length + 1]
        if lows[i] < left_l.min() and lows[i] <= right_l.min() and np.count_nonzero(right_l == lows[i]) == 0:
            is_swing_low[i] = True

    out = df.copy()
    out["swing_high"] = is_swing_high
    out["swing_low"] = is_swing_low
    return out


def confirmed_swing_levels(df: pd.DataFrame, length: int = 3) -> pd.DataFrame:
    """Colonnes fractal_high / fractal_low : dernier niveau fractal CONFIRME a chaque bougie."""
    is_h = df["swing_high"].to_numpy(bool)
    is_l = df["swing_low"].to_numpy(bool)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    n = len(df)

    last_h = np.nan
    last_l = np.nan
    confirm_offset = length + 1

    out_h = np.full(n, np.nan)
    out_l = np.full(n, np.nan)

    events: list[tuple[int, float, str]] = []
    for i in range(n):
        if is_h[i]:
            events.append((i + confirm_offset, highs[i], "high"))
        if is_l[i]:
            events.append((i + confirm_offset, lows[i], "low"))
    events.sort(key=lambda e: e[0])

    ptr = 0
    for i in range(n):
        while ptr < len(events) and events[ptr][0] <= i:
            _, price, kind = events[ptr]
            if kind == "high":
                last_h = price
            else:
                last_l = price
            ptr += 1
        out_h[i] = last_h
        out_l[i] = last_l

    out = df.copy()
    out["fractal_high"] = out_h
    out["fractal_low"] = out_l
    return out


def fractal_history(df: pd.DataFrame, length: int = 3, max_lookback: int = 20) -> dict:
    """Liste des niveaux fractaux confirms et toujours non casses, par bougie (side liquidity)."""
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    n = len(df)
    is_h = df["swing_high"].to_numpy(bool)
    is_l = df["swing_low"].to_numpy(bool)
    confirm_offset = length + 1

    pend: list[tuple[int, float, str]] = []
    for i in range(n):
        if is_h[i]:
            pend.append((i + confirm_offset, highs[i], "high"))
        if is_l[i]:
            pend.append((i + confirm_offset, lows[i], "low"))
    pend.sort(key=lambda e: e[0])

    pool: list[tuple[int, float, str]] = []
    ptr = 0
    pool_highs: list[list[float]] = [[] for _ in range(n)]
    pool_lows: list[list[float]] = [[] for _ in range(n)]
    for i in range(n):
        while ptr < len(pend) and pend[ptr][0] <= i:
            pool.append(pend[ptr])
            ptr += 1
        pool = [(idx, p, k) for (idx, p, k) in pool if i - idx <= max_lookback]
        pool_highs[i] = [p for (_, p, k) in pool if k == "high"]
        pool_lows[i] = [p for (_, p, k) in pool if k == "low"]
    return {"fractal_highs": pool_highs, "fractal_lows": pool_lows}
