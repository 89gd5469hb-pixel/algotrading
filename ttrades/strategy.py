"""Modele fractal TTrades : generateur de signaux.

Sequence de validation (aucun lookahead) :
  1. BIAIS      : structure fractale -> BOS/CHoCH donne la direction.
  2. SWEEP      : le prix prend en mèche la liquidite du pool de fractaux confirmes
                  (external liquidity) puis cloture de l'autre cote -> trappe de stops.
  3. DISPLACEMENT : dans les `confirm_bars` bougies suivant le sweep, une bougie de
                  displacement (>= `displacement_atr` x ATR) laisse un FVG
                  (>= `fvg_min_atr` x ATR) dans le sens du biais.
  4. ENTREE     : ordre limite sur la mitigation du FVG
                  (`entry_frac` 0 = bord proche, 1 = bord profond).
  5. RISQUE     : SL sous/dessus la mèche de sweep + `sl_buffer_atr`, TP a `rr` pour 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np
import pandas as pd

from .fractals import detect_fractals
from .structure import market_structure
from .displacement import detect_fvgs


@dataclass(frozen=True)
class FractalModelConfig:
    fractal_length: int = 3
    fvg_min_atr: float = 0.15
    displacement_atr: float = 0.5
    confirm_bars: int = 10
    entry_frac: float = 0.5
    sl_buffer_atr: float = 0.3
    rr: float = 2.0
    max_hold_bars: int = 60
    max_lookback_fractals: int = 150
    entry_valid_bars: int = 12

    @staticmethod
    def from_dict(d: dict) -> "FractalModelConfig":
        names = {f.name for f in fields(FractalModelConfig)}
        return FractalModelConfig(**{k: v for k, v in d.items() if k in names})


@dataclass
class TradeSignal:
    direction: str
    setup_index: int
    confirm_index: int
    entry: float
    stop: float
    target: float
    fvg: tuple
    swept_level: float = 0.0


class TTradesFractalModel:
    def __init__(self, config: FractalModelConfig | None = None):
        self.config = config or FractalModelConfig()

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        feats = detect_fractals(df, length=max(1, int(cfg.fractal_length)))
        feats = market_structure(feats)
        feats = detect_fvgs(feats, min_size_atr=cfg.fvg_min_atr)
        return feats

    def generate_signals(self, df: pd.DataFrame) -> list[TradeSignal]:
        cfg = self.config
        feats = self.prepare(df)
        high = feats["high"].to_numpy(float)
        low = feats["low"].to_numpy(float)
        close = feats["close"].to_numpy(float)
        atr = feats["atr"].to_numpy(float)
        trend = feats["trend"].to_numpy(int)
        is_sh = feats["swing_high"].to_numpy(bool)
        is_sl = feats["swing_low"].to_numpy(bool)
        bull_top = feats["bull_fvg_top"].to_numpy(float)
        bull_bot = feats["bull_fvg_bottom"].to_numpy(float)
        bear_top = feats["bear_fvg_top"].to_numpy(float)
        bear_bot = feats["bear_fvg_bottom"].to_numpy(float)
        n = len(feats)
        age_max = max(int(cfg.max_lookback_fractals), 10)
        confirm_offset = max(1, int(cfg.fractal_length)) + 1

        signals: list[TradeSignal] = []
        used_until = -1

        pool_low: list[tuple[int, float]] = []
        pool_high: list[tuple[int, float]] = []
        pending_low: list[tuple[int, float]] = []
        pending_high: list[tuple[int, float]] = []

        for i in range(n):
            if is_sl[i]:
                pending_low.append((i + confirm_offset, float(low[i])))
            if is_sh[i]:
                pending_high.append((i + confirm_offset, float(high[i])))

            due_low = [e for e in pending_low if e[0] <= i]
            if due_low:
                pool_low.extend(due_low)
                pending_low = [e for e in pending_low if e[0] > i]
            due_high = [e for e in pending_high if e[0] <= i]
            if due_high:
                pool_high.extend(due_high)
                pending_high = [e for e in pending_high if e[0] > i]

            pool_low = [(c, p) for (c, p) in pool_low if i - (c - confirm_offset) <= age_max]
            pool_high = [(c, p) for (c, p) in pool_high if i - (c - confirm_offset) <= age_max]

            if i <= used_until or np.isnan(atr[i]) or atr[i] <= 0:
                continue

            sell_levels = sorted([p for (_, p) in pool_low if p > low[i]])
            buy_levels = sorted([p for (_, p) in pool_high if p < high[i]], reverse=True)

            if trend[i] == 1 and sell_levels:
                swept = sell_levels[0]
                if close[i] > swept:
                    sig = self._confirm_long(feats, i, swept, high, low, atr, trend, bull_top, bull_bot, n)
                    if sig is not None:
                        signals.append(sig)
                        used_until = sig.confirm_index
                        continue

            if trend[i] == -1 and buy_levels:
                swept = buy_levels[0]
                if close[i] < swept:
                    sig = self._confirm_short(feats, i, swept, high, low, atr, trend, bear_top, bear_bot, n)
                    if sig is not None:
                        signals.append(sig)
                        used_until = sig.confirm_index

            pool_low = [(c, p) for (c, p) in pool_low if p > low[i]]
            pool_high = [(c, p) for (c, p) in pool_high if p < high[i]]

        return signals

    def _confirm_long(self, feats, sweep_i, swept, high, low, atr, trend, bull_top, bull_bot, n):
        cfg = self.config
        sweep_low = float(np.min(low[sweep_i - 2 : sweep_i + 1]))
        for j in range(sweep_i + 1, min(sweep_i + 1 + int(cfg.confirm_bars), n)):
            if trend[j] != 1:
                return None
            if np.isnan(bull_top[j]) or np.isnan(bull_bot[j]):
                continue
            if high[j] - low[j] < cfg.displacement_atr * atr[j]:
                continue
            top, bot = float(bull_top[j]), float(bull_bot[j])
            entry = top - float(np.clip(cfg.entry_frac, 0.0, 1.0)) * (top - bot)
            stop = sweep_low - cfg.sl_buffer_atr * float(atr[j])
            risk = entry - stop
            if risk <= 0:
                continue
            return TradeSignal(
                direction="long",
                setup_index=sweep_i,
                confirm_index=j,
                entry=float(entry),
                stop=float(stop),
                target=float(entry + cfg.rr * risk),
                fvg=(bot, top),
                swept_level=float(swept),
            )
        return None

    def _confirm_short(self, feats, sweep_i, swept, high, low, atr, trend, bear_top, bear_bot, n):
        cfg = self.config
        sweep_high = float(np.max(high[sweep_i - 2 : sweep_i + 1]))
        for j in range(sweep_i + 1, min(sweep_i + 1 + int(cfg.confirm_bars), n)):
            if trend[j] != -1:
                return None
            if np.isnan(bear_top[j]) or np.isnan(bear_bot[j]):
                continue
            if high[j] - low[j] < cfg.displacement_atr * atr[j]:
                continue
            top, bot = float(bear_top[j]), float(bear_bot[j])
            entry = bot + float(np.clip(cfg.entry_frac, 0.0, 1.0)) * (top - bot)
            stop = sweep_high + cfg.sl_buffer_atr * float(atr[j])
            risk = stop - entry
            if risk <= 0:
                continue
            return TradeSignal(
                direction="short",
                setup_index=sweep_i,
                confirm_index=j,
                entry=float(entry),
                stop=float(stop),
                target=float(entry - cfg.rr * risk),
                fvg=(bot, top),
                swept_level=float(swept),
            )
        return None
