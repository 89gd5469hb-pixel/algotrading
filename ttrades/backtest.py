"""Backtester evenementiel, conservateur : remplissage limite, SL prioritaire sur TP,
frais + slippage par transaction."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .strategy import FractalModelConfig, TTradesFractalModel, TradeSignal


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    n_trades: int
    win_rate: float
    profit_factor: float
    expectancy_r: float
    max_drawdown: float
    total_r: float
    sharpe: float

    def summary(self) -> dict:
        return {
            "n_trades": self.n_trades,
            "win_rate": round(self.win_rate, 4),
            "profit_factor": round(self.profit_factor, 4),
            "expectancy_r": round(self.expectancy_r, 4),
            "total_r": round(self.total_r, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "sharpe": round(self.sharpe, 4),
        }


class Backtester:
    def __init__(
        self,
        risk_per_trade: float = 0.01,
        fees_pct: float = 0.0002,
        slippage_pct: float = 0.0002,
    ):
        self.risk_per_trade = risk_per_trade
        self.fees_pct = fees_pct
        self.slippage_pct = slippage_pct

    def run(self, df: pd.DataFrame, config: FractalModelConfig, signals: list[TradeSignal] | None = None):
        cfg = config
        model = TTradesFractalModel(cfg)
        if signals is None:
            signals = model.generate_signals(df)

        by_confirm: dict[int, list[TradeSignal]] = {}
        for s in signals:
            by_confirm.setdefault(s.confirm_index, []).append(s)

        high = df["high"].to_numpy(float)
        low = df["low"].to_numpy(float)
        n = len(df)

        equity = 1.0
        equity_curve = np.empty(n)
        trades: list[dict] = []

        pending: TradeSignal | None = None
        pending_deadline = -1
        position: dict | None = None

        for i in range(n):
            equity_curve[i] = equity

            if position is not None:
                pos = position
                entry_px = pos["entry"]
                risk_per_unit = abs(entry_px - pos["stop"])
                exit_px = None
                outcome = None
                if pos["direction"] == "long":
                    if low[i] <= pos["stop"]:
                        exit_px, outcome = pos["stop"], "sl"
                    elif high[i] >= pos["target"]:
                        exit_px, outcome = pos["target"], "tp"
                else:
                    if high[i] >= pos["stop"]:
                        exit_px, outcome = pos["stop"], "sl"
                    elif low[i] <= pos["target"]:
                        exit_px, outcome = pos["target"], "tp"
                if exit_px is None and i - pos["entry_i"] >= cfg.max_hold_bars:
                    exit_px, outcome = df["close"].iloc[i], "time"
                if exit_px is not None:
                    slip = self.slippage_pct * exit_px
                    if pos["direction"] == "long":
                        pnl_per_unit = exit_px - slip - entry_px
                    else:
                        pnl_per_unit = entry_px - (exit_px + slip)
                    r_multiple = pnl_per_unit / risk_per_unit if risk_per_unit > 0 else 0.0
                    fee_cost = 2 * self.fees_pct * entry_px * pos["units"]
                    pnl = r_multiple * pos["risk_amount"] - fee_cost
                    equity += pnl
                    trades.append(
                        {
                            "direction": pos["direction"],
                            "entry_index": pos["entry_i"],
                            "entry_time": df.index[pos["entry_i"]],
                            "exit_index": i,
                            "exit_time": df.index[i],
                            "entry": entry_px,
                            "exit": float(exit_px),
                            "stop": pos["stop"],
                            "target": pos["target"],
                            "outcome": outcome,
                            "r_multiple": float(r_multiple),
                            "pnl": float(pnl),
                            "equity_after": float(equity),
                        }
                    )
                    position = None
                equity_curve[i] = equity
                continue

            if pending is not None:
                sig = pending
                if sig.direction == "long":
                    if low[i] <= sig.stop:
                        pending = None
                    elif low[i] <= sig.entry:
                        fill = min(sig.entry, df["open"].iloc[i])
                        position = self._open(sig, fill, i, equity)
                        pending = None
                else:
                    if high[i] >= sig.stop:
                        pending = None
                    elif high[i] >= sig.entry:
                        fill = max(sig.entry, df["open"].iloc[i])
                        position = self._open(sig, fill, i, equity)
                        pending = None
                if pending is not None and i > pending_deadline:
                    pending = None

            if position is None and pending is None and i in by_confirm:
                for sig in by_confirm[i]:
                    if sig.direction == "long" and low[i] <= sig.entry and low[i] > sig.stop:
                        fill = min(sig.entry, df["open"].iloc[i])
                        position = self._open(sig, fill, i, equity)
                        break
                    if sig.direction == "short" and high[i] >= sig.entry and high[i] < sig.stop:
                        fill = max(sig.entry, df["open"].iloc[i])
                        position = self._open(sig, fill, i, equity)
                        break
                    pending = sig
                    pending_deadline = i + 10
                    break

        eq = pd.Series(equity_curve, index=df.index, name="equity")
        trades_df = pd.DataFrame(trades)
        return self._metrics(trades_df, eq)

    def _open(self, sig: TradeSignal, fill: float, i: int, equity: float) -> dict:
        risk_amount = equity * self.risk_per_trade
        units = risk_amount / abs(fill - sig.stop) if abs(fill - sig.stop) > 0 else 0.0
        return {
            "direction": sig.direction,
            "entry": float(fill),
            "stop": float(sig.stop),
            "target": float(sig.target),
            "entry_i": i,
            "units": float(units),
            "risk_amount": float(risk_amount),
        }

    def _metrics(self, trades_df: pd.DataFrame, equity: pd.Series) -> BacktestResult:
        if trades_df.empty:
            return BacktestResult(trades_df, equity, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        r = trades_df["r_multiple"]
        wins = r[r > 0]
        losses = r[r <= 0]
        gross_win = float(wins.sum())
        gross_loss = float(-losses.sum())
        pf = gross_win / gross_loss if gross_loss > 0 else float("inf") if gross_win > 0 else 0.0
        ret = equity.pct_change().dropna()
        sharpe = float(ret.mean() / ret.std() * np.sqrt(252 * 26)) if ret.std() > 0 else 0.0
        roll_max = equity.cummax()
        dd = float(((equity / roll_max) - 1.0).min())
        return BacktestResult(
            trades=trades_df,
            equity=equity,
            n_trades=len(trades_df),
            win_rate=float((r > 0).mean()),
            profit_factor=float(pf),
            expectancy_r=float(r.mean()),
            max_drawdown=dd,
            total_r=float(r.sum()),
            sharpe=sharpe,
        )
