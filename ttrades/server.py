"""Serveur temps reel du modele fractal TTrades pour MetaTrader 5.

Protocole (une ligne, \\n final, localhost uniquement) :

  Requete EA -> Python :
    PING
    REQ|<symbol>|<tf_minutes>|<n>|<epoch,o,h,l,c,v>;<epoch,o,h,l,c,v>;...

  Reponse Python -> EA :
    PONG
    SIG|NONE
    SIG|<ACTION>|<entry>|<sl>|<tp>|<signal_id>
    ERR|<message>

  ACTION = BUY_LIMIT | SELL_LIMIT | BUY | SELL  (entry/sl/tp en prix)
  signal_id = epoch de la bougie de confirmation du signal.

Le serveur ne repond un signal que lorsqu'une nouvelle bougie confirmee
vient de produire un setup ; le signal reste actif `entry_valid_bars`
bougies, puis la reponse repasse a NONE (l'EA retire son ordre pendant).
"""
from __future__ import annotations

import socketserver
import threading
import time
from dataclasses import dataclass, field

import pandas as pd

from .strategy import FractalModelConfig, TTradesFractalModel, TradeSignal
from .learning import WalkForwardOptimizer, ParamSpace


@dataclass
class SymbolState:
    symbol: str
    tf_minutes: int
    config: FractalModelConfig = field(default_factory=FractalModelConfig)
    df: pd.DataFrame | None = None
    last_bar_epoch: int = 0
    active_signal: TradeSignal | None = None
    signal_id: int = 0
    valid_until_epoch: float = 0.0
    emitted_ids: set = field(default_factory=set)
    last_learn_epoch: float = 0.0
    learning: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class TTradesServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8888,
        min_bars: int = 300,
        learn_interval_minutes: int = 360,
        learn_trials: int = 20,
        learn_folds: int = 3,
        learn_min_trades: int = 6,
    ):
        self.host = host
        self.port = port
        self.min_bars = min_bars
        self.learn_interval_minutes = learn_interval_minutes
        self.learn_trials = learn_trials
        self.learn_folds = learn_folds
        self.learn_min_trades = learn_min_trades
        self.states: dict[str, SymbolState] = {}
        self._global_lock = threading.Lock()
        self._stop = threading.Event()

    def state_for(self, symbol: str, tf_minutes: int) -> SymbolState:
        key = f"{symbol}|{tf_minutes}"
        with self._global_lock:
            if key not in self.states:
                self.states[key] = SymbolState(symbol=symbol, tf_minutes=tf_minutes)
            return self.states[key]

    # ----- protocole -----

    def handle_line(self, line: str) -> str:
        line = line.strip()
        if not line:
            return "ERR|empty"
        parts = line.split("|")
        kind = parts[0].upper()
        try:
            if kind == "PING":
                return "PONG"
            if kind == "REQ":
                return self._handle_req(parts)
            return f"ERR|unknown:{kind}"
        except Exception as exc:
            return f"ERR|{type(exc).__name__}:{exc}"

    def _handle_req(self, parts: list[str]) -> str:
        if len(parts) != 5:
            return "ERR|bad_req_format"
        _, symbol, tf_min_s, n_s, candle_blob = parts
        tf_minutes = int(tf_min_s)
        state = self.state_for(symbol, tf_minutes)

        rows = []
        for chunk in candle_blob.split(";"):
            if not chunk:
                continue
            f = chunk.split(",")
            if len(f) != 6:
                return "ERR|bad_candle"
            rows.append(
                (int(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[5]))
            )
        rows.sort(key=lambda r: r[0])
        rows = rows[-5000:]

        with state.lock:
            df = pd.DataFrame(
                rows, columns=["epoch", "open", "high", "low", "close", "volume"]
            )
            df.index = pd.to_datetime(df["epoch"], unit="s", utc=True)
            df = df[["open", "high", "low", "close", "volume"]]
            state.df = df
            last_epoch = rows[-1][0]
            fresh_bar = last_epoch > state.last_bar_epoch
            if fresh_bar:
                state.last_bar_epoch = last_epoch
                self._refresh_signals(state, df)

            tf_seconds = tf_minutes * 60
            expired = (
                state.active_signal is None
                or last_epoch
                > state.signal_id + state.config.entry_valid_bars * tf_seconds
            )
            if expired:
                state.active_signal = None
            response = self._format_signal(state) if state.active_signal else "SIG|NONE"
            print(
                f"[{symbol}] {len(rows)} bougies "
                f"(derniere: {df.index[-1]:%Y-%m-%d %H:%M}) -> {response}"
            )
            return response

    def _refresh_signals(self, state: SymbolState, df: pd.DataFrame) -> None:
        if len(df) < self.min_bars:
            return
        model = TTradesFractalModel(state.config)
        signals = model.generate_signals(df)
        n = len(df)
        tf_seconds = state.tf_minutes * 60

        for sig in reversed(signals):
            if sig.confirm_index < n - 2:
                continue
            sid = int(df.index[sig.confirm_index].timestamp())
            if sid in state.emitted_ids:
                continue
            state.emitted_ids.add(sid)
            if len(state.emitted_ids) > 500:
                state.emitted_ids = set(sorted(state.emitted_ids)[-200:])
            state.active_signal = sig
            state.signal_id = sid
            state.valid_until_epoch = (
                df.index[sig.confirm_index].timestamp()
                + state.config.entry_valid_bars * tf_seconds
            )
            return

        if state.active_signal is not None:
            sid = state.signal_id
            still = any(int(df.index[s.confirm_index].timestamp()) == sid for s in signals)
            if not still:
                state.active_signal = None

    def _format_signal(self, state: SymbolState) -> str:
        sig = state.active_signal
        df = state.df
        close = float(df["close"].iloc[-1])
        if sig.direction == "long":
            action = "BUY" if close <= sig.entry else "BUY_LIMIT"
        else:
            action = "SELL" if close >= sig.entry else "SELL_LIMIT"
        return (
            f"SIG|{action}|{sig.entry:.8f}|{sig.stop:.8f}|{sig.target:.8f}|{state.signal_id}"
        )

    # ----- auto-apprentissage de fond -----

    def start_learner(self) -> threading.Thread:
        t = threading.Thread(target=self._learner_loop, daemon=True, name="ttrades-learner")
        t.start()
        return t

    def _learner_loop(self) -> None:
        while not self._stop.wait(30):
            now = time.time()
            with self._global_lock:
                states = list(self.states.values())
            for state in states:
                if state.learning:
                    continue
                if now - state.last_learn_epoch < self.learn_interval_minutes * 60:
                    continue
                with state.lock:
                    df = state.df
                    if df is None or len(df) < 900:
                        continue
                    state.learning = True
                try:
                    cfg = self._learn(state)
                    with state.lock:
                        state.config = cfg
                        state.last_learn_epoch = time.time()
                        state.active_signal = None
                except Exception:
                    with state.lock:
                        state.last_learn_epoch = time.time()
                finally:
                    with state.lock:
                        state.learning = False

    def _learn(self, state: SymbolState) -> FractalModelConfig:
        with state.lock:
            window = state.df.iloc[-4000:]
        opt = WalkForwardOptimizer(
            param_space=ParamSpace(),
            n_folds=self.learn_folds,
            n_trials=self.learn_trials,
            n_refine=10,
            min_trades=self.learn_min_trades,
        )
        result = opt.run(window)
        params = result.get("best_params") or {}
        return FractalModelConfig.from_dict(params) if params else state.config

    # ----- serveur TCP -----

    class _Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(60)
            buf = b""
            while True:
                try:
                    chunk = self.request.recv(65536)
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line:
                        continue
                    response = self.server.logic.handle_line(
                        line.decode("utf-8", errors="replace")
                    )
                    try:
                        self.request.sendall((response + "\n").encode("utf-8"))
                    except OSError:
                        return

    def serve_forever(self):
        learner = self.start_learner()

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        server = Server((self.host, self.port), self._Handler)
        server.logic = self
        print(f"[TTrades] serveur en ecoute sur {self.host}:{self.port}")
        try:
            server.serve_forever()
        finally:
            self._stop.set()
            server.server_close()
            learner.join(timeout=1)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Serveur TTrades pour MetaTrader 5")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8888)
    p.add_argument("--learn-interval-min", type=int, default=360)
    p.add_argument("--learn-trials", type=int, default=20)
    p.add_argument("--learn-folds", type=int, default=3)
    args = p.parse_args()

    srv = TTradesServer(
        host=args.host,
        port=args.port,
        learn_interval_minutes=args.learn_interval_min,
        learn_trials=args.learn_trials,
        learn_folds=args.learn_folds,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
