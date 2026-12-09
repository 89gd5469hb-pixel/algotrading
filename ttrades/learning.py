"""Auto-apprentissage de la strategie : optimisation walk-forward.

Principe :
  - le dataset est decoupe en fenetres temporelles successives (aucun melange futur/passe) ;
  - sur chaque fenetre, les parametres sont optimises sur le sous-ensemble TRAIN
    (recherche aleatoire + raffinement local type hill-climbing) ;
  - le meilleur jeu de parametres est evalue hors-echantillon sur TEST ;
  - les resultats TEST aggregates donnent une estimation honnete de la performance
    et le jeu final est celui qui generalise le mieux hors-echantillon.

`continual_fit` permet de re-optimiser periodiquement sur la fenetre glissante
la plus recente : c'est la boucle d'auto-apprentissage a l'usage.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from .backtest import Backtester
from .strategy import FractalModelConfig

INT_PARAMS = {"fractal_length", "confirm_bars", "max_hold_bars", "max_lookback_fractals"}


@dataclass
class ParamSpace:
    fractal_length: tuple = (2, 6)
    fvg_min_atr: tuple = (0.1, 0.8)
    displacement_atr: tuple = (0.4, 2.0)
    confirm_bars: tuple = (4, 14)
    entry_frac: tuple = (0.0, 1.0)
    sl_buffer_atr: tuple = (0.1, 1.0)
    rr: tuple = (1.0, 4.0)
    max_hold_bars: tuple = (20, 120)

    def sample(self, rng: random.Random) -> dict:
        out = {}
        for f in fields(self):
            lo, hi = getattr(self, f.name)
            if f.name in INT_PARAMS:
                out[f.name] = rng.randint(int(lo), int(hi))
            else:
                out[f.name] = round(rng.uniform(float(lo), float(hi)), 4)
        return out

    def mutate(self, values: dict, rng: random.Random, scale: float = 0.25) -> dict:
        out = dict(values)
        keys = [f.name for f in fields(self)]
        for k in rng.sample(keys, k=max(1, len(keys) // 3)):
            lo, hi = getattr(self, k)
            span = (float(hi) - float(lo)) * scale
            v = float(out[k]) + rng.uniform(-span, span)
            v = min(max(v, float(lo)), float(hi))
            out[k] = int(round(v)) if k in INT_PARAMS else round(v, 4)
        return out


@dataclass
class FoldResult:
    fold: int
    train_range: tuple
    test_range: tuple
    best_params: dict
    train_score: float
    oos_metrics: dict


class WalkForwardOptimizer:
    def __init__(
        self,
        param_space: ParamSpace | None = None,
        n_folds: int = 4,
        test_fraction: float = 0.25,
        n_trials: int = 40,
        n_refine: int = 20,
        min_trades: int = 8,
        risk_per_trade: float = 0.01,
        seed: int = 42,
        verbose: bool = False,
    ):
        self.space = param_space or ParamSpace()
        self.n_folds = n_folds
        self.test_fraction = test_fraction
        self.n_trials = n_trials
        self.n_refine = n_refine
        self.min_trades = min_trades
        self.risk_per_trade = risk_per_trade
        self.seed = seed
        self.verbose = verbose
        self.fold_results: list[FoldResult] = []

    def fitness(self, metrics: dict) -> float:
        score = metrics["total_r"]
        if metrics["n_trades"] < self.min_trades:
            score *= 0.1
        score -= 2.0 * abs(min(metrics["max_drawdown"], 0.0))
        if metrics["profit_factor"] == float("inf"):
            score = score
        return score

    def _optimize_window(self, window: pd.DataFrame, rng: random.Random, tag: str) -> tuple[dict, float]:
        bt = Backtester(risk_per_trade=self.risk_per_trade)
        best_params = None
        best_score = -1e18
        tried: list[dict] = []

        for t in range(self.n_trials):
            params = self.space.sample(rng)
            cfg = FractalModelConfig.from_dict(params)
            try:
                res = bt.run(window, cfg)
            except Exception:
                continue
            metrics = res.summary()
            score = self.fitness(metrics)
            tried.append({**params, "_score": score, "_trades": metrics["n_trades"]})
            if score > best_score:
                best_score, best_params = score, params

        if best_params is not None:
            for t in range(self.n_refine):
                params = self.space.mutate(best_params, rng)
                cfg = FractalModelConfig.from_dict(params)
                try:
                    res = bt.run(window, cfg)
                except Exception:
                    continue
                metrics = res.summary()
                score = self.fitness(metrics)
                if score > best_score:
                    best_score, best_params = score, params

        return best_params or {}, best_score

    def run(self, df: pd.DataFrame) -> dict:
        rng = random.Random(self.seed)
        n = len(df)
        if n < 600:
            raise ValueError("Fournir au moins ~600 bougies pour le walk-forward.")
        fold_size = n // (self.n_folds + 1)
        if fold_size < 200:
            raise ValueError("Fenetres trop courtes : reduire n_folds ou ajouter de donnees.")

        oos_r: list[float] = []
        bt = Backtester(risk_per_trade=self.risk_per_trade)
        self.fold_results = []

        for k in range(self.n_folds):
            train_end = fold_size * (k + 1)
            test_end = min(n, fold_size * (k + 2))
            train = df.iloc[:train_end]
            test = df.iloc[train_end:test_end]
            if len(test) < 50:
                break
            params, score = self._optimize_window(train, rng, f"fold{k}")
            if not params:
                continue
            cfg = FractalModelConfig.from_dict(params)
            res = bt.run(test, cfg)
            metrics = res.summary()
            self.fold_results.append(
                FoldResult(
                    fold=k,
                    train_range=(str(train.index[0]), str(train.index[-1])),
                    test_range=(str(test.index[0]), str(test.index[-1])),
                    best_params=params,
                    train_score=round(score, 4),
                    oos_metrics=metrics,
                )
            )
            oos_r.extend(res.trades["r_multiple"].tolist() if not res.trades.empty else [])
            if self.verbose:
                print(f"[fold {k}] train_score={score:.2f} oos={metrics}")

        if not self.fold_results:
            return {"status": "no_valid_fold", "best_params": None, "oos": {}}

        if oos_r:
            arr = np.array(oos_r)
            wins, losses = arr[arr > 0], arr[arr <= 0]
            pf = wins.sum() / -losses.sum() if losses.sum() < 0 else float("inf")
            oos = {
                "n_trades": int(len(arr)),
                "win_rate": round(float((arr > 0).mean()), 4),
                "profit_factor": round(float(pf), 4) if np.isfinite(pf) else None,
                "total_r": round(float(arr.sum()), 4),
                "expectancy_r": round(float(arr.mean()), 4),
            }
            stable = [f for f in self.fold_results if f.oos_metrics["n_trades"] >= max(3, self.min_trades // 2)]
            best = max(stable or self.fold_results, key=lambda f: f.oos_metrics["total_r"])
            best_params = best.best_params
            best_fold = best.fold
        else:
            oos = {"n_trades": 0, "warning": "aucun trade hors-echantillon : augmenter l'historique ou assouplir les filtres"}
            best = max(self.fold_results, key=lambda f: f.train_score)
            best_params = best.best_params
            best_fold = best.fold

        return {
            "status": "ok",
            "best_params": best_params,
            "best_fold": best_fold,
            "oos": oos,
            "folds": [
                {
                    "fold": f.fold,
                    "train_range": f.train_range,
                    "test_range": f.test_range,
                    "train_score": f.train_score,
                    "oos": f.oos_metrics,
                    "params": f.best_params,
                }
                for f in self.fold_results
            ],
        }

    def save(self, path: str, result: dict) -> None:
        with open(path, "w") as fh:
            json.dump(result, fh, indent=2, default=str)


def continual_fit(
    df: pd.DataFrame,
    space: ParamSpace | None = None,
    window_size: int = 4000,
    n_trials: int = 30,
    seed: int = 7,
) -> FractalModelConfig:
    """Boucle d'auto-apprentissage a l'usage : re-optimise sur la fenetre glissante recente.

    En production, appeler a chaque nouvelle donnee (ou a intervalle fixe) :
        cfg = continual_fit(df_all)   # df_all = historique mis a jour
        signals = TTradesFractalModel(cfg).generate_signals(df_all)
    """
    recent = df.iloc[-window_size:]
    opt = WalkForwardOptimizer(
        param_space=space or ParamSpace(),
        n_folds=2,
        n_trials=n_trials,
        n_refine=10,
        min_trades=5,
        seed=seed,
    )
    result = opt.run(recent)
    params = result.get("best_params") or {}
    if not params:
        return FractalModelConfig()
    return FractalModelConfig.from_dict(params)
