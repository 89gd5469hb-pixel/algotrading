"""Pipeline TTrades fractal model : donnees -> signaux -> backtest -> auto-apprentissage.

Exemples :
    python main.py --symbol BTC-USD --interval 1h --period 720d
    python main.py --symbol EURUSD=X --interval 1h --period 720d --learn --trials 40
    python main.py --csv data.csv --learn
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from ttrades.data import fetch_yfinance, load_csv
from ttrades.strategy import FractalModelConfig, TTradesFractalModel
from ttrades.backtest import Backtester
from ttrades.learning import ParamSpace, WalkForwardOptimizer, continual_fit


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TTrades fractal model - auto-apprentissage")
    p.add_argument("--symbol", default="BTC-USD")
    p.add_argument("--interval", default="1h")
    p.add_argument("--period", default="720d")
    p.add_argument("--csv", default=None, help="charger un CSV local au lieu de yfinance")
    p.add_argument("--learn", action="store_true", help="lancer l'optimisation walk-forward")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--refine", type=int, default=20)
    p.add_argument("--min-trades", type=int, default=8)
    p.add_argument("--risk", type=float, default=0.01, help="risque par trade (fraction de l'equity)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--params", default=None, help="JSON de parametres figes (sinon defauts)")
    p.add_argument("--save", default="best_params.json")
    p.add_argument("--trades-out", default="trades.csv")
    return p.parse_args()


def load_data(args) -> pd.DataFrame:
    if args.csv:
        return load_csv(args.csv)
    return fetch_yfinance(args.symbol, interval=args.interval, period=args.period)


def main() -> None:
    args = parse_args()
    df = load_data(args)
    print(f"Donnees: {len(df)} bougies  [{df.index[0]} -> {df.index[-1]}]")

    bt = Backtester(risk_per_trade=args.risk)

    if args.learn:
        space = ParamSpace()
        opt = WalkForwardOptimizer(
            param_space=space,
            n_folds=args.folds,
            n_trials=args.trials,
            n_refine=args.refine,
            min_trades=args.min_trades,
            risk_per_trade=args.risk,
            seed=args.seed,
            verbose=True,
        )
        result = opt.run(df)
        print("\n===== WALK-FORWARD =====")
        print(json.dumps(result.get("oos", {}), indent=2))
        if result.get("status") == "ok":
            params = result["best_params"]
            print("Meilleurs parametres (hors-echantillon):")
            print(json.dumps(params, indent=2))
            opt.save(args.save, result)
            print(f"Parametres sauvegardes -> {args.save}")

            cfg = FractalModelConfig.from_dict(params)
            res = bt.run(df, cfg)
            print("\n===== BACKTEST FINAL (parametres appris, tout l'historique) =====")
            print(json.dumps(res.summary(), indent=2))
            res.trades.to_csv(args.trades_out, index=False)
            print(f"Trades sauvegardes -> {args.trades_out}")
        else:
            print(result)
    else:
        params = json.loads(open(args.params).read()) if args.params else {}
        cfg = FractalModelConfig.from_dict(params)
        print(f"\nParametres: {cfg}")
        res = bt.run(df, cfg)
        print("\n===== BACKTEST =====")
        print(json.dumps(res.summary(), indent=2))
        res.trades.to_csv(args.trades_out, index=False)
        print(f"Trades sauvegardes -> {args.trades_out}")

        print("\n===== AUTO-APPRENTISSAGE CONTINU (fenetre glissante) =====")
        adapted = continual_fit(df, space=ParamSpace(), n_trials=max(10, args.trials // 2), seed=args.seed)
        print("Config adaptée:", adapted)
        res2 = bt.run(df, adapted)
        print(json.dumps(res2.summary(), indent=2))


if __name__ == "__main__":
    main()
