"""Lance le serveur TTrades pour MetaTrader 5.

    python run_server.py
    python run_server.py --port 8888 --learn-interval-min 240 --learn-trials 30
"""
from ttrades.server import TTradesServer

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Serveur TTrades <-> MetaTrader 5")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8888)
    p.add_argument("--min-bars", type=int, default=300,
                   help="nombre minimum de bougies avant de produire des signaux")
    p.add_argument("--learn-interval-min", type=int, default=360,
                   help="interval entre deux re-optimisations walk-forward par symbole")
    p.add_argument("--learn-trials", type=int, default=20)
    p.add_argument("--learn-folds", type=int, default=3)
    args = p.parse_args()

    TTradesServer(
        host=args.host,
        port=args.port,
        min_bars=args.min_bars,
        learn_interval_minutes=args.learn_interval_min,
        learn_trials=args.learn_trials,
        learn_folds=args.learn_folds,
    ).serve_forever()
