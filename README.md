# TTrades Fractal Model — auto-apprentissage (Python)

Implémentation du **modèle fractal de TTrades** : structure de marché fractale → prise de liquidité (sweep) → displacement avec FVG → entrée sur mitigation, avec un moteur d'**auto-apprentissage walk-forward** des paramètres.

## Logique du modèle (aucun lookahead)

1. **Fractales** — swing highs / swing lows détectés avec `fractal_length` bougies de chaque côté, **confirmés seulement `length+1` bougies plus tard** (`ttrades/fractals.py`).
2. **Structure** — cassure d'un fractal confirmé par clôture = **BOS** ; cassure en sens inverse = **CHoCH**. Le biais (trend) est long/short/neutre (`ttrades/structure.py`).
3. **Sweep de liquidité** — le prix prend un niveau fractal confirmé en *mèche* puis clôture de l'autre côté (trappe de stops) : setup dans le sens du biais.
4. **Displacement + FVG** — dans les `confirm_bars` bougies suivant le sweep, une bougie de displacement (≥ `displacement_atr` × ATR) laisse un **Fair Value Gap** de taille ≥ `fvg_min_atr` × ATR (`ttrades/displacement.py`).
5. **Entrée** — ordre limite sur la mitigation du FVG (`entry_frac` = 0 → bord proche, 1 → bord profond).
6. **Risque** — SL sous/dessus la mèche de sweep (`sl_buffer_atr`), TP à `rr` pour 1, sortie temps après `max_hold_bars`.

## Auto-apprentissage

`ttrades/learning.py` — optimisation **walk-forward** :
- découpage chronologique en folds (train expansif / test hors-échantillon) ;
- recherche aléatoire dans `ParamSpace` + raffinement local type *hill-climbing* ;
- score = Total R, pénalisé si trop peu de trades ou si drawdown élevé ;
- agrégation des trades **hors-échantillon** → estimation honnête de la performance ;
- `continual_fit()` : ré-optimisation sur fenêtre glissante = boucle d'adaptation continue.

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
# backtest avec les paramètres par défaut
python main.py --symbol BTC-USD --interval 1h --period 720d

# auto-apprentissage walk-forward + backtest final avec les paramètres appris
python main.py --symbol EURUSD=X --interval 1h --period 720d --learn --trials 40 --refine 20

# données locales
python main.py --csv data.csv --learn

# paramètres figés
python main.py --symbol BTC-USD --interval 1h --params best_params.json
```

Sorties : `best_params.json` (paramètres appris + métriques OOS par fold), `trades.csv` (journal des trades).

## Usage programmatique

```python
from ttrades.data import fetch_yfinance
from ttrades.strategy import FractalModelConfig, TTradesFractalModel
from ttrades.backtest import Backtester
from ttrades.learning import ParamSpace, WalkForwardOptimizer

df = fetch_yfinance("BTC-USD", interval="1h", period="720d")

opt = WalkForwardOptimizer(ParamSpace(), n_folds=4, n_trials=40, verbose=True)
result = opt.run(df)
cfg = FractalModelConfig.from_dict(result["best_params"])

res = Backtester(risk_per_trade=0.01).run(df, cfg)
print(res.summary())
```

## Avertissement

Outil de recherche/éducation. Les backtests conservateurs (SL prioritaire, frais, slippage) restent une simplification : pas de gap d'ouverture, pas de rejets de broker, liquidité supposée infinie. Ne pas trader en réel sans validation approfondie.
