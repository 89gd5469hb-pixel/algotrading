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

## Temps reel avec MetaTrader 5

Le projet se branche a MetaTrader 5 : un EA MQL5 lit les bougies des 5 paires
(EURUSD, GBPUSD, EURGBP, USDJPY, XAUUSD), le serveur Python analyse avec le
modele fractal et renvoie la decision, l'EA place l'ordre.

### Architecture

```
MetaTrader 5 (EA MQL5)  --socket local TCP-->  Serveur Python (modele TTrades)
   lit les bougies, place les ordres            analyse, signaux, auto-apprentissage
```

### Cote Python

```bash
python run_server.py                 # ecoute sur 127.0.0.1:8888
python run_server.py --port 8888 --learn-interval-min 240
```

Le serveur :
- recoit a chaque cloture de bougie l'historique recent par symbole ;
- ne repond un signal que lorsqu'un setup vient de se confirmer
  (sweep + displacement + FVG), valable `entry_valid_bars` bougies ;
- re-optimise les parametres par symbole toutes les `learn-interval-min` minutes
  (walk-forward en arriere-plan) = auto-apprentissage continu.

### Cote MetaTrader 5

1. Copier `mt5/TTradesFractalEA.mq5` dans `MQL5/Experts/`, compiler dans MetaEditor (F7).
2. Terminal : Outils > Options > Expert Advisors > autoriser le trading algorithmique
   et ajouter `http://127.0.0.1` aux URLs autorisees (requis pour les sockets).
3. Attacher l'EA a n'importe quel graphique : il surveille automatiquement la liste
   `InpSymbols` (entree = noms de symboles de VOTRE broker, ex. XAUUSD ou GOLD).

Parametres principaux de l'EA : `InpTimeframe` (M15 par defaut), `InpBars` (600),
`InpRiskPercent` (1 % par trade, calcul de lot automatique selon la distance de SL),
`InpMagic`, `InpTimerSeconds`.

### Protocole (ligne de texte, \\n final)

```
EA -> Python :  REQ|EURUSD|15|600|<epoch,o,h,l,c,v>;...        (ou PING)
Python -> EA :  SIG|BUY_LIMIT|1.0832|1.0815|1.0866|1736443200  (ou SIG|NONE / PONG / ERR|...)
```

Actions : `BUY_LIMIT`, `SELL_LIMIT` (ordre pendant sur le FVG), `BUY`, `SELL`
(marche, si le prix est deja dans la zone). L'ID de signal permet a l'EA de ne
placer l'ordre qu'une fois et de retirer les pendings expires quand la reponse
passe a `NONE`. Tout reste en local (127.0.0.1) : rien n'est expose sur le reseau.

### Tests

```bash
python tests/test_server.py   # simule un EA : streaming bougie par bougie, signaux, SL/TP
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
