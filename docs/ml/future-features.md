# Features à ajouter — backlog ML

État actuel : **28 features** actives dans `build_features` (features.py).
Les résultats du 2026-04-22 sur 9 jours de data montrent un signal faible. Ce document liste
les indicateurs à ajouter pour enrichir la représentation, par ordre de rapport coût/impact.

**Règle générale :** ne pas sur-ingénierer. Ratio features/samples actuellement ≈ 1.4%.
Au-delà de ~50 features sur 2000 samples, LightGBM overfit. Ajouter par paliers et mesurer.

---

## Tier 1 — Gratuit (données déjà dans les parquets)

À implémenter directement dans `src/gamma_exposure/ml/features.py`.
Aucun changement côté collector.

| # | indicateur | formule | ce qu'il capture |
|:-:|:--|:--|:--|
| 1 | `basis_perp` | `(mark_price - index_price) / index_price` | Premium/discount du perp = pression directionnelle court terme. Basis positive = bulls leveraged |
| 2 | `funding_divergence` | `current_funding - funding_8h / 8` | Accélération du funding — signal précoce d'un changement de positionnement |
| 3 | `call_oi` / `put_oi` séparés | directement depuis parquet | Actuellement seul le ratio est utilisé. L'absolu + leurs deltas dit si ce sont les calls ou les puts qui bougent |
| 4 | `volume_z` | `(volume - rolling_mean_288) / rolling_std_288` | Pic de volume = conviction sur un move |
| 5 | `true_range` | `(high - low) / close` | Activité intra-bar — proxy de volatilité immédiate |
| 6 | `close_loc` | `(close - low) / (high - low)` | Où close dans la bougie = pression fin de barre (1 = bullish, 0 = bearish) |
| 7 | `gex_per_oi` | `total_gex / (total_call_oi + total_put_oi)` | Gamma par unité d'OI — normalise le GEX par la taille du marché |
| 8 | `n_instruments` | direct (déjà en data, pas utilisé) | Nombre de strikes actifs — proxy de diversification / intérêt |

**Impact estimé : +3 à +7 points d'accuracy** sur `direction`.
Priorité la plus élevée — coût quasi nul, pas besoin d'attendre.

---

## Tier 2 — Upgrade collector léger (1-2h de dev)

Nécessite d'ajouter quelques agrégations dans le collector options, à partir de la chain
qui est déjà récupérée.

| # | indicateur | ce qu'il capture |
|:-:|:--|:--|
| 9 | **ATM IV** (1d, 7d, 30d) | Niveau de volatilité implicite — "température" du marché options |
| 10 | **25-delta skew** (1d, 7d, 30d) | `IV_put_25Δ - IV_call_25Δ`. Positif = peur de la baisse. **Changements de skew** sont prédictifs |
| 11 | **Term structure** | `IV_front / IV_back`. Contango = marché calme, backwardation = stress immédiat |
| 12 | **Dollar gamma per strike (top 5)** | Concentration du gamma. Si 80% est sur 1 strike → magnet effect fort |
| 13 | **Vanna** (total) | `∂²V/∂S∂σ` — réactivité du delta aux changements de vol. Amplifie les moves quand IV bouge |
| 14 | **Charm** (total) | `∂Δ/∂t` — décroissance du delta dans le temps. Compte pour expi proches |

**Impact estimé : +5 à +10 points**.
Le **skew** seul est historiquement l'un des meilleurs prédicteurs de direction BTC.
Vanna/charm capturent des effets de flow dealer que gamma seul rate.

---

## Tier 3 — Features dérivées chaînes options (2-4h de dev)

Nécessite de conserver les snapshots de chain complets (déjà collectés en `options_chain`).

| # | indicateur | ce qu'il capture |
|:-:|:--|:--|
| 15 | Put/Call volume ratio (pas OI) | Flux du jour plutôt que stock — plus réactif |
| 16 | Max pain drift | Vitesse à laquelle le max pain bouge. Accélération = rééquilibrage dealer actif |
| 17 | GEX/OI concentration (Gini ou top-3 share) | Marché polarisé sur quelques strikes vs diffus |
| 18 | Wall strength | `gamma_at_call_wall / total_gex`. Un mur "mou" (10%) ne résiste pas, un mur "dur" (40%) est une vraie barrière |
| 19 | Straddle cost ATM | Prix de la straddle = attente de move implicite |
| 20 | Skew par expi (pas agrégé) | Différencier skew court terme (spéculation) vs long terme (structure) |

**Impact estimé : +3 à +5 points**, mais surtout qualité — ces features sont non-redondantes avec le reste.

---

## Tier 4 — Sources externes (dev + API + coût potentiel)

| # | indicateur | source | ce qu'il capture |
|:-:|:--|:--|:--|
| 21 | Funding cross-venue | Binance, Bybit, OKX API | Divergence de funding entre exchanges = flow directionnel anticipé |
| 22 | CVD (Cumulative Volume Delta) | tick data Binance | Pression achat/vente réelle — un des meilleurs signaux court terme |
| 23 | Spot-perp basis ensemble | Coinbase/Binance spot vs perps | Divergence spot/perp = sentiment retail vs institutionnel |
| 24 | On-chain netflows | Glassnode, CryptoQuant | Exchange inflows = pression vente imminente |
| 25 | Stablecoin supply changes | Glassnode | USDT/USDC mint = liquidité entrante |
| 26 | Macro corrélations | Yahoo/FRED | DXY, SPX, TLT — BTC corrélé à ~70% avec tech récemment |

**Impact estimé : +5 à +15 points** mais **complexité élevée**.
À considérer seulement après avoir épuisé T1 + T2.

---

## Ordre d'implémentation recommandé

1. **Tier 1 en entier** — ~1h de dev, zéro nouveau collector. Free lunch du projet.
2. **Tier 2 points 9 + 10** (ATM IV + skew) — ~2h de dev collector, impact majeur. Les autres peuvent attendre.
3. **Attendre 3-4 semaines de data** avant de mesurer l'impact réel de (1) + (2). Sinon on confond bruit et amélioration.
4. **Tier 3 et 4** uniquement si le signal de (1) + (2) est prometteur mais insuffisant.

## À éviter

- Rajouter 20 features d'un coup sur peu de data → overfit garanti
- Features qui dépendent d'info future (forward-leak) → tous les `rolling_*` doivent être strictement passés
- Doublons sémantiques (ex: garder `pcr_oi` **et** `call_oi/put_oi` en même temps sans delta sur les individuels)

## Notes de leak à vérifier au moment de l'implémentation

- `volume_z` avec `rolling_mean_288` : OK tant que la fenêtre est `closed="left"` ou qu'on `shift(1)` après
- `basis_perp` : instantané, pas de leak possible
- Toute feature options agrégée doit utiliser le snapshot au **même timestamp** que la row, pas après
