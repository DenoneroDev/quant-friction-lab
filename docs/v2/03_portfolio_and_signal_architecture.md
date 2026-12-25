# 03 – Portfolio- & Signal-Architektur (Pre-Registration, BTCJumper v2)

> **Kernfrage:** Wie definieren wir eine **radikal schlanke, doppel-vol-freie, ML-freie Trend-Allokation** mit höchstens **4 freien Kernparametern**, die bei **`10.000 €`** sauber auf reale Ordergrößen abbildet – und welche Kandidaten werden **vor** dem ersten Backtest verbindlich eingefroren?

**Dokumenten-Status:** Verbindliche Pre-Registration (Entwurf vor Phase-0-Faktenprüfung). Alle Standardparameter werden hiermit **vor** Kontakt mit Track 1 oder Track 2 eingefroren; nachträgliches Tuning ist verboten.

---

## 1. Signal-Engine: Schlankes Multi-Horizont-Trend-Ensemble (`K = 3`, ML-frei)

### Warum `K = 3` und *nicht* `K = 4`?
- **Breite Abdeckung** über kurz-, mittel- und langfristige Trends ohne einzelne `SMA-50`-Klippe wie in v1.
- **Grobstufige Allokation (`0 / 1/3 / 2/3 / 1`)** reduziert Mikro-Rebalancings und Fixgebühr-Drain bei `10.000 €` deutlich gegenüber `4` Stufen (`0 / 25 / 50 / 75 / 100 %`).

### Exakte Gleichungen je Risiko-Asset $i \in \{\text{EQ\_WORLD}, \text{GOLD}, \text{BTC}\}$

Sei $P_{i,t} = \text{adj\_close\_eur}_{i,t}$ der total-return-adjustierte Schlusskurs in `EUR` am regulären XETRA-Handelstag $t$ (nur Tage mit `is_tradable == True` für XETRA-Serien; keine `is_stale_price`-Verzerrung).

1. **Feste Trend-Horizonte (Parameter #1):**
   $$\mathcal{H} = \{20, 60, 120\} \text{ Handelstage}$$
   *(entspricht ca. 1 Monat, 1 Quartal, 1 Halbjahr; logarithmisch/weit auseinanderliegend).*

2. **Kausaler SMA & Hysterese-Zustand pro Horizont $k \in \mathcal{H}$ (Parameter #2: $h = 0{,}01$):**
   $$\text{SMA}_{i,k,t} = \frac{1}{k} \sum_{j=0}^{k-1} P_{i,t-j}$$
   $$s_{i,k,t} = \begin{cases} 0 & \text{falls } \text{SMA}_{i,k,t} \text{ NaN (Warmup)} \\ 1 & \text{falls } s_{i,k,t-1} = 0 \text{ und } P_{i,t} > (1 + h)\cdot \text{SMA}_{i,k,t} \\ 0 & \text{falls } s_{i,k,t-1} = 1 \text{ und } P_{i,t} < (1 - h)\cdot \text{SMA}_{i,k,t} \\ s_{i,k,t-1} & \text{sonst} \end{cases}$$
   *(Initialzustand $s_{i,k,0} = 0$. Keine Jahres-/Regime-Resets.)*

3. **Streng gleichgewichtetes Ensemble-Signal ($1/K$, keine gelernten Gewichte!):**
   $$S_{i,t} = \frac{1}{3} \sum_{k \in \{20,60,120\}} s_{i,k,t} \;\in\; \left\{0,\; \tfrac{1}{3},\; \tfrac{2}{3},\; 1\right\}$$

**Warmup-Regel:** Solange ein Horizont `NaN` ist (z. B. Tag `1..119` bei `120T`), liefert **nur dieser Teil-Horizont** `0` — keine implizite Rückwärtsskalierung oder Lookahead-Imputation. *(In der Backtest-Auswertung startet die Messperiode erst nach vollem `120T`-Warmup.)*

---

## 2. Risikobudgetierung: Genau **EINE** Volatilitäts-Skalierung (KEINE `1/rv²`-Falle!)

> **Verbotene Doppel-Skalierung:** Niemals Asset-Vol-Target *und* Inverse-Vol-Parity kombinieren (ergäbe $1/\text{rv}_i^2$ und würde `BTC` auf ~1–3 % zerquetschen). Und **`CASH_EUR` ist niemals Teil eines Vol-Parity-Schemas!**

### Gewählte Lösung: **Variante A — Feste Risiko-Buckets × einmaliges Per-Asset-Vol-Scaling**

1. **Feste Risiko-Buckets (nur über die 3 Risiko-Assets, $\sum b_i = 1{,}0$):**
   $$b_{\text{EQ\_WORLD}} = 0{,}40, \qquad b_{\text{GOLD}} = 0{,}40, \qquad b_{\text{BTC}} = 0{,}20$$
   *(Begründung: Klassische Diversifikation mit Aktien & Gold als stabilen Trägern und begrenztem `20 %`-Bucket für hochvolatiles `BTC`. Ablation `M3` prüft dagegen strikte Gleichgewichtung `1/3, 1/3, 1/3`.)*

2. **Realisierte Asset-Volatilität (streng kausal, ohne `is_stale_price`-Tage):**
   $$r^{\log}_{i,t} = \ln\!\left(\frac{P_{i,t}}{P_{i,t-1}}\right), \qquad \text{rv}_{i,t} = \text{std}\!\left(r^{\log}_{i,t-19..t},\; \text{ddof}=1\right) \cdot \sqrt{252}$$
   *(Mindestens `20` gültige Handelstags-Renditen; sonst $\text{rv}_{i,t} = \text{NaN} \Rightarrow$ Asset-Zielgewicht $0{,}0$.)*

3. **Einmalige Vol-Skalierung pro Asset mit hartem No-Leverage-Cap (Parameter #3: $\sigma_{\text{target}} = 0{,}12$):**
   $$\text{scale}_{i,t} = \text{clip}\!\left(\frac{\sigma_{\text{target}}}{\text{rv}_{i,t}},\; 0{,}0,\; \frac{w_{i,\max}}{b_i}\right)$$
   mit festen Portfolio-Obergrenzen $w_{\max} = (0{,}50,\; 0{,}50,\; 0{,}25)$ (entspricht max. `1,25×` Bucket-Aufstockung in ruhigen Märkten!).
   $$w^{\text{raw}}_{i,t} = S_{i,t} \cdot b_i \cdot \text{scale}_{i,t} = S_{i,t} \cdot \min\!\left(b_i \cdot \frac{\sigma_{\text{target}}}{\text{rv}_{i,t}},\; w_{i,\max}\right)$$

   **Rechencheck der typischen Zielgewichte bei $S_{i,t} = 1$ ($\sigma_{\text{target}} = 12\,\%$):**
   - `EQ_WORLD` ($\text{rv} \approx 16\,\%$): $0{,}40 \times \frac{0{,}12}{0{,}16} = \mathbf{30\,\%}$ (bei ruhigem Markt `10 %` → gekappt auf `50 %`).
   - `GOLD` ($\text{rv} \approx 14\,\%$): $0{,}40 \times \frac{0{,}12}{0{,}14} = \mathbf{34\,\%}$ (bei ruhigem Markt → gekappt auf `50 %`).
   - `BTC` ($\text{rv} \approx 55\,\%$): $0{,}20 \times \frac{0{,}12}{0{,}55} = \mathbf{4{,}4\,\%}$ (bei `10.000 €` = `440 €` → **wird bewusst durch `min_order_eur` geprüft!** Siehe Abschnitt 3 — keine verschwiegenen Mikro-Orders!).
   - *(Wichtig: Ein `BTC`-Vol-Target von `12 %` skaliert `BTC` auf ein Risiko, das dem von Aktien/Gold entspricht – deshalb ist das Ergebnis bei `10k €` klein! In Option 1 darf man das nicht nachträglich schminken; exakt diese Konsequenz prüft der Backtest ehrlich gegen `M3` und `B0a`!)*

4. **Portfolio-No-Leverage-Cap & Cash-Residual:**
   Falls $\sum_i w^{\text{raw}}_{i,t} > 1{,}0$, skaliere alle Risiko-Assets proportional auf Summe `1,0`:
   $$w^{\text{target}}_{i,t} = \begin{cases} w^{\text{raw}}_{i,t} / \sum_j w^{\text{raw}}_{j,t} & \text{falls } \sum_j w^{\text{raw}}_{j,t} > 1{,}0 \\ w^{\text{raw}}_{i,t} & \text{sonst} \end{cases}$$
   $$w^{\text{target}}_{\text{CASH\_EUR},t} = 1 - \sum_{i} w^{\text{target}}_{i,t} \;\ge\; 0$$

5. **Verhalten bei extremem Volatilitäts-Schock:** Wenn $\text{rv}_{i,t}$ über Nacht stark steigt (z. B. `EQ_WORLD` von `15 %` auf `45 %`), sinkt $w^{\text{raw}}_{i,t}$ sofort kausal auf ein Drittel – automatische Risikobremse ohne zusätzliche Stop-Loss-Parameter.

---

## 3. Rebalance-Band, `min_order_eur`, `min_weight` & Lot-Size-Logik

*(Alle Schwellen gelten **exakt identisch** im Backtester und im Paper-Engine!)*

| Regel | Eingefrorener Wert | Wirkung |
| --- | --- | --- |
| **Portfolio-Rebalance-Band** (Parameter #4) | **`delta_band = 0,05`** (`5 %` vom Gesamtportfolio = `500 €` bei `10k €`) | Rebalancing für Asset $i$ nur, wenn $\left|w^{\text{target}}_{i,t} - w^{\text{drifted}}_{i,t-1}\right| > \text{delta\_band}$. |
| **Voller Trendbruch (`force_zero_exit`)** | **`True`** bei $S_{i,t} = 0$ | Wenn **alle 3 Horizonte** auf `0` stehen, wird die Position **immer** komplett geschlossen (unabhängig vom `delta_band` und `min_order_eur`, um Reststaub zu vermeiden!). |
| **Mikropositions-Schutz (`min_weight`)** | **`0,05`** (`5 %` = `500 €` bei `10k €`) | Zielgewicht $w^{\text{target}}_{i,t} < 0{,}05$ → setze $0{,}0$ (verhindert lächerliche Kleinst-Einstiege!). |
| **Fixgebühren-Schutz (`min_order_eur`)** | **Option 1: `1.000 €`** (`5,90 €` ≤ `0,59 %`/Seite) · **Option 2: `500 €`** (IBKR `3,00 €` ≤ `0,60 %`/Seite) | **Teil-Order** wird unterdrückt (Bestand bleibt gedriftet stehen), sofern $\left|\Delta \text{EUR}_{i,t}\right| < \text{min\_order\_eur}$. **Ausnahme:** vollständiger Exit bei $S_{i,t} = 0$ (`force_zero_exit`) darf immer ausgeführt werden. |
| **Stückzahl-Rundung (XETRA)** | **`floor(order_eur / open_next_eur)`** | Nur ganze Anteile; Restbetrag verbleibt in `CASH_EUR`. *(Prüfung der Stückpreis-Verträglichkeit in Phase 0: Anteilspreis möglichst `< 150 €`!)* |

### Konkretes Rechenbeispiel bei `10.000 €` (Option 1, XETRA)
- `EQ_WORLD` (`P = 100 €`, `rv = 16 %`):
  - $S = 1/3$ → $w^{\text{raw}} = 10\,\%$ (`1.000 €`) → erfüllt `min_weight = 5 %` und `min_order_eur = 1.000 €` → Kauf `10` Stück (`1.000 €`, Fixfee `5,90 €`).
  - $S = 2/3$ → $w^{\text{raw}} = 20\,\%$ (`2.000 €`) → Δ = `+1.000 €` > `delta_band` (`500 €`) und `≥ min_order_eur` → Nachkauf `10` Stück.
  - $S = 1$ → $w^{\text{raw}} = 30\,\%$ (`3.000 €`) → Nachkauf `10` Stück.
  - Fällt $S$ zurück auf `0` → `force_zero_exit` verkauft alle `30` Stück sofort in `CASH_EUR`.
- `BTC` (`rv = 55 %`, $b_{\text{BTC}} = 0{,}20$, $\sigma_{\text{target}} = 0{,}12$):
  - Bei $S = 1$ ergibt sich $w^{\text{raw}} = 4{,}4\,\%$ (`440 €`) → **`< min_weight (5 %)` → `0 €`!**
  - **Bewusste Architektur-Prüfung (kein Verstecken!):** Genau deshalb zeigt unser Pre-Registration-Design in Abschnitt 4 den ehrlichen Vergleich zwischen `M2` (`b=(0.40, 0.40, 0.20)`, `sigma_target=12%` → `BTC` wird in Hoch-Vol-Phasen stark reduziert/ausgeschlossen) und **`M3` (Equal-Buckets `1/3, 1/3, 1/3`, höheres `BTC`-Risiko)**! Sollte `BTC` im `10k`-Portfolio unter `min_weight` dauerhaft verhungern, wird das als Befund offen berichtet – **nicht** rückwirkend hingebogen.

*(Übersicht der genau **4 freien Kernparameter** von `M2`: (1) Horizont-Set $\mathcal{H}=\{20,60,120\}$, (2) Hysterese $h=1{,}0\,\%$, (3) Ziel-Volatilität $\sigma_{\text{target}}=12\,\%$ [Skalierungsparameter, kein Sharpe-Plateau!], (4) Rebalance-Band $\text{delta\_band}=5\,\%$. Alle anderen Größen — `b_i`, `w_max`, `min_order_eur`, `min_weight`, `rv_20` — sind strukturelle bzw. kostenbedingte Konstanten.)*

---

## 4. Pre-Registration: Verbindliche Kandidaten- & Ablations-Matrix

**Fixes Experiment-Budget:** Genau **7** vorab definierte Strategien/Benchmarks – **kein einziger zusätzlicher Versuch vor dem Holdout!**

| ID | Beschreibung | Horizonte $\mathcal{H}$ | Buckets $b$ | $\sigma_{\text{target}}$ | Zweck |
| --- | --- | :---: | :---: | :---: | --- |
| **`B0a`** | Static Buy & Hold (`40/40/20`, jährliches Rebalancing, **steuerstundend**) | — | `(0.40, 0.40, 0.20)` | — | Standard-Passiv-Referenz |
| **`B0b`** | **Vol-Matched Buy & Hold + `€STR`-Cash** *(exakt auf realisierte OOS-Volatilität von `M2` skaliert)* | — | `(0.40, 0.40, 0.20)` | matched zu `M2` | Pflicht-Gegenprobe gegen „Cash-Trick“ bei MaxDD |
| **`B1`** | `100 % CASH_EUR` (`€STR`-Verzinsung) | — | — | `0 %` | Risikofreie Nulllinie |
| **`v1-R2`** | Erbe aus BTCJumper v1 (nur `BTC`, `SMA 50 ±1 %`, `σ_target = 30 %`, Band `0,10`) | `{50}` | `(0, 0, 1.0)` | `30 %` | Vergleich ggü. Einzel-Asset v1 |
| **`M1`** | Single-Horizon Multi-Asset | `{60}` | `(0.40, 0.40, 0.20)` | `12 %` | Ablation: bringt Multi-Horizont (`M2`) wirklich Stabilität? |
| **`M2`** | **Primärkandidat: Multi-Horizont Trend-Ensemble Multi-Asset** | **`{20, 60, 120}`** | **`(0.40, 0.40, 0.20)`** | **`12 %`** | Hauptsystem (Option 1 primär, Option 2 Vergleich) |
| **`M3`** | Einzige Gewichts-Ablation: Equal-Buckets Multi-Horizont | `{20, 60, 120}` | `(1/3, 1/3, 1/3)` | `12 %` | Prüft, ob höheres `BTC`-Gewicht (und `min_weight`-Überwindung) risiko-adjustiert hilft |

*(Track 1 `2005–2024` läuft ohne `BTC`: dort werden die Buckets auf `(0.50, 0.50)` für `EQ_WORLD` (`SPY`) und `GOLD` (`GLD`) normiert; `v1-R2` und `M3` entfallen in Track 1.)*

---

## Offene Risiken & bewusste Trade-offs

- **Starke `BTC`-Reduktion bei `sigma_target = 12 %` & `min_weight = 5 %`:** In typischen `50–65 %`-Vol-Phasen landet `BTC` unter `M2` bei `~3,7–4,8 %` (`< 5 %` → `0 %`). Das schützt zwar zuverlässig vor Krypto-Drawdowns, kann `M2` aber faktisch in ein `EQ_WORLD + GOLD`-System verwandeln (`M3` macht diesen Effekt transparent).
- **Whipsaw bei abrupten V-Reversals:** Ein `20/60/120`-System steigt nach scharfen Crashs nur verzögert wieder ein und verpasst typischerweise die ersten `10–20 %` einer V-Erholung.
- **Drei-Horizont-Verlust in Seitwärtsjahren:** In trendlosen Chop-Märkten wechselt insbesondere der `20T`-Horizont öfter um seinen `SMA` – die Kombination aus `h = 1,0 %`, `delta_band = 5 %` und `min_order_eur = 1.000 €` begrenzt die Kosten, garantiert aber keine positive Seitwärtsrendite.
- **Starrer `40/40/20`-Split:** Die festen Buckets sind bewusst unoptimiert, nutzen aber keine dynamische Korrelationsschätzung (dafür frei von Schätzfehlern und Overfitting).
