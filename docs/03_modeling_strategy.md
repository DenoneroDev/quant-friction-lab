# 03 – Modellierungsstrategie (vom Einfachen zum Komplexen)

> **Grundprinzip:** Komplexität ist eine Schuld. Jede höhere Modellstufe darf nur überleben, wenn sie die einfachere Stufe **Out-of-Sample nach Kosten** schlägt – ohne mehr Parameter-Glück zu kaufen.

---

## 1. Stufenplan im Überblick

```text
Stufe 0: Benchmarks        (B0: BTC Buy & Hold,  B1: Cash 0 %)
   ↓
Stufe 1: Regel-Baselines   (R1: Regime-Trendfilter,  R2: Vol-Targeted Trend)
   ↓   [Woche-1-Checkpoint: Hat langsames Trend-/Risikomanagement überhaupt Substanz?]
Stufe 2: Meta-Labeling ML  (R1 als Primär-Signal  ×  L2-LogReg → flaches LightGBM)
```

---

## 2. Stufe 0 – Benchmarks

- **`B0` – BTC Spot Buy & Hold:** 100 % ab Start investiert (einmaliger Taker-Einstieg). Das ist der Gegner, an dem sich Risiko und Drawdown messen lassen müssen.
- **`B1` – Cash (0 %):** Keine Rendite, 0 % Drawdown, 0 € Gebühren. Trivialgrenze: Jede Strategie unter 0 % CAGR ist schlechter als nichts tun.

---

## 3. Stufe 1 – Einfache regelbasierte Baselines

Bevor irgendein ML-Modell trainiert wird, prüfen wir zwei extrem einfache Hypothesen mit **maximal 1–2 festen Parametern** (kein breites Grid-Search!).

### `R1` – Regime-Trendfilter
- **Logik:** Langfristige BTC-Crashs passieren typischerweise unterhalb eines mittelfristigen gleitenden Durchschnitts.
- **Regel (fest, nicht optimiert):**
  - Long (`w_t = 1`), wenn `close_t > SMA(N)_t` (Start-Hypothese: **`N = 50`** auf `1D`, als Vergleichs-Check einmal `N = 100` – nicht 50 Werte durchsuchen!).
  - Flat/Cash (`w_t = 0`), sonst.
- **Gegen teures Whipsaw (Seitwärts-Geflacker):** Optional ein fester **Hysterese-Puffer** von ±1 % (`Entry > 1,01 * SMA`, `Exit < 0,99 * SMA`) oder 2-Tage-Bestätigung. So werden unnötige 30–60 bps Roundtrips im Chop vermieden.

### `R2` – Volatility-Targeted Trend
- **Logik:** BTC hat extrem schwankende Volatilität (25 % bis > 100 % p.a.). Ein festes 100 %-Engagement nimmt in Panikphasen ein Vielfaches des normalen Risikos.
- **Regel:**
  $$w_t = \begin{cases} \text{clip}\!\left(\dfrac{\sigma_{\text{target}}}{\hat{\sigma}_{20,t}},\; 0,\; 1\right) & \text{wenn } R1_t = 1 \\ 0 & \text{sonst} \end{cases}$$
  - Startwert: $\sigma_{\text{target}} = 30\,\%$ p.a. (Obergrenze `1.0`, da Spot ohne Hebel!).
  - **Rebalancing-Band:** Position nur anpassen, wenn $|w_t - w_{t-1}^{\text{drifted}}| > 0{,}10$ (10 %-Punkte). Ohne Band fressen tägliche Mini-Anpassungen unnötige Taker-Gebühren.

**Was wir aus Stufe 1 lernen:**
- Liefert schon ein simpler Trend-/Vol-Filter deutliche Drawdown-Reduktion nach Kosten?
- Wenn `R1`/`R2` in Crashs (z. B. 2022) Kapital schützt, im Chop aber verblutet, kennen wir genau das Problem, das Stufe 2 (als Cash-Filter) lösen soll – *nicht* blind „Preis vorhersagen“.

---

## 4. Stufe 2 – Einfaches Supervised ML als Meta-Labeling

### Was ist Meta-Labeling (verständlich erklärt)?
Statt einem ML-Modell die extrem schwere Frage zu stellen *„Steigt oder fällt BTC morgen?“*, teilen wir das Problem in zwei Aufgaben:
1. **Primär-Modell (`R1`):** Gibt die Richtung/Gelegenheit vor – *„Wir befinden uns im Aufwärtstrend → Long-Kandidat.“*
2. **Sekundär-Modell (ML-Filter):** Schätzt nur noch eine Wahrscheinlichkeit:
   $$p_t = P(\text{Long-Trade lohnt sich nach Kosten} \mid X_t)$$
3. **Regime-Flat-Abbildung:** Ist $p_t < \tau$ (z. B. fester Schwellenwert $\tau = 0{,}55$), bleiben wir **Flat / Cash (`0`)**. So kann das Modell z. B. bei überhitztem Funding, extremem Volumen oder Vol-Stress rechtzeitig aus dem Markt gehen, ohne je selbst gegen den Trend zu wetten.

**Sizing gegen Churn:** Diskrete Stufen statt nervöser Feinjustierung:
- Start-Variante (binär): `w_t = 1.0` falls `R1 == 1` und $p_t \ge \tau$, sonst `0.0`.
- Optional (3-stufig, falls stabil): `< 0.50 → 0.0`, `0.50–0.65 → 0.5`, `> 0.65 → 1.0`.

*(Hinweis zur Wahrscheinlichkeits-Qualität: Wenn wir $\tau = 0{,}55$ nutzen, muss `predict_proba` im Train-Fold halbwegs kalibriert sein – deshalb immer Brier-Score / Kalibrierung grob prüfen und den Output nicht mit Gewissheit verwechseln.)*

### Modell-Reihenfolge (stark regularisiert!)

| Schritt | Modell | Hyperparameter-Leitplanken | Zweck |
| --- | --- | --- | --- |
| **2a** | **L2-Logistische Regression** (`Pipeline` mit `StandardScaler` im Fold) | Konservatives `C` (z. B. `0.1` bis `1.0`), `class_weight=None` (oder vorsichtig testen) | **Erste ML-Messlatte.** Voll interpretierbare Feature-Gewichte – sofort sichtbar, ob Gewichte ökonomisch Sinn ergeben. |
| **2b** | **Stark beschränktes LightGBM** | `max_depth=2` oder `3`, `num_leaves=4..7`, `min_child_samples=50`, `colsample_bytree=0.7`, `subsample=0.8`, hohe `reg_lambda`, kleine `n_estimators` (`50..150`) + `learning_rate=0.03..0.05` | Prüft, ob einfache **nichtlineare Interaktionen** (z. B. *hohes Funding × hohe Volatilität*) die LogReg Out-of-Sample schlagen. |

**Warum so stark beschränkt?** Ohne enge Grenzen merkt sich ein Gradient-Boosting-Baum schlicht einzelne historische BTC-Tage (z. B. „März 2020“ oder „Nov. 2022“) statt robuster Muster.

---

## 5. Labeling-Strategie (die Zielvariable $y_t$)

### Warum naives `sign(Return_{t+1})` scheitert
Ein 1-Tage-Richtungslabel bestraft Positionen, die +0,2 % steigen, obwohl ein Roundtrip **0,30–0,60 % kostet**. Das Modell optimiert auf kurzfristiges Rauschen und produziert extremen, gebührenfressenden Turnover.

### MVP-Startlabel: Kostenbereinigtes H-Tage-Forward-Label
Passend zu einem Swing-Horizont wählen wir **`H = 10` Tage** auf `1D` (Alignment strikt wie im Backtest: Entry bei `Open_{t+1}`, Exit bei `Open_{t+1+H}`):

$$r_{t}^{\text{fwd}} = \frac{\text{Open}_{t+1+H}}{\text{Open}_{t+1}} - 1$$

$$y_t = \begin{cases} 1 & \text{wenn } r_{t}^{\text{fwd}} > c_{\text{RT}} + \text{Puffer} \quad (\text{z. B. } > 1{,}5\,\%) \\ 0 & \text{sonst} \end{cases}$$

- **Vorteil:** Sofort nachvollziehbar, keine versteckten Intrabar-Annahmen, berücksichtigt direkt Kosten + Sicherheitsmarge.

### Optionale Verfeinerung (erst nach funktionierendem MVP): Triple-Barrier-Labeling
Wenn das Forward-Label stabil läuft, kann **Triple-Barrier** getestet werden – jede Position bekommt drei Barrieren relativ zum Entry `Open_{t+1}`:
- **Obere Barriere (Take Profit):** $+2{,}5 \cdot \text{ATR}_{20}$ → `y = 1`
- **Untere Barriere (Stop Loss):** $-1{,}5 \cdot \text{ATR}_{20}$ → `y = 0`
- **Vertikale Barriere (Zeitlimit):** `H = 10` Tage → `y = 1`, falls Rendite nach Kosten $> 0$, sonst `0`

> **Achtung – Label-Overlap & Purging:** Sowohl das 10-Tage-Forward-Label als auch Triple-Barrier nutzen zukünftige Preise über bis zu **10 Tage**. Ein Label am Ende des Trainingszeitraums (z. B. `2021-12-28`) schaut also bereits in den Testzeitraum `2022-01` hinein! Deshalb sind an **jeder** Fold-Grenze zwingend **Purging & Embargo** nötig (15 Tage Lücke, definiert in [04_backtest_and_validation.md](04_backtest_and_validation.md)).

---

## 6. Explizit ausgeschlossen im MVP

- **Deep Learning (LSTM, Transformer, CNN):** Bei ~3.000 Daily-Bars (~2 Zyklen) mathematisch massiv überparametrisiert.
- **Reinforcement Learning (RL):** Extrem instabil auf nicht-stationären Finanzzeitreihen, extrem anfällig für Reward-Hacking und Hidden-Overfitting.
- **Großes Hyperparameter-Tuning (Optuna mit hunderten Trials):** Erzeugt *Selection Bias* – selbst auf reinem Zufallsrauschen gewinnt der beste von 500 Versuchen.
- **Modell-Ensembles / Stacking:** Erst relevant, wenn einzelne einfache Modelle überhaupt einen bewiesenen Edge zeigen.
