# 04 – Backtest-Logik, Validierung & Kill-Kriterien

> **Grundsatz:** Ein Backtest ist kein Beweis, dass eine Strategie funktioniert – er ist ein Werkzeug, um **schlechte Ideen möglichst früh und schonungslos zu töten**.

---

## 1. Exakte, leakfreie Ausführungslogik

Für jede Daily-Bar $t$ (analog für `4h`) läuft die Simulation in fester chronologischer Reihenfolge:

```text
Bar t schließt (decision_time_utc = Close_t, 00:00 UTC)
  → Features X_t & Zielgewicht w_t ∈ [0, 1] berechnen (nur Daten <= Close_t)
  → Nächste Bar öffnet (Open_{t+1})
  → Virtuelle Taker-Order füllt Differenz zum aktuellen drifted Gewicht
  → Kostenabzug direkt vom Portfoliowert
  → Rendite über die Halteperiode [Open_{t+1} → Open_{t+2}]
```

### Exakte Portfolio-Gleichungen (ohne Zins auf Cash)
Sei $r_{t+1}^{\text{open}} = \frac{\text{Open}_{t+2}}{\text{Open}_{t+1}} - 1$ der Open-to-Open-Asset-Return der nächsten Periode und $w_{t-1}^{\text{drifted}}$ das tatsächliche BTC-Gewicht *unmittelbar vor* dem Rebalancing bei `Open_{t+1}` (nach Preisbewegung der Vorperiode):

$$w_{t-1}^{\text{drifted}} = \frac{w_{t-1}\cdot(1 + r_t^{\text{open}})}{1 + w_{t-1}\cdot r_t^{\text{open}}}$$

$$\Delta w_t = \left| w_t - w_{t-1}^{\text{drifted}} \right|, \qquad \text{Cost}_t = \Delta w_t \cdot (f_{\text{taker}} + s_{\text{slippage}})$$

$$r_{t+1}^{\text{net}} = w_t \cdot r_{t+1}^{\text{open}} - \text{Cost}_t, \qquad E_{t+1} = E_t \cdot (1 + r_{t+1}^{\text{net}})$$

### Konservative Guardrails
- **Niemals Fill am `Close_t`**, auf dem das Signal erzeugt wurde (unrealistische Gleichzeitigkeit).
- **Cash-Zins = 0 %** (konservativ; keine Stablecoin-Yield-Fantasien).
- **Keine Intrabar-Fantasien im MVP:** Signale und Exits erfolgen rein Bar-Close → Next-Open. *(Falls später doch Intrabar-TP/SL getestet wird: Bei gleichzeitiger Berührung von High ≥ TP und Low ≤ SL in derselben Bar gilt zwingend **Worst-Case: SL zuerst**.)*
- **Startkapital im Backtest:** 10.000 € virtuell (ermöglicht realistisches Sizing).

---

## 2. Kosten- & Stresstest-Matrix

Jeder Kandidat muss **alle** folgenden Kostenstufen tabellarisch ausweisen (vgl. [01_feasibility_and_constraints.md](01_feasibility_and_constraints.md)):

| Stufe | Gebühr / Seite | Slippage / Seite | Roundtrip ($c_{\text{RT}}$) | Status |
| --- | ---: | ---: | ---: | --- |
| **Szenario A (Basis)** | 0,10 % | 0,05 % | **0,30 % (30 bps)** | Standard-Bewertung |
| Szenario A × 1,5 | — | — | **0,45 % (45 bps)** | Pflicht-Stress |
| **Szenario A × 2,0 = Szenario B (Basis)** | 0,25 % | 0,05 % | **0,60 % (60 bps)** | **Kill-Hürde & EU-/Kraken-Proxy** |
| Szenario B × 1,5 | — | — | **0,90 % (90 bps)** | Extremer Stress |
| Szenario B × 2,0 | — | — | **1,20 % (120 bps)** | Extremer Stress |

> Eine Strategie, die erst bei 10 bps lebt und bei 60 bps stirbt, ist für EU-Retail-Spot wertlos.

---

## 3. Walk-Forward-Validierung über BTC-Zyklen

**Effektive Stichprobengröße beachten:** Selbst seit 2018 umfasst BTC nur ~2 volle Marktzyklen. Ein einzelner Train/Test-Split (z. B. „nur 2024 testen“) prüft lediglich ein Bull-Regime und ist fast wertlos. Deshalb nutzen wir **Expanding-Window Walk-Forward** mit **15 Tagen Purge-/Embargo-Gap** zwischen Train-Ende und OOS-Start (bei Label-Horizont $H = 10$ Tage bleibt so ein Puffer von 5 zusätzlichen Tagen gegen Label-Überlappung und Autokorrelation):

| Fold | Train-Fenster (Dataset A) | Purge / Embargo | OOS-Testfenster | Marktregime |
| --- | --- | :---: | --- | --- |
| **Fold 1** | `2018-01-01` – `2021-12-31` | 15 Tage | `2022-01-01` – `2022-12-31` | Crash / Bärenmarkt |
| **Fold 2** | `2018-01-01` – `2022-12-31` | 15 Tage | `2023-01-01` – `2023-12-31` | Chop / Erholung |
| **Fold 3** | `2018-01-01` – `2023-12-31` | 15 Tage | `2024-01-01` – `2024-12-31` | Bull / ETF-Regime |
| **Fold 4 (Final Holdout)** | `2018-01-01` – `2024-12-31` | 15 Tage | **`2025-01-01` – heute** | **Unberührter Abschlusstest** |

- **Purge-Regel konkret:** Im Train-Fold werden zusätzlich alle Zeilen verworfen, deren Label-Endzeitpunkt in die 15-Tage-Sperrzone bzw. ins OOS-Fenster hineinragt.
- **Final-Holdout-Disziplin (Fold 4):** Folds 1–3 dienen der Entwicklung und Modellauswahl. **Fold 4 (`2025-01` – heute) wird erst an Tag 12 genau EINMAL ausgeführt.** Danach sind keinerlei Parameter- oder Feature-Änderungen mehr erlaubt – sonst verliert der Holdout sofort seinen Wert.
- **Hinweis für Dataset B (Derivate ab `2020-01`):** In Fold 1 stehen dann nur ~2 Jahre Train zur Verfügung (`2020–2021`). Deshalb gilt Dataset B nur als **ergänzende Ablation** gegen Dataset A, nicht als alleinige Entscheidungsgrundlage.

---

## 4. Pflicht-Metriken, Regime-Report & Sensitivität

Jeder Lauf gibt **immer** diese Kennzahlen für **OOS Folds 1–3 kombiniert** *und* **einzeln pro Jahr/Regime** (2022, 2023, 2024) aus:

- **Rendite & Risiko:** CAGR, annualisierte Volatilität, **Sharpe-Ratio** (mit $r_f = 0$), **Sortino-Ratio**, **Max Drawdown**, **Calmar-Ratio** ($\text{CAGR} / |\text{MaxDD}|$).
- **Handels- & Kosten-Realität:** Net-Expectancy pro abgeschlossenem Trade, Profit Factor, Trade-Anzahl ($N_{\text{RT}}$), jährlicher Turnover ($\sum \Delta w_t / \text{Jahre}$), **Fee-Drag (% p.a.)**, **Time-in-Market (%)**.
- **Kurz-Glossar für Lernende:**
  - *Sharpe:* Überrendite pro Einheit Gesamtschwankung.
  - *Sortino:* Wie Sharpe, bestraft aber nur Abwärtsschwankung (passt besser zu Long-Spot als Sharpe).
  - *Calmar:* Rendite pro Einheit schlimmster historischer Verluststrecke (Max Drawdown).
- **Pflicht-Sensitivitätstest:** Variiere die 1–2 Hauptparameter (z. B. `SMA`-Länge, Schwelle $\tau$) um **±20 %**. Ein robuster Edge zeigt ein breites **Plateau** – keine einzelne scharfe Nadelspitze.

---

## 5. Harte numerische Abbruch- / Kill-Kriterien

**Ein einziges gerissenes Kriterium bedeutet: Hypothese verwerfen (kein Schönreden, kein nachträgliches Schrauben).**

| # | Kriterium | Harte Kill-Bedingung | Konsequenz |
| ---: | --- | --- | --- |
| **1** | **Negativer Erwartungswert** | OOS Net-Expectancy pro Trade $\le 0$ **oder** OOS CAGR (bei 30 bps RT) $\le 0\,\%$. | Strategie sofort verwerfen. |
| **2** | **Kosten-Fragilität** | Bei **2x Basiskosten (60 bps RT)** fällt OOS Sharpe auf $\le 0$ **oder** bricht um **$> 50\,\%$** gegenüber 30 bps ein. | Ungeeignet für EU-Retail-Spot → verwerfen. |
| **3** | **Kein Risiko-Vorteil ggü. Buy & Hold (`B0`)** | *Weder* OOS-Sharpe mindestens **+0,20 höher** (bzw. $\ge 1{,}2\times$) bei mindestens **25 % geringerem Max Drawdown**, *noch* mindestens **40 % geringerer Max Drawdown** bei höherem Calmar-Ratio. | Komplexität lohnt nicht → Buy & Hold gewinnt. |
| **4** | **Fehlender ML-Mehrwert** | Weder LogReg noch LightGBM schlagen `R1`/`R2` OOS nach Kosten konsistent über Folds 1–3. | ML verwerfen; ggf. nur die einfache Regel behalten. |
| **5** | **Statistische Scheinsignifikanz** | Weniger als **20 abgeschlossene OOS-Trades** in Folds 1–3 kombiniert **oder** **$> 50\,\%$** des gesamten OOS-Gewinns stammen aus einem einzigen Trade. | Nicht aussagekräftig → kein Go für Live/Paper. |
| **6** | **Lookahead-Fail** | `tests/test_no_lookahead.py` schlägt fehl. | Sofortiger Stopp; **alle** bisherigen Backtests sind ungültig. |
| **7** | **Paper-Reality-Gap** | Im Paper-Trading weichen reale Execution-Kosten (Spread + Slippage + Fee) oder Signal-Ausführungen dauerhaft **$> 2\times$** von den Backtest-Annahmen ab. | Paper-System stoppen; Kostenmodell/Execution prüfen. |

*(Hinweis zu Kriterium 3: Sollte eine Strategie in einzelnen Regimen extrem unterperformen – z. B. im Bullenmarkt 2024 komplett in Cash sitzen – muss das im Regime-Report explizit begründet und gegen den Drawdown-Schutz 2022 abgewogen werden.)*
