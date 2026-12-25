# 06 – Empirische Ergebnisse & Erkenntnisse (Versuch 1: BTC-Only & Meta-Labeling-ML)

> **Status:** Abgeschlossener Entwicklungs-Run (Folds 1–3: `2022-01-01` bis `2024-12-31`).  
> **Holdout-Status:** Fold 4 (`2025-01-01` – heute) bleibt **strikt gesperrt (`LOCKED`)**; `data/audit/` ist unberührt.  
> **Datenbasis:** Verifizierte Artefakte aus `data/reports/dev_summary_folds_1_3.json`, `data/reports/dev_ml_diagnostics.json` und `data/reports/dev_sensitivity.json`.

---

## 1. Kontext & Versuchsaufbau

- **Markt & Frequenz:** `BTCUSDT` Spot, `1D`-Kerzen (`2018-01-01` bis `2024-12-31` für Entwicklung, Derivate ab `2020-01-01`).
- **Startkapital & Kosten:** `10.000 €`, **Vorsteuer**, Taker-only (`T+1 Open`-Ausführung, kein Close-Fill, kein Maker-Backtest).
  - **Szenario A (`30 bps RT`):** `0,10 %` Fee + `0,05 %` Slippage pro Seite (Binance EU Spot Proxy).
  - **Szenario B (`60 bps RT`):** `0,25 %` Fee + `0,05 %` Slippage pro Seite (Kraken Pro Entry-Tier / 2× Stress).
- **Validierung:** Expanding-Window Walk-Forward mit **15 Tagen Purge/Embargo** zwischen Train-Label-Ende und OOS-Start:
  - **Fold 1:** `2022` (Crash / Bärenmarkt)
  - **Fold 2:** `2023` (Chop / Erholung)
  - **Fold 3:** `2024` (Bull / ETF-Rally)
  - **Fold 4:** `2025+` (**gesperrt — Holdout-Tresor**)
- **Anti-Lookahead:** Truncate-and-Compare-Test (`atol=1e-12`) bestanden (`PASS`), kausales `08:00 UTC`-Funding-Alignment, automatische `ms`/`µs`-Timestamp-Normalisierung.

---

## 2. Gesamtergebnisse aller 11 Strategien (Folds 1–3, `2022–2024`)

![Generation 1 BTC-Only Equity & Drawdown](../assets/charts/03_v1_btc_equity_dd.png)

| Strategie | Endwert A (30 bps) | CAGR A / B | Sharpe A / B | MaxDD A / B | Trades | Win-Rate | Gebühren A | Kill-Audit | Fehlgeschl. Kriterien |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (BTC Buy & Hold) | 20.048 € | +26,09 % / +26,03 % | 0,698 / 0,697 | -66,93 % / -66,93 % | 0 | — | 15 € | `KILL` | `[1, 3, 5]` |
| `B1` (Cash 0 %) | 10.000 € | 0,00 % / 0,00 % | 0,000 / 0,000 | 0,00 % / 0,00 % | 0 | — | 0 € | `KILL` | `[1, 2, 3, 5]` |
| `R1` (SMA 50 ±1 %) | 23.533 € | +33,01 % / +30,76 % | 0,955 / 0,908 | -49,87 % / -50,99 % | 17 | 35,3 % | 521 € | `KILL` | `[5]` |
| `R1_SMA100` (SMA 100 ±1 %) | 23.104 € | +32,20 % / +30,69 % | 0,942 / 0,910 | -34,67 % / -35,17 % | 11 | 27,3 % | 425 € | `KILL` | `[5]` |
| **`R2` (SMA 50 + Vol-Target 30 %)** | 21.136 € | +28,33 % / +26,49 % | **1,111 / 1,054** | -34,38 % / -35,25 % | 17 | 29,4 % | 508 € | `KILL` | `[5]` |
| **`ML-LogReg-A` (Spot-only)** | 23.046 € | +32,09 % / +28,44 % | **1,308 / 1,188** | **-16,75 % / -19,12 %** | 28 | **50,0 %** | 978 € | **`PASS`** | `—` |
| `ML-LogReg-A-HystVol` *(verworfen)* | 18.497 € | +22,75 % / +21,41 % | 1,124 / 1,069 | -20,36 % / -21,01 % | 13 | 38,5 % | 367 € | `KILL` | `[5]` |
| `ML-LogReg-A-SoftVol` *(verworfen)* | 15.465 € | +15,64 % / +13,38 % | 0,998 / 0,873 | -15,63 % / -16,61 % | 37 | 24,3 % | 656 € | `KILL` | `[4, 5]` |
| `ML-LightGBM-A` (Spot-only) | **5.856 €** | **-16,34 % / -21,30 %** | **-0,533 / -0,760** | -45,45 % / -52,81 % | 61 | 31,1 % | 1.270 € | `KILL` | `[1, 2, 3, 4, 5]` |
| `ML-LogReg-B` (+Derivate) | 13.106 € | +9,43 % / +5,26 % | 0,465 / 0,324 | -35,73 % / -36,97 % | 39 | 35,9 % | 1.155 € | `KILL` | `[3, 4, 5]` |
| `ML-LightGBM-B` (+Derivate) | **7.076 €** | **-10,89 % / -14,39 %** | **-0,315 / -0,470** | -49,87 % / -50,99 % | 40 | 30,0 % | 869 € | `KILL` | `[1, 2, 3, 4, 5]` |

*Hinweis zu `B_60` Endwerten:* `B0`: 20.019 € · `R1`: 22.360 € · `R1_SMA100`: 22.320 € · `R2`: 20.240 € · `ML-LogReg-A`: 21.189 € · `ML-LogReg-A-HystVol`: 17.896 € · `ML-LogReg-A-SoftVol`: 14.575 € · `ML-LightGBM-A`: 4.874 € · `ML-LogReg-B`: 11.663 € · `ML-LightGBM-B`: 6.275 €.

---

## 3. Jahres-Regime-Aufschlüsselung (`30 bps RT`)

| Strategie | 2022 Crash (Ret / Sh / MaxDD / Tr / WR) | 2023 Chop (Ret / Sh / MaxDD / Tr / WR) | 2024 Bull (Ret / Sh / MaxDD / Tr / WR) |
| :--- | :---: | :---: | :---: |
| `B0` (BTC B&H) | -64,26 % / -1,29 / -66,93 % / 0 / — | +155,62 % / +2,35 / -20,00 % / 0 / — | +119,45 % / +1,74 / -26,15 % / 0 / — |
| **`R1` (SMA 50)** | **-49,14 %** / -2,20 / -49,87 % / **8 / 0,0 %** | +139,13 % / +2,54 / -10,52 % / 4 / 100,0 % | +93,49 % / +1,74 / -25,34 % / 5 / 40,0 % |
| **`R2` (Vol-Tgt 30 %)** | **-33,83 %** / -2,14 / -34,38 % / **8 / 0,0 %** | +93,33 % / +2,52 / -8,96 % / 4 / 75,0 % | +65,23 % / +1,92 / -19,74 % / 5 / 40,0 % |
| **`ML-LogReg-A`** | -13,80 % / -0,98 / -15,36 % / 9 / 55,6 % | +40,37 % / +1,36 / -16,75 % / 14 / 28,6 % | +90,46 % / +2,64 / -6,63 % / 5 / 100,0 % |
| `ML-LogReg-A-HystVol` | -17,88 % / -1,19 / -20,36 % / 5 / 20,0 % | +51,41 % / +1,79 / -14,76 % / 6 / 33,3 % | +48,77 % / +2,26 / -7,90 % / 2 / 100,0 % |
| `ML-LogReg-A-SoftVol` | -15,17 % / -1,75 / -15,63 % / 11 / 27,3 % | +34,84 % / +1,55 / -13,65 % / 14 / 21,4 % | +35,21 % / +2,03 / -4,92 % / 12 / 25,0 % |
| `ML-LightGBM-A` | -44,65 % / -2,40 / -45,45 % / 10 / 30,0 % | +12,31 % / +0,60 / -20,87 % / 18 / 22,2 % | -5,79 % / -0,03 / -31,70 % / 33 / 36,4 % |
| `ML-LogReg-B` | -34,79 % / -1,55 / -35,73 % / 7 / 14,3 % | +41,78 % / +1,29 / -17,90 % / 18 / 27,8 % | +41,75 % / +1,49 / -15,67 % / 14 / 57,1 % |

**Zentraler Befund:** Selbst die robuste Regel `R2` hatte im Bärenmarkt **2022 exakt `0 / 8` Gewinntrades** (`-33,83 %`, `Profit Factor 0,0`). Ihr Schutz gegenüber `B0` (`-64,26 %`) bestand ausschließlich darin, weniger Zeit im Markt zu verbringen (`23,3 %`).

---

## 4. ML-Diagnose, Ablationen & Sensitivität

![ML-Realitätscheck: ROC-AUC vs Münzwurf, Kosten-Erosion & Parameter-Klippe](../assets/charts/04_v1_ml_reality_check.png)

### 4.1 Out-of-Sample-Prognosekraft vs. Münzwurf (`AUC = 0,50` / `Brier = 0,250`)

| Modell | Train-Tage (F1 / F2 / F3) | ROC-AUC F1 | ROC-AUC F2 | ROC-AUC F3 | **ROC-AUC Gesamt** | **Brier Gesamt** | Spearman |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ML-LogReg-A`** (Spot) | 752 / 837 / 1.060 | 0,4520 | 0,5374 | 0,6194 | **0,5561** | **0,2530** | +0,1087 |
| `ML-LogReg-B` (+Deriv.) | **443** / 528 / 751 | 0,5967 | 0,5123 | 0,6316 | 0,5216 | 0,2909 | -0,0214 |
| `ML-LightGBM-A` (Spot) | 752 / 837 / 1.060 | 0,4313 | 0,4529 | 0,4907 | **0,4593** | 0,2729 | -0,1042 |
| `ML-LightGBM-B` (+Deriv.) | **443** / 528 / 751 | 0,7690 | 0,4676 | 0,4445 | **0,4209** | 0,3172 | -0,2017 |

- Selbst das beste ML-Modell (`ML-LogReg-A`) liegt bei **`ROC-AUC 0,556`** und **`Brier 0,253`** (leicht *schlechter* als stumpf immer `50 %` zu raten) sowie exakt **`50,0 %` Win-Rate** (14/28 Trades).
- `LightGBM` liegt **unter dem Münzwurf** (`0,459` / `0,421`) — ein klassisches Beispiel für Overfitting auf nur ~2 unabhängigen Krypto-Zyklen.

### 4.2 Ablation A vs. B (Derivate-Daten)

| Modellfamilie | Sharpe 30 bps (A → B) | Δ Sharpe (30 / 60 bps) | CAGR 30 bps (A → B) | MaxDD 30 bps (A → B) | Brier (A → B) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Meta-LogReg`** | **1,308 → 0,465** | **-0,842 / -0,864** | 32,09 % → 9,43 % | -16,75 % → -35,73 % | 0,2530 → 0,2909 |
| `Meta-LightGBM` | -0,533 → -0,315 | +0,218 / +0,290 | -16,34 % → -10,89 % | -45,45 % → -49,87 % | 0,2729 → 0,3172 |

**Befund:** Mehr Feature-Breite (`funding_zscore_30d`, `perp_spot_basis_7d` ab 2020) schadete massiv, da die kürzere Historie in Fold 1 nur **443 Trainingstage** übrig ließ.

### 4.3 Binance 0-%-Fee-Promo-Ablation (`8 → 6` Features, `ML-LogReg-A`)

Um zu prüfen, ob `ML-LogReg-A` an den verzerrten Volumendaten der Binance-Promo (`2022-07-08` bis `2023-03-22`) hing, wurden `taker_buy_imbalance_5d` und `vol_zscore_20d` entfernt:

| Metrik | 8 Features (Original) | 6 Features (ohne Promo-Volumen) | Differenz |
| :--- | :---: | :---: | :---: |
| **ROC-AUC Gesamt (R1)** | 0,5561 | **0,5723** | **+0,0162** |
| **Brier-Score (R1)** | 0,2530 | **0,2485** | **-0,0045** |
| Sharpe (30 bps / 60 bps) | 1,3077 / 1,1875 | 1,3085 / 1,1622 | +0,0008 / -0,0253 |
| CAGR (30 bps) / MaxDD | +32,09 % / -16,75 % | +30,13 % / -15,31 % | -1,96 pp / +1,44 pp |

**Befund:** Das Modell hängt **nicht** an den verzerrten Promo-Volumendaten — *weniger* Features verbesserten die Kalibrierung sogar leicht.

### 4.4 Kosten-Stresstest (`30–120 bps RT`, Sharpe Ratio)

| Strategie | 30 bps | 45 bps | 60 bps | 90 bps | 120 bps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B0` (BTC B&H) | 0,698 | 0,698 | 0,697 | 0,696 | 0,696 |
| `R2` (Vol-Target 30 %) | 1,111 | 1,083 | 1,054 | 0,997 | 0,939 |
| `ML-LogReg-A` | 1,308 | 1,248 | 1,188 | 1,067 | 0,945 |
| `ML-LogReg-B` (+Derivate) | 0,465 | 0,395 | 0,324 | 0,181 | 0,038 |
| `ML-LightGBM-A` | -0,533 | -0,647 | -0,760 | -0,984 | -1,206 |

### 4.5 Parameter-Klippe (`ML-LogReg-A`) vs. stabiles Plateau (`R2`)

| Parameter-Variation | `ML-LogReg-A` (`τ = 0,45–0,65`) Sharpe @ 60 bps | `R2` (`σ_target = 24–36 %`) Sharpe @ 60 bps |
| :--- | :---: | :---: |
| `-2` (`τ=0,45` / `σ=24 %`) | 0,643 *(CAGR 16,6 %, 42 Trades)* | 1,028 *(CAGR 21,5 %, 17 Trades)* |
| `-1` (`τ=0,50` / `σ=27 %`) | 0,800 *(CAGR 20,2 %, 37 Trades)* | 1,025 *(CAGR 23,6 %, 17 Trades)* |
| **Default** (`τ=0,55` / `σ=30 %`) | **1,188** *(CAGR 28,4 %, 28 Trades)* | **1,054** *(CAGR 26,5 %, 17 Trades)* |
| `+1` (`τ=0,60` / `σ=33 %`) | 0,957 *(CAGR 19,2 %, 32 Trades)* | 1,040 *(CAGR 28,0 %, 17 Trades)* |
| `+2` (`τ=0,65` / `σ=36 %`) | **0,522** *(CAGR 7,6 %, 22 Trades)* | 1,024 *(CAGR 29,2 %, 17 Trades)* |
| **Min / Default Ratio** | **0,44** *(steile Klippe!)* | **0,97** *(stabiles Plateau)* |

### 4.6 Verworfene Nachbesserungs-Experimente (`HystVol` & `SoftVol`)

- **`ML-LogReg-A-SoftVol`:** Klar schlechter — nur **`15.465 €`** (`+54,7 %`, deutlich unter `B0`), **37 Trades** (`24,3 %` Win-Rate) und `KILL` auf `#4` & `#5`.
- **`ML-LogReg-A-HystVol`:** Beseitigte Zittertrades (`0` Trades ≤ 3 Tage, nur `367 €` Gebühren) und glättete die Schwelle, landete aber bei nur **`18.497 €`** (`13` Trades, unter `B0` mit `20.048 €` und `R2` mit `21.136 €`) bei praktisch identischem Sharpe zu `R2` (`1,069` vs. `1,054` @ 60 bps). **Beide Varianten wurden verworfen.**

---

## 5. Kill-Kriterien-Audit (7 Kriterien) & Übergang zu Versuch 2

- **`ML-LogReg-A`** bestand als einziger Kandidat formal alle Kriterien `#1–#6` (`#7` Live-Spread `PENDING` bei leerem Paper-Log; im laufenden Dashboard mit initialem Live-Snapshot `PASS`), litt aber unter **28 Trades mit 13 Kurztrades ≤ 3 Tage** (`Med = 4,5 Tage`) und der **steilen `τ`-Klippe**.
- **`R2`** scheiterte nur an der starren **`≥ 20 Trades`-Regel (`17` Trades)**, zeigte aber das stabilste Plateau (`0,97`) ohne ML.
- **Konsequenz für Versuch 2:** Ein Vorsteuer-Test über nur 3 Jahre auf einem einzigen Asset (`BTC`) mit proportionalen Gebühren reicht für reales **`10.000 €`-Privatkapital in Österreich** nicht aus. Deshalb wurde **Versuch 2** ([docs/v2/](v2/01_feasibility_and_constraints.md)) mit **20 Jahren Historie**, **Fixgebühren**, **`€STR`-Cash-Verzinsung**, **Vol-Matched-Benchmark (`B0b`)** und **`27,5 %` AT-KESt** aufgesetzt — Ergebnisse siehe [docs/v2/06_results_and_findings.md](v2/06_results_and_findings.md).
