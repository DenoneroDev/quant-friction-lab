# ⚡ Quant Friction Lab

*Ehemals BTCJumper v1 & v2 — ein ehrliches, leakfreies Retail-Quant-Forschungslabor, das prüft, ob aktives algorithmisches Trading (Trendregeln & Machine Learning) bei **10.000 € Privatkapital** nach echten Broker-Gebühren, Slippage und **27,5 % österreichischer KESt** einfaches Buy & Hold schlagen kann.*

![Tests](https://img.shields.io/badge/tests-46%20passed-16a34a?style=flat-square)
![Holdout](https://img.shields.io/badge/Holdout%202025%2B-LOCKED-dc2626?style=flat-square)
![API](https://img.shields.io/badge/API-Read--Only%20Public-2563eb?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-slate?style=flat-square)

---

## Executive Verdict: `NO-GO` für aktives Retail-Trading

Nach zwei vollständig getrennten Forschungsgenerationen — **Generation 1** (BTC-Spot `1D` + Meta-Labeling-ML auf `2022–2024`, Walk-Forward OOS) und **Generation 2** (Multi-Asset & Multi-Horizont über **20 Jahre `2005–2024`** auf echten Broker-Gebührenmodellen & `27,5 %` AT-KESt) — lautet das empirische Urteil ungeschönt:

- **Über 20 Jahre (`2005–2024`, 10.000 €, Flatex AT, nach KESt):** Passives Halten **`B0a` (50/50 SPY+GLD)** erreichte **`+10,62 % p.a.`** (**`75.012 €`**, nach Schluss-Liquidierung `60.103 €`). Das Vol-Matched-Benchmark **`B0b` (+ `€STR`-Cash)** lieferte **`+6,46 % p.a.`** bei nur **`-11,94 %` MaxDD**. Das aktive Trend-Ensemble **`M2`** landete bei **`+1,20 % p.a.`** (**`12.701 €`**) — bei **`-14,90 %` MaxDD** und **`9.007 €` Gebühren**.
- **Auch bei `50.000 €` und günstigeren Brokern (IBKR + Kraken Pro):** Keine aktive Strategie (`M2` Excess-Sharpe `0,795`, `M3` `0,903`) erreichte den risikoadjustierten Wert des passiven **`B0b`** (`0,999`).
- **Machine Learning auf BTC-Tagesdaten (`2022–2024`):** Das beste Modell (`ML-LogReg-A`) hatte eine OOS-ROC-AUC von **`0,556`** (Münzwurf = `0,50`), einen Brier-Score von **`0,253`** (stumpfes 50-%-Raten = `0,250`) und exakt **`50,0 %` Trade-Win-Rate**. Das komplexere **`LightGBM`** kollabierte auf **`-16,34 % p.a.`** (`ROC-AUC 0,459`).
- **„Mehr Daten“ half nicht, sondern schadete:** Das Hinzufügen von Perpetual-Futures-Derivatedaten (`funding_zscore_30d`, `perp_spot_basis_7d`) drückte `ML-LogReg` von Sharpe **`1,31`** auf **`0,47`** (−64 %).

> **Konsequenz gemäß Pre-Registration:** Beide Holdout-Tresore (`2025+`, v1 Fold 4 & v2 Holdout) bleiben bewusst **gesperrt (`LOCKED`)**, um sie nicht für bereits durchgefallene Hypothesen zu verbrennen.

---

## Die 7 konkreten Erkenntnisse des Experiments

### 1. Gebühren & 27,5 % AT-KESt fressen aktives Retail-Trading über 20 Jahre auf

![20 Jahre Realitätstest Track 1: Passiv vs Aktiv nach Flatex-Gebühren & AT-KESt](assets/charts/01_v2_20yr_track1_equity_dd.png)

Getestet auf **20 Jahren** täglicher Marktdaten (`2005–2024`, Track 1: `SPY` + `GLD` in `EUR` + EZB-`€STR`-Zinskurve, Option 1 Flatex AT: `8 €` Fix inkl. Fremdspesen + Spread im Szenario A, `27,5 %` KESt nach gleitendem Durchschnittspreis):

| Strategie | CAGR vor Steuer (A / B) | CAGR nach AT-KESt (A) | Endwert nach KESt (Liq.) | Excess-Sharpe (A / B) | MaxDD vor Steuer (A) | Orders/Jahr (A) | Gebühren gesamt (A / B) | Kosten-Drag (A / B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0a` (Passiv 50/50)** | **+11,75 % / +11,68 %** | **+10,62 %** | 75.012 € (60.103 €) | **+0,863 / +0,859** | -22,05 % | 1,1 | 253 € / 506 € | 0,04 % / 0,08 % |
| **`B0b` (Vol-Matched + €STR)** | **+6,87 % / +7,10 %** | **+6,46 %** | 34.868 € (29.793 €) | **+0,868 / +0,864** | **-11,94 %** | 0,6 | 107 € / 197 € | 0,03 % / 0,05 % |
| `B1` (`€STR` Cash) | +0,95 % / +0,95 % | +0,95 % | 12.081 € (12.081 €) | — | 0,00 % | 0,0 | 0 € / 0 € | 0,00 % / 0,00 % |
| `M1` (Aktiv Trend `H=60`) | +2,99 % / -0,37 % | +1,97 % | 14.772 € (14.568 €) | +0,308 / -0,174 | -13,62 % | 29,7 | **7.281 € / 11.012 €** | 2,83 % / 5,83 % |
| `M2` (Aktiv Ens. `20/60/120`) | +2,13 % / -2,19 % | +1,20 % | 12.701 € (12.570 €) | +0,194 / -0,466 | -14,90 % | **45,3** | **9.007 € / 12.120 €** | 3,79 % / 7,66 % |

**Ursache:** Durch laufendes `rv_20`-Volatility-Targeting entstanden trotz `min_order_eur = 1.000 €` und `delta_band = 5 %` **30–45 Orders pro Jahr**. Bei `10.000 €` Startkapital wirkten **`8 €` Fixgebühr je Order** wie eine jährliche Vermögenssteuer von **`2,17–3,12 % p.a.`** (im Stress-Szenario B **`4,59–6,48 % p.a.`** reine Fixgebühren). Zusätzlich zerstört jeder steuerpflichtige Gewinnverkauf sofort **27,5 % KESt** aus dem Zinseszins, während passives Halten die Steuer jahrzehntelang stundet.

---

### 2. Der Vol-Matched Benchmark (`B0b`) entzaubert aktives Timing

Ein fairer Risiko-Vergleich misst aktive Strategien nicht nur gegen voll investiertes `B0a`, sondern gegen **`B0b`** — dasselbe passive Portfolio, skaliert mit einer statischen **`€STR`-Cash-Reserve** auf identische Volatilität.

- **Ergebnis:** `B0b` schlug das aktive Trend-Ensemble `M2` auf **20 Jahren** in *jeder* Dimension gleichzeitig: höhere Rendite nach Steuern (`+6,46 %` vs. `+1,20 %`), **niedrigerer Max Drawdown** (`-11,94 %` vs. `-14,90 %`), **4× höherer Excess-Sharpe** (`0,868` vs. `0,194`) und **107 €** vs. **9.007 €** Gebühren.
- **Praktische Lehre:** Wer weniger Schwankung im Depot will, fährt mit einem größeren Anteil sicherer Cash-/Zinsreserve real fast immer besser als mit einem täglichen Timing-Bot.

---

### 3. Auch bei 50.000 € und günstigeren Brokern (IBKR + Kraken Pro) bleibt Passiv vorne

![Kosten-, KESt-Erosion & Broker-/Kapital-Skalierung](assets/charts/02_v2_friction_tax_scaling.png)

Getestet auf **Track 2 (`2018–2024`)** für drei Kapitalstufen und zwei Broker-Setups (ohne den manuellen E1kv-Steueraufwand bei Option 2 überhaupt einzurechnen):

| Broker-Setup | Kapital | `M2` CAGR vor / nach KESt | `M2` Excess-Sharpe (A) | `M2` Kosten-Drag (A / B) | `M3` CAGR vor / nach KESt | `M3` Excess-Sharpe (A) | `M3` Kosten-Drag (A / B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flatex AT** | 10.000 € | +2,26 % / +1,21 % | 0,225 | 3,27 % / 6,53 % | +5,60 % / +3,94 % | 0,700 | 3,52 % / 7,00 % |
| **Flatex AT** | 25.000 € | +4,16 % / +2,68 % | 0,511 | 2,69 % / 5,72 % | +4,81 % / +3,19 % | 0,598 | 2,94 % / 6,39 % |
| **Flatex AT** | 50.000 € | +4,84 % / +3,30 % | 0,613 | 1,93 % / 3,92 % | +5,66 % / +3,94 % | 0,725 | 2,12 % / 4,33 % |
| **IBKR + Kraken Pro** | 10.000 € | +5,66 % / +4,09 % | 0,762 | 1,22 % / 2,37 % | +6,43 % / +4,66 % | 0,859 | 1,60 % / 3,11 % |
| **IBKR + Kraken Pro** | 25.000 € | +5,87 % / +4,25 % | 0,792 | 0,97 % / 1,85 % | +6,84 % / +5,01 % | 0,915 | 1,29 % / 2,44 % |
| **IBKR + Kraken Pro** | 50.000 € | +5,89 % / +4,26 % | **0,795** | 0,92 % / 1,75 % | +6,76 % / +4,94 % | **0,903** | 1,22 % / 2,29 % |
| **Benchmark `B0b`** *(Ref.)* | 10.000 € | **+5,15 % / +5,08 %** | **0,999** | **0,02 % / 0,05 %** | — | — | — |

Das Problem ist also **nicht nur** das kleine Startkapital: Selbst bei `50.000 €` und deutlich günstigerer Ausführungsstruktur überlebt der aktive Trend-Edge den passiven `B0b`-Vergleich nicht.

---

### 4. Crash-Airbag auf extrem volatilen Assets (BTC) funktioniert — aber nicht gratis

![Generation 1 BTC-Only Folds 1–3 Equity & Drawdown](assets/charts/03_v1_btc_equity_dd.png)

In **Generation 1** (BTC-Spot `1D`, Walk-Forward Out-of-Sample Folds 1–3: `2022–2024`, `10.000 €` Start, Vorsteuer, Taker-only `T+1 Open`):

| Strategie | Endwert @ 30 bps | CAGR (30 bps / 60 bps) | Sharpe (30 / 60 bps) | MaxDD (30 bps) | Trades | Win-Rate | Gebühren (30 bps) | Kill-Audit (v1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (BTC Buy & Hold) | 20.048 € | +26,09 % / +26,03 % | 0,698 / 0,697 | **-66,93 %** | 0 | — | 15 € | `KILL` |
| `R1` (SMA 50 ±1 %) | 23.533 € | +33,01 % / +30,76 % | 0,955 / 0,908 | -49,87 % | 17 | 35,3 % | 521 € | `KILL` |
| `R1_SMA100` (SMA 100 ±1 %) | 23.104 € | +32,20 % / +30,69 % | 0,942 / 0,910 | -34,67 % | 11 | 27,3 % | 425 € | `KILL` |
| **`R2` (SMA 50 + Vol-Target 30 %)** | 21.136 € | +28,33 % / +26,49 % | **1,111 / 1,054** | **-34,38 %** | 17 | 29,4 % | 508 € | `KILL` *(Trade-Anz.)* |
| **`ML-LogReg-A` (Spot-only)** | 23.046 € | +32,09 % / +28,44 % | **1,308 / 1,188** | **-16,75 %** | 28 | **50,0 %** | 978 € | **`PASS`** *(fragiles τ)* |
| `ML-LogReg-A-HystVol` *(verworfen)* | 18.497 € | +22,75 % / +21,41 % | 1,124 / 1,069 | -20,36 % | 13 | 38,5 % | 367 € | `KILL` |
| `ML-LogReg-A-SoftVol` *(verworfen)* | 15.465 € | +15,64 % / +13,38 % | 0,998 / 0,873 | -15,63 % | 37 | 24,3 % | 656 € | `KILL` |
| `ML-LightGBM-A` (Spot-only) | **5.856 €** | **-16,34 % / -21,30 %** | **-0,533 / -0,760** | -45,45 % | 61 | 31,1 % | 1.270 € | `KILL` |
| `ML-LogReg-B` (+Derivate) | 13.106 € | +9,43 % / +5,26 % | 0,465 / 0,324 | -35,73 % | 39 | 35,9 % | 1.155 € | `KILL` |
| `ML-LightGBM-B` (+Derivate) | **7.076 €** | **-10,89 % / -14,39 %** | **-0,315 / -0,470** | -49,87 % | 40 | 30,0 % | 869 € | `KILL` |

**Ehrliche Nuance:** Einfache Trendfilter wirken bei extremen Einzel-Asset-Crashes wie ein Airbag (`-66,9 %` → `-34,4 %` bei `R2` bzw. `-16,8 %` bei `ML-LogReg-A`). Aber auch `R2` hatte im Crash-Jahr **2022 exakt 0 von 8 Gewinntrades** (`-33,83 %` Rendite) und verdankte sein Gesamtplus den starken Aufwärtstrends 2023/2024. Glättungsexperimente (`HystVol` & `SoftVol`) nahmen zwar Zittertrades raus, fielen aber hinter einfaches `R2` bzw. Buy & Hold zurück und wurden verworfen.

---

### 5. Machine Learning ist auf liquiden Tagesdaten kaum besser als ein Münzwurf

![ML-Realitätscheck: ROC-AUC vs Münzwurf, Kosten-Erosion & Parameter-Klippe](assets/charts/04_v1_ml_reality_check.png)

- **Prognosekraft vs. Zufall (Münzwurf = `0,50` AUC / `0,250` Brier):**
  - `ML-LogReg-A`: ROC-AUC **`0,556`** (Fold 1: `0,452`, Fold 2: `0,537`, Fold 3: `0,619`), Brier **`0,253`** (schlechter als naives 50-%-Raten mit `0,250`), Win-Rate exakt **`50,0 %`** (14/28 Trades).
  - `ML-LightGBM-A`: ROC-AUC **`0,459`** (schlechter als Münzwurf!), Brier **`0,273`**, Win-Rate **`31,1 %`**.
  - `ML-LightGBM-B`: ROC-AUC **`0,421`**, Brier **`0,317`**.
- **Parameter-Klippe statt robustem Plateau:** Obwohl `ML-LogReg-A` als einziges v1-Modell formal alle 7 Audit-Regeln bei Default `τ = 0,55` passierte, brach der Sharpe bei **`τ = 0,65` von `1,19` auf `0,52` (−56 %)** ein (und bei `τ = 0,45` auf `0,64`). Das einfache, ML-freie `R2` blieb über ±20 % nahezu flach (`1,024–1,054`).
- **Wichtige Einordnung:** Eine `50 %`-Trefferquote ist beim Trendfolgen nicht automatisch schlecht (entscheidend ist das Verhältnis Gewinn/Verlust). Das eigentliche Problem war die extrem schwache Out-of-Sample-Trennschärfe auf nur ~2 unabhängigen Makro-Zyklen.

---

### 6. „Mehr Daten“ machen das Modell schlechter, nicht klüger

Unsere eigenen Ablationen widerlegen den Reflex *„Mir fehlen einfach mehr Daten“*:

| Ablation | Veränderung | Vorher | Nachher | Befund |
| :--- | :--- | :---: | :---: | :--- |
| **Dataset A → B** (`ML-LogReg`) | + Perpetual-Futures (`funding_zscore_30d`, `perp_spot_basis_7d`) | Sharpe **1,308** (`+32,1 %`, MaxDD `-16,8 %`) | Sharpe **0,465** (`+9,4 %`, MaxDD `-35,7 %`) | **Massiv schlechter** (kürzere Historie ab 2020 = nur 443 Train-Tage in Fold 1!) |
| **8 → 6 Features** (`ML-LogReg-A`) | 2 durch Binance-0-%-Promo verzerrte Volumenfeatures **entfernt** | ROC-AUC **0,556**, Brier **0,253** | ROC-AUC **0,572**, Brier **0,249** | **Weniger Daten = bessere Prognose** |

Auf hochliquiden Märkten (BTC, Weltaktien, Gold) sind kostenlose öffentliche Tagesdaten weitgehend eingepreist. Zusätzliche Feature-Breite ohne größere Stichprobenlänge erhöht primär die Overfitting-Geschwindigkeit — nicht das Alpha.

---

### 7. Diversifikation schwächelt in Krisen — und Vol-Sizing hungert BTC aus

![Track 2 Reale EUR-Produkte 2018–2024 & Stress-Tail-Korrelationsmatrix](assets/charts/05_v2_track2_eur_and_tail_corr.png)

In **Track 2 (`2018–2024`, reale EUR-Produkte: `EUNL.DE`, `EWG2.SG`, `VBTC.DE`/BTC-Proxy, Flatex AT, Szenario A)**:

| Strategie | CAGR vor / nach KESt | Endwert nach KESt (Liq.) | Excess-Sharpe (A / B) | MaxDD vor Steuer (A) | Kosten-Drag (A / B) | Kill-Audit (v2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0a` (Passiv 40/40/20)** | **+18,50 % / +17,77 %** | 31.659 € (26.389 €) | **+0,999 / +0,995** | -23,98 % | 0,10 % / 0,21 % | Benchmark |
| **`B0b` (Vol-Matched + €STR)** | **+5,15 % / +5,08 %** | 14.178 € (13.131 €) | **+0,999 / +0,993** | **-7,05 %** | 0,02 % / 0,05 % | Benchmark |
| `v1-R2` (BTC-only Erbe) | +22,76 % / +18,03 % | 32.165 € (29.798 €) | +0,896 / +0,816 | -41,84 % | 1,92 % / 3,98 % | `KILL` `[2,3,5]` |
| `M1` (Aktiv `H=60`) | +3,33 % / +2,08 % | 11.560 € (11.267 €) | +0,368 / +0,040 | -15,76 % | 2,62 % / 5,11 % | `KILL` `[2,3,4,5,6]` |
| `M2` (Aktiv Ens. `40/40/20`) | +2,26 % / +1,21 % | 10.883 € (10.695 €) | +0,225 / -0,367 | -14,47 % | 3,27 % / 6,53 % | `KILL` `[1,2,3,4,5,6]` |
| `M3` (Aktiv Equal `1/3-1/3-1/3`) | +5,60 % / +3,94 % | 13.130 € (12.807 €) | +0,700 / +0,206 | -15,83 % | 3,52 % / 7,00 % | `KILL` `[1,2,3,4,5,6]` |

- **Vol-Sizing + `min_weight`-Falle:** Bei `b_BTC = 20 %`, `σ_target = 12 %` und `min_weight = 5 %` fiel BTC in typischen High-Vol-Phasen unter die Mindestschwelle. Ergebnis: BTC war unter `M2` nur **`8,6 %` der Zeit investiert** (`+227 €` PnL vs. `+11.289 €` bei passivem `B0a`).
- **Tail-Korrelations-Schock:** In den **schlechtesten 10 % der `EQ_WORLD`-Wochen** sprangen die Korrelationen auf **`EQ_WORLD ↔ GOLD = +0,644`**, **`EQ_WORLD ↔ BTC = +0,416`** und **`GOLD ↔ BTC = +0,516`**. In echten Liquiditätsschocks bietet auch die klassische Drei-Asset-Kombination nur begrenzten Schutz.

---

## Methodik, Anti-Leakage & Kill-Kriterien

Dieses Projekt ist bewusst so gebaut, dass es Strategien *ehrlich tötet*, statt sie schönzurechnen:

- **Keine Lookahead-Leaks:** Strikte `T+1 Open`-Ausführung, kausales `08:00 UTC`-Funding-Alignment (erst in der Folgebar sichtbar) und automatisierter **Truncate-and-Compare-Test (`atol=1e-12`)**.
- **Robustes Data-Engineering:** Automatische Normalisierung des bekannten **Binance-Vision-Timestamp-Bruchs** (13-stellige `ms` bis Ende 2024 → 16-stellige `µs` ab `2025-01-01`), CET/CEST-exaktes XETRA-Sampling (`Europe/Berlin`) für `BTC` auf Track 2, sowie explizite Markierung der Binance-0-%-Fee-Promo (`2022-07-08` bis `2023-03-22`).
- **Purged Walk-Forward & Holdout-Tresor:** 15-Tage-Purge/Embargo zwischen Train-Label-Ende und OOS-Fenster (v1); **beide `2025+`-Holdouts (`data/audit/`) sind strikt gesperrt** und protokollieren jeden Entsperrversuch unveränderlich als JSONL.
- **Reale Friktionen & AT-KESt:** Taker-only-Simulation (kein Maker-Backtest ohne Orderbuch), Fixgebühren + Spread + Slippage (`A/B`-Stresstests), **`€STR`-Cash-Verzinsung**, gleitender Durchschnittspreis für **`27,5 %` AT-KESt** inkl. Verlusttöpfen.
- **Pre-Registrierte Kill-Kriterien:** 7 harte Kriterien in v1 (`src/audit.py`), 8 verschärfte Kriterien in v2 (`src/v2/audit.py` — ohne ML-Cargo-Cult-Purge, mit Episoden- statt Trade-Zählung, 1D-OAT-Plateau-Check bei Szenario B ohne `σ_target` und direktem KESt-Vergleich gegen steuerstundendes Buy & Hold).

*Die ursprünglichen, vorab fixierten Spezifikationsdokumente liegen unverändert als historisches Protokoll unter `docs/` (v1) und `docs/v2/` (v2).*

---

## Lokales Overwatch- & Steuerungs-Dashboard

Das Dashboard (`ui/`, Streamlit + Plotly) ist strikt von der Berechnungslogik (`src/`) entkoppelt und bietet **6 interaktive Bereiche** (inkl. `?tab=overwatch|inspector|backtest|ml|audit|logs` Deep-Links):

### 1. Overwatch & Live-Status (Command Center)
System-Health, Live-Bid/Ask-Spread vs. Backtest-Annahme, virtuelles `10.000 €`-Paper-Portfolio sowie direkte Controls (**Kill-Switch**, **Pause/Resume**, **Daten-Sync**, **Dry-Run**, **`pytest`**):
![Overwatch & Live-Status Dashboard](assets/screenshots/01_dashboard_overwatch.png)

### 2. Backtest- & Strategie-Vergleich (Folds 1–3)
Side-by-Side-Tabelle, Spot-vs.-Derivate-Ablation, interaktive Equity-/Drawdown-/Exposure-Charts, Kosten-Stresstest (`30–120 bps RT`) & Sensitivitäts-Checks:
![Backtest- & Strategie-Vergleich](assets/screenshots/02_dashboard_backtest.png)

### 3. Kill-Kriterien-Board & Fold-4-Holdout-Tresor
Ampel-Matrix für alle 7 Kill-Kriterien inkl. Live-Spread-Überwachung (#7) sowie dem explizit gesperrten **`2025+`-Holdout-Tresor** (Freigabe nur einmalig per Bestätigungsphrase `UNLOCK FOLD 4 ONCE`):
![Kill-Kriterien-Board & Holdout-Tresor](assets/screenshots/03_dashboard_kill_vault.png)

*(Weitere Tabs im Dashboard: **Markt-, Signal- & Feature-Inspector** mit allen 10 Features & Promo-Zone, **ML-Diagnose & Erklärbarkeit** mit Calibration Curve & Fold-Importances sowie **Paper-Logs & Execution-Audit** mit CSV/JSON-Exports.)*

---

## Projektstruktur & Schnellstart

```text
quant-friction-lab/
├── assets/
│   ├── charts/          # 5 reproduzierbare Analyse-Charts (PNG)
│   └── screenshots/     # 3 echte Screenshots des lokalen Dashboards
├── docs/                # Historische Pre-Registration Specs (v1: 01–05, v2: docs/v2/)
├── scripts/
│   └── generate_readme_charts.py
├── src/                 # v1 Core (BTC Spot 1D, Backtester, Meta-ML, Paper-Engine)
│   └── v2/              # v2 Core (20J Multi-Asset, Broker-Gebühren, €STR, AT-KESt)
├── tests/               # 46 self-contained pytest-Tests (v1 + tests/v2/)
├── ui/                  # Entkoppeltes Streamlit + Plotly Dashboard (6 Views)
├── .github/workflows/ci.yml
├── requirements.txt
└── run_dashboard.sh
```

### Installation & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Alle 46 Unit- & Anti-Lookahead-Tests (laufen ohne lokale Marktdaten)
pytest tests/ -v
```

### Reproduzierbare Daten- & Analyse-Pipeline

```bash
# Generation 1 (BTC-Spot 2018–heute, Auswertung strikt auf Folds 1–3: 2022–2024)
python -m src.fetch_data
python -m src.pipeline

# Generation 2 (20J US-Proxys & reale EUR-Produkte + EZB €STR)
python -m src.v2.fetch_data
python -m src.v2.pipeline

# Alle 5 README-Charts aus den berechneten Reports neu erzeugen
python scripts/generate_readme_charts.py
```

### Dashboard & Paper-Trading-CLI

```bash
# Dashboard starten (öffnet 6 Tabs unter http://localhost:8501)
./run_dashboard.sh

# Manuelle Paper-Runs (Read-Only Public API, atomarer SQLite-State)
python -m src.paper_run --dry-run
python -m src.paper_run --sync --candidate ML-LogReg-A --cost A_30
python -m src.paper_run --status
```

### Optional: Täglicher Paper-Run via `cron` (`00:05 UTC`)

```cron
5 1 * * * cd /path/to/quant-friction-lab && .venv/bin/python -m src.paper_run --sync >> data/paper/cron.log 2>&1
```

*(Unter macOS analog über einen `launchd`-Agenten in `~/Library/LaunchAgents/` mit `WorkingDirectory=/path/to/quant-friction-lab`.)*

---

## Sicherheits- & Haftungshinweis

- **Ausschließlich öffentliche Read-Only-Marktdaten-APIs** (`data.binance.vision`, Binance REST, Yahoo Finance v8 JSON, EZB Data Portal).
- **Keine API-Keys, keine Echtgeld-Orders** — die Paper-Trading-Engine schreibt ausschließlich in eine lokale SQLite-Datenbank (`data/paper/state.db`).
- Alle Rohdaten, berechneten Reports, SQLite-Zustände und Holdout-Audit-Logs unter `data/` sind bewusst über `.gitignore` ausgeschlossen.
- **Keine Anlage- oder Steuerberatung.** Dieses Repository dient ausschließlich der empirischen Forschung, Software-Verifikation und Bildung.

## Lizenz

Veröffentlicht unter der [MIT License](LICENSE).
