# ⚡ Quant Friction Lab

*Ehemals BTCJumper v1 & v2 — ein ehrliches, leakfreies Retail-Quant-Forschungslabor, das in zwei getrennten Versuchen prüft, ob aktives algorithmisches Trading bei **10.000 € Privatkapital** nach echten Broker-Gebühren, Slippage und **27,5 % österreichischer KESt** einfaches Buy & Hold schlagen kann.*

![Tests](https://img.shields.io/badge/tests-46%20passed-16a34a?style=flat-square)
![Holdout](https://img.shields.io/badge/Holdout%202025%2B-LOCKED-dc2626?style=flat-square)
![API](https://img.shields.io/badge/API-Read--Only%20Public-2563eb?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-slate?style=flat-square)

---

## Executive Verdict: `NO-GO` für aktives Retail-Trading

Über beide Forschungsgenerationen lautet das ungeschönte Urteil: **Nein — weder einfaches Trend-Rebalancing noch Machine Learning liefern bei `10.000 €` Retail-Bedingungen einen verlässlichen Vorteil gegenüber passivem, steuerstundendem Buy & Hold (inkl. Cash-Puffer).**

| Experiment | Scope | Zeitraum | Wichtigstes Ergebnis | Urteil | Vollständiger Bericht |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Versuch 1** | BTC-Spot `1D`, Trendfilter & Meta-Labeling-ML (Vorsteuer, prop. Gebühren) | `2022–2024` (Folds 1–3 OOS) | `ML-LogReg-A` kaum besser als Münzwurf (`AUC 0,556`, `50,0 %` Win-Rate, fragile `τ`-Klippe); `LightGBM` `-16,3 % p.a.`; Derivate schaden massiv (`Sh 1,31 → 0,47`). | 1 formaler `PASS` *(mit Vorbehalt)* | [docs/06_results_and_findings.md](docs/06_results_and_findings.md) |
| **Versuch 2** | Multi-Asset (`EQ_WORLD`, `GOLD`, `BTC`) + `€STR`, Fixgebühren & `27,5 %` AT-KESt | `2005–2024` (T1) & `2018–2024` (T2) | Passives `B0a` (`+10,6 %/J`) und Vol-Matched `B0b` (`+6,5 %/J`, `-11,9 %` MaxDD) vernichten aktives `M2` (`+1,2 %/J`, `-14,9 %` MaxDD, `9.007 €` Gebühren). Selbst bei `50k €` auf IBKR + Kraken unter `B0b`. | **`NO-GO`** *(alle `KILL`)* | [docs/v2/06_results_and_findings.md](docs/v2/06_results_and_findings.md) |

> **Holdout-Disziplin:** Beide `2025+`-Holdout-Tresore (v1 Fold 4 & v2 Holdout) bleiben bewusst **gesperrt (`LOCKED`)** — `data/audit/` ist leer. Die ursprünglichen Spezifikationen liegen unverändert unter [docs/01–05](docs/01_feasibility_and_constraints.md) und [docs/v2/01–05](docs/v2/01_feasibility_and_constraints.md).

---

## Versuch 1 — BTC-Only, Trendfilter & Meta-Labeling-ML (`2022–2024`)

*Vollständiger Bericht inkl. Jahres-Regime (`2022/2023/2024`), Kosten-Stresstest, Promo-Ablation, Sensitivitäts-Klippen und verworfener Glättungsvarianten:* **[→ docs/06_results_and_findings.md](docs/06_results_and_findings.md)**

![Generation 1 BTC-Only Equity & Drawdown](assets/charts/03_v1_btc_equity_dd.png)

| Strategie | Endwert (30 bps) | CAGR (30 / 60 bps) | Sharpe (30 / 60 bps) | MaxDD (30 bps) | Trades (WR) | Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (BTC Buy & Hold) | 20.048 € | +26,09 % / +26,03 % | 0,698 / 0,697 | **-66,93 %** | 0 (—) | `KILL` |
| `R1` (SMA 50 ±1 %) | 23.533 € | +33,01 % / +30,76 % | 0,955 / 0,908 | -49,87 % | 17 (35,3 %) | `KILL` |
| `R2` (SMA 50 + Vol-Tgt 30 %) | 21.136 € | +28,33 % / +26,49 % | 1,111 / 1,054 | -34,38 % | 17 (29,4 %) | `KILL` |
| **`ML-LogReg-A` (Spot-only)** | 23.046 € | +32,09 % / +28,44 % | **1,308 / 1,188** | **-16,75 %** | 28 (**50,0 %**) | **`PASS`** |
| `ML-LogReg-A-HystVol` *(verw.)* | 18.497 € | +22,75 % / +21,41 % | 1,124 / 1,069 | -20,36 % | 13 (38,5 %) | `KILL` |
| `ML-LogReg-A-SoftVol` *(verw.)* | 15.465 € | +15,64 % / +13,38 % | 0,998 / 0,873 | -15,63 % | 37 (24,3 %) | `KILL` |
| `ML-LightGBM-A` (Spot-only) | **5.856 €** | **-16,34 % / -21,30 %** | **-0,533 / -0,760** | -45,45 % | 61 (31,1 %) | `KILL` |
| `ML-LogReg-B` (+Derivate) | 13.106 € | +9,43 % / +5,26 % | 0,465 / 0,324 | -35,73 % | 39 (35,9 %) | `KILL` |

![ML-Realitätscheck: ROC-AUC vs Münzwurf, Kosten-Erosion & Parameter-Klippe](assets/charts/04_v1_ml_reality_check.png)

### Kern-Erkenntnisse aus Versuch 1
- **Crash-Airbag funktioniert, aber nicht gratis:** Trendfilter dämpften den 2022-Crash (`B0 -66,9 %` → `R2 -34,4 %`, `ML-LogReg-A -16,8 %`), doch selbst `R2` hatte **2022 exakt `0 / 8` Gewinntrades** (`-33,8 %`).
- **ML kaum besser als Münzwurf:** `ML-LogReg-A` erreichte `ROC-AUC 0,556`, `Brier 0,253` (schlechter als naives `50 %`-Raten mit `0,250`) und eine steile `τ`-Klippe (`Sharpe 1,19 → 0,52` bei `τ = 0,65`). `LightGBM` fiel sogar unter Zufall (`AUC 0,459`, `-16,3 % p.a.`).
- **„Mehr Daten“ schadeten:** Derivate-Daten (`Dataset B`) drückten `ML-LogReg` von Sharpe `1,31` auf `0,47`; das Streichen der 2 Binance-0-%-Promo-Volumenfeatures *verbesserte* `ROC-AUC` von `0,556` auf `0,572`.
- **Glättungs-Nachbesserungen verworfen:** `SoftVol` (`15.465 €`) und `HystVol` (`18.497 €`) blieben hinter `B0` (`20.048 €`) und einfachem `R2` (`21.136 €`) zurück.

---

## Versuch 2 — 20 Jahre Multi-Asset, Broker-Friktion & AT-KESt (`2005–2024` / `2018–2024`)

*Vollständiger Bericht inkl. Phase-0-Datenprüfung, Track 1 & 2 (A/B), Per-Asset-PnL, Kapital-Skalierung `10k–50k €`, 1D-OAT-Sensitivität, Block-Bootstrap-95%-CIs, Zero-Cash-Stress und 8-Kriterien-Audit:* **[→ docs/v2/06_results_and_findings.md](docs/v2/06_results_and_findings.md)**

![20 Jahre Realitätstest Track 1: Passiv vs Aktiv nach Flatex-Gebühren & AT-KESt](assets/charts/01_v2_20yr_track1_equity_dd.png)

### Track 1 — `2005–2024` (20 Jahre, `SPY`/`GLD` in EUR, Flatex AT, Szenario A)

| Strategie | CAGR vor St. | CAGR nach KESt | Endwert nach KESt (Liq.) | Excess-Sharpe (A / B) | MaxDD vor St. | Underwater | Ord./J | Gebühren (A / B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0a` (Passiv 50/50)** | **+11,75 %** | **+10,62 %** | 75.012 € (60.103 €) | **+0,863 / +0,859** | -22,05 % | 20,9 M | 1,1 | 253 € / 506 € |
| **`B0b` (Vol-Matched + €STR)** | **+6,87 %** | **+6,46 %** | 34.868 € (29.793 €) | **+0,868 / +0,864** | **-11,94 %** | **16,2 M** | 0,6 | 107 € / 197 € |
| `B1` (`€STR` Cash) | +0,95 % | +0,95 % | 12.081 € (12.081 €) | — | 0,00 % | 0,0 M | 0,0 | 0 € / 0 € |
| `M1` (Aktiv `H=60`) | +2,99 % | +1,97 % | 14.772 € (14.568 €) | +0,308 / -0,174 | -13,62 % | 48,2 M | 29,7 | **7.281 € / 11.012 €** |
| `M2` (Aktiv Ens. `20/60/120`) | +2,13 % | +1,20 % | 12.701 € (12.570 €) | +0,194 / -0,466 | -14,90 % | **108,0 M** | **45,3** | **9.007 € / 12.120 €** |

![Kosten-, KESt-Erosion & Broker-/Kapital-Skalierung](assets/charts/02_v2_friction_tax_scaling.png)

![Track 2 Reale EUR-Produkte 2018–2024 & Stress-Tail-Korrelationsmatrix](assets/charts/05_v2_track2_eur_and_tail_corr.png)

### Track 2 — `2018–2024` (reale EUR-Produkte `EUNL.DE`/`EWG2.SG`/`VBTC.DE`, Flatex AT, Szenario A)

| Strategie | CAGR vor / nach KESt | Excess-Sharpe (A / B) | MaxDD vor St. | Kosten-Drag (A / B) | `BTC` investiert | Kill-Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0a` (Passiv 40/40/20)** | **+18,50 % / +17,77 %** | **+0,999 / +0,995** | -23,98 % | 0,10 % / 0,21 % | 100,0 % | Benchmark |
| **`B0b` (Vol-Matched + €STR)** | **+5,15 % / +5,08 %** | **+0,999 / +0,993** | **-7,05 %** | 0,02 % / 0,05 % | 0,0 % | Benchmark |
| `v1-R2` (BTC-only Erbe) | +22,76 % / +18,03 % | +0,896 / +0,816 | -41,84 % | 1,92 % / 3,98 % | 53,3 % | `KILL` |
| `M1` (Aktiv `H=60`) | +3,33 % / +2,08 % | +0,368 / +0,040 | -15,76 % | 2,62 % / 5,11 % | 15,2 % | `KILL` |
| `M2` (Aktiv Ens. `40/40/20`) | +2,26 % / +1,21 % | +0,225 / -0,367 | -14,47 % | 3,27 % / 6,53 % | **8,6 %** | `KILL` |
| `M3` (Aktiv Equal `1/3³`) | +5,60 % / +3,94 % | +0,700 / +0,206 | -15,83 % | 3,52 % / 7,00 % | 50,1 % | `KILL` |

### Kern-Erkenntnisse aus Versuch 2
- **Fixgebühren- & KESt-Tod:** Tägliches `rv_20`-Rebalancing erzeugte **`36–45` Orders/Jahr** → bis zu **`9.007 €` Gebühren** (Szenario A) bzw. **`12.120 €`** (Szenario B) und **`-5,26 pp p.a.`** Nachsteuer-Rückstand gegenüber `B0b`.
- **`B0b` entzaubert aktives Timing:** Auf 20 Jahren schlug passives `B0b` das Ensemble `M2` nach Rendite (`+6,46 %` vs. `+1,20 %`), Drawdown (`-11,94 %` vs. `-14,90 %`) und Unterwasser-Dauer (`16,2` vs. **`108,0` Monate**).
- **Selbst bei `50.000 €` auf IBKR + Kraken Pro kein Vorteil:** `M2` (`ExSh 0,795`) und `M3` (`ExSh 0,903`) blieben unter passivem `B0b` (`ExSh 0,999`).
- **Bootstrap, `BTC`-Starvation & Krisen-Korrelation:** Die 95-%-Bootstrap-CIs von `M2`/`M3` umfassen `0` (kein statistisch belegter Vorteil); unter `M2` war BTC nur **`8,6 %`** investiert (`+227 €` vs. `+11.289 €`); in den worst 10 % `EQ_WORLD`-Wochen stieg `EQ ↔ GOLD` auf **`+0,644`** und `EQ ↔ BTC` auf **`+0,416`**.
- **Pre-Registriertes Urteil `NO-GO`:** Alle aktiven Strategien (`M1`, `M2`, `M3`, `v1-R2`) fielen in den Kriterien `#2/#3/#5` (und teils `#1/#4/#6`) hart durch — siehe [vollständige Audit-Matrix in docs/v2/06_results_and_findings.md](docs/v2/06_results_and_findings.md#7-vollständige-kill-kriterien-audit-matrix-8-kriterien).

---

## Übergreifendes Fazit aus beiden Versuchen

1. **Es gibt keinen Retail-Algorithmus für garantiert höhere Rendite** — hochliquide Märkte und öffentliche Tagesdaten bieten zu wenig Signal nach Reibung.
2. **Kosten, Fixgebühren und AT-KESt-Realisierungen sind der entscheidende Gegner**, nicht Datenmangel.
3. **Risiko steuert man billiger über Cash-Anteil (`B0b`) als über Timing-Bots.**
4. **Einfache robuste Modelle schlagen komplexes ML** — bei knapper Stichprobenlänge lernt ML primär Rauschen auswendig.
5. **Sauberes Falsifizieren spart echtes Geld:** Beide Versuche haben die Wahrheit empirisch bewiesen, ohne einen einzigen Euro Echtgeld zu verbrennen.

---

## Methodik & Anti-Leakage

- **Keine Lookahead-Leaks:** `T+1 Open`-Execution, kausales `08:00 UTC`-Funding-Alignment, **Truncate-and-Compare (`atol=1e-12`)**.
- **Sauberes Data-Engineering:** Automatische Normalisierung des Binance-Vision-Timestamp-Bruchs (`ms` bis 2024 → `µs` ab 2025), CET/CEST-exaktes XETRA-Sampling (`Europe/Berlin`), `Yahoo Finance v8` + `EZB €STR`-Pipeline.
- **Strenge Validierung:** 15d Purged Walk-Forward (v1), `1D-OAT`-Plateau-Test, Block-Bootstrap, `27,5 %` AT-KESt nach gleitendem Durchschnittspreis (v2), beide `2025+`-Holdout-Tresore gesperrt.

---

## Lokales Overwatch- & Steuerungs-Dashboard

Das Dashboard (`ui/`, Streamlit + Plotly) ist strikt von `src/` entkoppelt und bietet **6 interaktive Bereiche** (inkl. `?tab=overwatch|inspector|backtest|ml|audit|logs` Deep-Links):

| Overwatch & Live-Status | Backtest- & Strategie-Vergleich | Kill-Kriterien-Board & Fold-4-Tresor |
| :---: | :---: | :---: |
| ![Overwatch Dashboard](assets/screenshots/01_dashboard_overwatch.png) | ![Backtest Vergleich](assets/screenshots/02_dashboard_backtest.png) | ![Kill-Kriterien & Tresor](assets/screenshots/03_dashboard_kill_vault.png) |

*(Weitere Tabs: **Markt-, Signal- & Feature-Inspector** mit allen 10 Features & Promo-Zone, **ML-Diagnose & Erklärbarkeit** mit Calibration Curve & Fold-Importances sowie **Paper-Logs & Execution-Audit** mit CSV/JSON-Exports.)*

---

## Projektstruktur & Schnellstart

```text
quant-friction-lab/
├── assets/
│   ├── charts/                        # 5 reproduzierbare Analyse-Charts (PNG)
│   └── screenshots/                   # 3 echte Screenshots des lokalen Dashboards
├── docs/
│   ├── 01–05_*.md                     # Historische Pre-Registration Specs (Versuch 1)
│   ├── 06_results_and_findings.md     # Vollbericht Versuch 1 (BTC-Only & Meta-ML)
│   └── v2/
│       ├── 01–05_*.md                 # Historische Pre-Registration Specs (Versuch 2)
│       └── 06_results_and_findings.md # Vollbericht Versuch 2 (20J Multi-Asset & AT-KESt)
├── scripts/generate_readme_charts.py  # Reproduzierbarer Chart-Generator
├── src/                               # v1 Core + src/v2/ Multi-Asset Core
├── tests/                             # 46 self-contained pytest-Tests (v1 + tests/v2/)
├── ui/                                # Entkoppeltes Streamlit + Plotly Dashboard (6 Views)
├── .github/workflows/ci.yml
├── requirements.txt
└── run_dashboard.sh
```

```bash
# Setup & Tests (laufen ohne lokale Marktdaten)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v

# Versuch 1 (BTC-Spot, Folds 1–3)
python -m src.fetch_data && python -m src.pipeline

# Versuch 2 (20J Multi-Asset + EZB €STR)
python -m src.v2.fetch_data && python -m src.v2.pipeline

# Charts neu erzeugen & Dashboard starten
python scripts/generate_readme_charts.py
./run_dashboard.sh

# Optional: Read-Only Paper-Trading CLI
python -m src.paper_run --dry-run
python -m src.paper_run --sync --candidate ML-LogReg-A --cost A_30
python -m src.paper_run --status
```

### Optional: Täglicher Paper-Run via `cron` (`00:05 UTC`)
```cron
5 1 * * * cd /path/to/quant-friction-lab && .venv/bin/python -m src.paper_run --sync >> data/paper/cron.log 2>&1
```

---

## Sicherheits- & Haftungshinweis

- Ausschließlich öffentliche **Read-Only-Marktdaten-APIs** (`data.binance.vision`, Binance REST, Yahoo Finance v8 JSON, EZB Data Portal). **Keine API-Keys, keine Echtgeld-Orders.**
- Alle Rohdaten, berechneten Reports, SQLite-Zustände und Holdout-Audit-Logs unter `data/` sind über `.gitignore` ausgeschlossen.
- **Keine Anlage- oder Steuerberatung.** Ausschließlich zu Forschungs- und Bildungszwecken.

## Lizenz

Veröffentlicht unter der [MIT License](LICENSE).
