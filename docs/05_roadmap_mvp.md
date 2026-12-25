# 05 – 2-Wochen-MVP-Roadmap (Tag 1–14)

> **Ziel:** In 14 Tagen mit **5–10 Stunden/Woche** (~45–90 Min/Tag oder gebündelte Blöcke) den ersten ehrlichen, leakfreien End-to-End-Beweis bzw. die saubere Falsifikation bauen – **ohne** unnötige Infrastruktur.

---

## 1. Schlanker Tech-Stack & bewusste Verzichte

- **Stack:** Python 3.11+, `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `lightgbm`, `matplotlib`, `requests`, `pytest`.
- **Bewusst *nicht* dabei:** Docker, PostgreSQL/TimescaleDB, Airflow, Cloud-/VPS-Server, fertige Blackbox-Backtest-Frameworks (ein eigener ~120-Zeilen-Backtester in `src/backtest.py` vermeidet versteckte Füll-/Bias-Bugs und bringt den größten Lerneffekt).

### Ziel-Ordnerstruktur (erst ab Tag 1 anlegen)
```text
BTCJumper/
├── docs/          # Diese 5 Planungsdokumente
├── data/          # raw/ und processed/ (Parquet, lokal, nicht in Git)
├── src/           # config.py, fetch_data.py, features.py, backtest.py, model_meta.py, paper_run.py
└── tests/         # test_backtest_costs.py, test_no_lookahead.py
```

---

## 2. Woche 1 – Daten, Backtester & einfache Baselines

| Tag | Aufgabe | Konkretes Deliverable | Prüfbare Bedingung („Done wenn …“) |
| ---: | --- | --- | --- |
| **1** | **Setup & Börsen-Check** | Python-`venv`, Pakete, `src/config.py` (Kosten A/B, Pfade, Zeitfenster). Live-Taker-Fees von Binance EU / Kraken Pro + Verfügbarkeit von `data.binance.vision` prüfen. | `python -c "import pandas, numpy, lightgbm, sklearn, pyarrow"` läuft; echte Gebühren als Notiz in `config.py` eingetragen. |
| **2** | **Spot-Daten (Dataset A)** | `src/fetch_data.py`: `BTCUSDT` Spot `1D` ab `2018-01-01` laden, `decision_time_utc` (= Bar-Close) setzen, als Parquet speichern + Qualitäts-Checks. | `data/processed/spot_1d.parquet` existiert; 0 Duplikate, keine negativen Volumina, Lücken/Downtimes geloggt. |
| **3** | **Derivate-Kontext (Dataset B)** | Perp-Klines & 8h-Funding-Rates ab `2020-01-01` ergänzen; Startdatum von Futures-Metrics (OI) prüfen; per `merge_asof(..., direction="backward")` joinen. | `data/processed/merged_1d.parquet` existiert; Stichprobe beweist: `08:00 UTC`-Funding erscheint erst in der *Folge*-Daily-Bar. |
| **4** | **Eigener Backtester** | `src/backtest.py` (~120 Zeilen): Signal `Close_t` → Fill `Open_{t+1}`, `drifted weight`, Taker-Fee + Slippage, Pflicht-Metriken + Regime-Aufschlüsselung. | `pytest tests/test_backtest_costs.py` grün (prüft u. a. exakten Handrechnung-Testfall für 1 Trade bei 30 & 60 bps RT). |
| **5** | **Benchmarks & Regel-Baselines** | `B0` (Buy & Hold), `B1` (Cash), `R1` (`SMA 50` & einmal `SMA 100` mit ±1 % Puffer), `R2` (Vol-Target 30 %, Band 0,10) auf **Folds 1–3** (`2022–2024`, Holdout 2025+ gesperrt!). | Vergleichstabelle bei **30 / 45 / 60 bps RT** + Equity-Kurve als Plot erstellt; Metriken je Jahr (2022, 2023, 2024) sichtbar. |
| **6** | **10 Kern-Features + Leak-Test** | `src/features.py` mit den 10 Features aus [02_data_and_features.md](02_data_and_features.md) inkl. Promo-Check (2022–23) für Volumen-/Taker-Features. | `pytest tests/test_no_lookahead.py` grün (**Truncate-and-Compare**, `atol=1e-12`). |
| **7** | **Woche-1-Checkpoint (Go/No-Go #1)** | ±20 %-Sensitivitätstest für `R1`/`R2`. Ehrliche Zwischenbewertung: Zeigen Trend/Vol-Filter überhaupt Drawdown-Schutz nach 60 bps? | Kurze Notiz (5–10 Zeilen): Weiter mit ML-Meta-Labeling auf `1D` **oder** zuerst `4h`-Check **oder** Hypothese umformulieren. |

---

## 3. Woche 2 – Labeling, einfaches ML, Kill-Audit & Paper-Dry-Run

| Tag | Aufgabe | Konkretes Deliverable | Prüfbare Bedingung („Done wenn …“) |
| ---: | --- | --- | --- |
| **8** | **Label & Purged Splitter** | Kostenbereinigtes `H=10`-Forward-Label (`> 1,5 %`) + Expanding-Window-Splitter (Folds 1–3 mit **15 Tagen Purge/Embargo**, Holdout 4 strikt ausgeklammert). *(Optional: Triple-Barrier als separate Funktion.)* | Unit-Assertion beweist: Kein Train-Label-Endzeitpunkt überschneidet sich mit dem OOS-Fenster. |
| **9** | **ML-Stufe 2a: L2-LogReg** | `src/model_meta.py`: `Pipeline(StandardScaler, LogisticRegression)` als Meta-Labeling-Filter auf `R1`. Koeffizienten + grobe Kalibrierung prüfen. | OOS-Ergebnisse Folds 1–3 bei 30 / 45 / 60 bps direkt neben `B0`, `R1` und `R2`; Feature-Gewichte ökonomisch geprüft. |
| **10** | **ML-Stufe 2b: LightGBM & Ablation** | Stark beschränktes LightGBM (`max_depth=2..3`, `min_child_samples=50`) + sauberer **Ablations-Check**: Dataset A (Spot-only) vs. Dataset B (+ Funding/Basis). | Klarer Vergleich: Schlägt LightGBM LogReg? Verbessert Funding/Basis OOS wirklich oder nur In-Sample? |
| **11** | **Vollständiges Kill-Kriterien-Audit** | Checkliste aller **7 Kill-Kriterien** aus [04_backtest_and_validation.md](04_backtest_and_validation.md) auf Folds 1–3 + komplette Kosten-Matrix (30–120 bps). | Genau **ein** finaler Kandidat eingefroren (darf ausdrücklich auch `R1`/`R2` sein – oder **„Stopp: kein Edge“**). |
| **12** | **Einmaliger Final-Holdout (Fold 4)** | Unberührter Zeitraum **`2025-01-01` – heute** genau **einmal** für den eingefrorenen Kandidaten + `B0` auswerten. | Ergebnis ungeschönt notiert. **Danach striktes Tuning-Verbot.** (Falsifikation = voller Lernerfolg!) |
| **13** | **Paper-Trading-Dry-Run** | `src/paper_run.py`: 10.000 € virtuell, holt täglich nach `00:05 UTC` die abgeschlossene Kerze + aktuellen Live-Bid/Ask-Snapshot (misst echten Spread!), loggt Zielgewicht & virtuelle Trades in CSV/JSON. | Ein vollständiger manueller Dry-Run (oder lokaler `launchd`/`cron`-Job) läuft sauber ohne Fehler und schreibt ein Logfile. |
| **14** | **Retrospektive & Entscheidung** | Kurzes Abschluss-Memo (1 Seite): Was wurde widerlegt, was hat überlebt, wo lagen Bugs/Überraschungen? Entscheidung: **30 Tage Paper-Beobachtung** vs. **sauber beenden / neue Hypothese**. | Projektzustand reproduzierbar und dokumentiert. Optionaler 10 € Live-API-Smoke-Test *nur* als technisches Experiment ganz am Ende – niemals als Strategie-Beweis. |

---

## 4. Arbeitsregeln gegen typische Lern-Fallen

1. **Keine Abkürzungen bei Tests:** Überspringe Tag 4 (`test_backtest_costs.py`) und Tag 6 (`test_no_lookahead.py`) niemals – die meisten „sensationellen“ Anfänger-Backtests sind schlicht Bugs in einer der beiden Stellen.
2. **Kein Holdout-Spicken:** Schau vor Tag 12 keine einzige Kennzahl aus `2025-01+` an.
3. **Zeitboxen halten:** Wenn Tag 2 oder Tag 3 (Daten-Format-Details) länger dauert, reduziere Scope (z. B. OI-Metrics weglassen), statt das Projekt aufzugeben.
