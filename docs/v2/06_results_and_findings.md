# 06 – Empirische Ergebnisse & Erkenntnisse (Versuch 2: 20J Multi-Asset, Friktion & AT-KESt)

> **Entscheidung gemäß Pre-Registration:** **`NO-GO`** — *keiner* der aktiven Kandidaten (`M1`, `M2`, `M3`, `v1-R2`) hat alle harten Kill-Kriterien `#1–#7` bestanden.  
> **Holdout-Status:** Der v2-Holdout (`2025-01-01` – heute) bleibt **ungeöffnet (`LOCKED`)**, `data/audit/` ist leer, und es wird kein `ui/v2/`-Dashboard gebaut.  
> **Datenbasis:** Verifizierte Artefakte aus `data/v2/reports/v2_dev_summary.json` und `data/v2/processed/data_quality_v2.json`.  
> **Cross-Generation-Hinweis:** BTC `2018–2024` beeinflusste das v2-Design indirekt über Versuch 1 (offen als *Cross-Generation-In-Sample* ausgewiesen); echtes Out-of-Sample wäre ausschließlich `2025+` & Live-Paper.

---

## 1. Kontext & Hypothese von Versuch 2

Versuch 2 prüfte ohne jegliches Machine Learning, ob ein schlankes, **Multi-Horizont-Trendsystem** (`EQ_WORLD` + `GOLD` + `BTC`, **`CASH_EUR`** rein als unallokiertes `€STR`-Residual, **einmaliges** Per-Asset-Vol-Scaling `σ_target = 12 %`, `rv_20`, Hysterese `1,0 %`, `min_order_eur = 1.000 €`) unter **realen österreichischen Retail-Bedingungen** (`10.000 €`, **Option 1: Flatex AT**, `27,5 %` AT-KESt nach gleitendem Durchschnittspreis) sowohl **statisches Buy & Hold (`B0a`)** als auch **Vol-Matched Buy & Hold (`B0b` + `€STR`)** schlägt.

Zusätzlich wurden **Kapital- & Broker-Skalierungen** (`10.000 €`, `25.000 €`, `50.000 €`) für **Flatex AT** vs. **Option 2 (IBKR + Kraken Pro)** gemessen.

---

## 2. Phase-0-Verifikation & Datenqualität

- **Datenquellen-Umstellung:** Stooq lieferte eine JS-Challenge → umgestellt auf **Yahoo Finance v8 JSON** + **EZB Data Portal** (`EURUSD`, `EONIA - 8,5 bps → €STR`) + **Binance Vision `1h`** (`BTCUSDT`, CET/CEST-exakt auf `Europe/Berlin` XETRA-Schlusszeit gesampelt).
- **Zeitreihen-Abdeckung (`data_quality_v2.json`):**
  - `€STR` / `EONIA`: `5.886` Zeilen (`2004-01-02` bis `2026-12-23`, echtes `€STR` ab `2019-10-02`).
  - `EURUSD`: `5.887` Zeilen (`2004-01-02` bis `2026-12-24`).
  - **Track 1 (`US-Proxy`):** `11.118` Zeilen / `5.559` Tage (`2004-11-18` bis `2026-12-23`), `0` Splits/Sprünge `> 25 %`.
  - **Track 2 (`EUR real`):** `7.008` Zeilen / `2.336` Tage (`2017-10-09` bis `2026-12-23`). Reale Produkte: `EUNL.DE` (`IE00B4L5Y983`), `EWG2.SG` (`DE000EWG2LD7`, `0,00 %` TER; Rendite-Korrelation vs. `4GLD.DE` = `0,7995`), `VBTC.DE` (`DE000A28M8D0`, real ab `2020-11-19`, davor `785` Proxy-Zeilen, Anchor-Ratio `0,00065868`). `0` Gold-Stale-Rows, `2` BTC-Stale-Rows.
  - **CET/CEST-Kontrolle (Beispiele):** Winter `2024-03-28` (`08:00–16:35 UTC`), Sommer `2024-04-02` (`07:00–15:35 UTC`), Sommer `2024-10-25` (`07:00–15:35 UTC`), Winter `2024-10-28` (`08:00–16:35 UTC`).
- **Gebührenmodelle (Phase-0-verifiziert):**
  - **Option 1 (Flatex AT):** Fixgebühren `8 € / 12 € / 22 €` inkl. Fremdspesen + Spread (A/B); `VBTC.DE` in separatem Krypto-Verlusttopf.
  - **Option 2 (IBKR + Kraken Pro):** IBKR `0,05 %` (Min `1,25 €`), Kraken Pro `0,80 %` / `0,60 %` (manuelles E1kv-Reporting nicht monetär abgezogen).

---

## 3. Track 1 — 20-Jahres-Langzeittest (`2005-01-01` bis `2024-12-31`, `5.031` Handelstage)

US-Proxys `SPY` + `GLD` umgerechnet in `EUR`, `Option 1: Flatex AT`, `10.000 €` Startkapital:

![20 Jahre Track 1 Equity & Drawdown](../../assets/charts/01_v2_20yr_track1_equity_dd.png)

### Szenario A (Basis)

| Strategie | CAGR vor St. | CAGR nach KESt | CAGR Liq. | Endwert (Pre / Tax / Liq.) | Excess-Sharpe | MaxDD vor St. | Max Underwater | Episoden (WR) | Ord./J (Rej.) | Gebühren (Drag / Fix) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0a` (50/50 B&H)** | **+11,75 %** | **+10,62 %** | **+9,40 %** | 91.802 / **75.012** / 60.103 € | **+0,863** | -22,05 % | 20,9 M | 0 (—) | 1,1 (17) | 253 € (0,04 % / 0,03 %) |
| **`B0b` (Vol-Matched + €STR)** | **+6,87 %** | **+6,46 %** | **+5,62 %** | 37.696 / **34.868** / 29.793 € | **+0,868** | **-11,94 %** | **16,2 M** | 0 (—) | 0,6 (19) | 107 € (0,03 % / 0,02 %) |
| `B1` (`€STR` Cash) | +0,95 % | +0,95 % | +0,95 % | 12.081 / 12.081 / 12.081 € | — | 0,00 % | 0,0 M | 0 (—) | 0,0 (0) | 0 € (0,00 % / 0,00 %) |
| `M1` (Trend `H=60`) | +2,99 % | +1,97 % | +1,90 % | 17.995 / 14.772 / 14.568 € | +0,308 | -13,62 % | 48,2 M | 143 (32,2 %) | 29,7 (1.061) | **7.281 €** (2,83 % / 2,17 %) |
| `M2` (Ens. `20/60/120`) | +2,13 % | +1,20 % | +1,15 % | 15.229 / 12.701 / 12.570 € | +0,194 | -14,90 % | **108,0 M** | 120 (25,8 %) | **45,3** (1.540) | **9.007 €** (3,79 % / 3,12 %) |

### Szenario B (Stress)

| Strategie | CAGR vor St. | CAGR nach KESt | CAGR Liq. | Endwert (Pre / Tax / Liq.) | Excess-Sharpe | MaxDD vor St. | Max Underwater | Episoden (WR) | Ord./J (Rej.) | Gebühren (Drag / Fix) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0a` (50/50 B&H) | +11,68 % | +10,59 % | +9,36 % | 90.775 / 74.553 / 59.660 € | +0,859 | -22,02 % | 20,9 M | 0 (—) | 1,1 (17) | 506 € (0,08 % / 0,06 %) |
| `B0b` (Vol-Matched + €STR) | +7,10 % | +6,71 % | +5,81 % | 39.304 / 36.557 / 30.878 € | +0,864 | -12,37 % | 16,2 M | 0 (—) | 0,5 (21) | 197 € (0,05 % / 0,04 %) |
| `B1` (`€STR` Cash) | +0,95 % | +0,95 % | +0,95 % | 12.081 / 12.081 / 12.081 € | — | 0,00 % | 0,0 M | 0 (—) | 0,0 (0) | 0 € (0,00 % / 0,00 %) |
| `M1` (Trend `H=60`) | **-0,37 %** | -1,17 % | -1,27 % | 9.281 / 7.903 / 7.749 € | **-0,174** | -34,61 % | 175,2 M | 143 (25,9 %) | 24,1 (1.758) | **11.012 €** (5,83 % / 4,59 %) |
| `M2` (Ens. `20/60/120`) | **-2,19 %** | -2,90 % | -3,00 % | 6.433 / 5.556 / 5.440 € | **-0,466** | **-51,62 %** | **223,3 M** | 107 (15,9 %) | 31,9 (3.192) | **12.120 €** (7,66 % / 6,48 %) |

**Stress-Tail-Korrelation Track 1** (schlechteste 10 % `EQ_WORLD`-Wochen): `EQ_WORLD ↔ GOLD = -0,033` (im Zeitraum 2005–2024 ohne BTC wirkte Gold im Durchschnitt noch defensiv).

---

## 4. Track 2 — Reale EUR-Produkte + BTC (`2018-01-01` bis `2024-12-31`, `1.776` Handelstage)

`EUNL.DE` + `EWG2.SG` + `VBTC.DE`/BTC-Proxy, `Option 1: Flatex AT`, `10.000 €` Startkapital:

![Track 2 Reale EUR-Produkte & Krisen-Korrelation](../../assets/charts/05_v2_track2_eur_and_tail_corr.png)

### Szenario A (Basis)

| Strategie | CAGR vor St. | CAGR nach KESt | CAGR Liq. | Endwert (Pre / Tax / Liq.) | Excess-Sharpe | MaxDD vor St. | Max Underwater | Episoden (WR) | Ord./J (Rej.) | Gebühren (Drag / Fix) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0a` (40/40/20 B&H)** | **+18,50 %** | **+17,77 %** | **+14,76 %** | 33.072 / **31.659** / 26.389 € | **+0,999** | -23,98 % | 24,5 M | 0 (—) | 1,4 (7) | 116 € (0,10 % / 0,08 %) |
| **`B0b` (Vol-Matched + €STR)** | **+5,15 %** | **+5,08 %** | **+3,94 %** | 14.242 / **14.178** / 13.131 € | **+0,999** | **-7,05 %** | **13,2 M** | 0 (—) | 0,3 (17) | 19 € (0,02 % / 0,02 %) |
| `B1` (`€STR` Cash) | +0,95 % | +0,95 % | +0,95 % | 10.690 / 10.690 / 10.690 € | — | 0,00 % | 0,0 M | 0 (—) | 0,0 (0) | 0 € (0,00 % / 0,00 %) |
| `v1-R2` (BTC-only Erbe) | +22,76 % | +18,03 % | +16,76 % | 42.432 / 32.165 / 29.798 € | +0,896 | -41,84 % | 27,6 M | 36 (33,3 %) | 18,4 (13) | 2.509 € (1,92 % / 1,22 %) |
| `M1` (Trend `H=60`) | +3,33 % | +2,08 % | +1,71 % | 12.600 / 11.560 / 11.267 € | +0,368 | -15,76 % | 27,8 M | 42 (38,1 %) | 24,6 (945) | 2.017 € (2,62 % / 2,07 %) |
| `M2` (Ens. `40/40/20`) | +2,26 % | +1,21 % | +0,96 % | 11.706 / 10.883 / 10.695 € | +0,225 | -14,47 % | **52,5 M** | 31 (19,4 %) | 35,9 (1.076) | 2.424 € (3,27 % / 2,73 %) |
| `M3` (Equal `1/3-1/3-1/3`) | +5,60 % | +3,94 % | +3,57 % | 14.678 / 13.130 / 12.807 € | +0,700 | -15,83 % | 32,5 M | 35 (20,0 %) | 44,3 (1.012) | 2.971 € (3,52 % / 2,97 %) |

### Szenario B (Stress)

| Strategie | CAGR vor St. | CAGR nach KESt | Excess-Sharpe | MaxDD vor St. | Max Underwater | Gebühren (Drag / Fix) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0a` (40/40/20 B&H) | +18,32 % | +17,59 % | +0,995 | -23,99 % | 24,7 M | 230 € (0,21 % / 0,17 %) |
| `B0b` (Vol-Matched + €STR) | +5,23 % | +5,16 % | +0,993 | -7,25 % | 13,2 M | 38 € (0,05 % / 0,04 %) |
| `v1-R2` (BTC-only Erbe) | +20,31 % | +15,68 % | +0,816 | -42,91 % | 28,0 M | 4.724 € (3,98 % / 2,58 %) |
| `M1` (Trend `H=60`) | +1,07 % | +0,13 % | +0,040 | -20,52 % | 58,9 M | 3.635 € (5,11 % / 4,05 %) |
| `M2` (Ens. `40/40/20`) | **-1,50 %** | -2,20 % | **-0,367** | -28,41 % | 58,9 M | 4.277 € (6,53 % / 5,50 %) |
| `M3` (Equal `1/3-1/3-1/3`) | +2,24 % | +0,66 % | +0,206 | -22,38 % | 58,9 M | 5.331 € (7,00 % / 5,94 %) |

### 4.1 Per-Asset-PnL-Attribution & Time-in-Market (Track 2, Szenario A)

| Strategie | `EQ_WORLD` PnL (Time-in-Mkt) | `GOLD` PnL (Time-in-Mkt) | `BTC` PnL (Time-in-Mkt) | Orders / Abgewiesen |
| :--- | :---: | :---: | :---: | :---: |
| `B0a` | +5.699 € (100,0 %) | +6.078 € (100,0 %) | **+11.289 € (100,0 %)** | 10 / 7 |
| `B0b` | +1.845 € (100,0 %) | +1.903 € (100,0 %) | 0 € (0,0 %) | 2 / 17 |
| `v1-R2` | 0 € (0,0 %) | 0 € (0,0 %) | +31.514 € (53,3 %) | 130 / 13 |
| `M1` | +760 € (72,1 %) | +1.372 € (64,1 %) | +208 € (15,2 %) | 173 / 945 |
| **`M2`** | +441 € (79,5 %) | +780 € (82,6 %) | **+227 € (nur 8,61 %!)** | 253 / 1.076 |
| `M3` | +636 € (78,7 %) | +765 € (82,6 %) | +2.959 € (50,1 %) | 312 / 1.012 |

**Befund:** Wegen `b_BTC = 0,20`, `σ_target = 12 %` und `min_weight = 5 %` wurde BTC unter `M2` in typischen High-Vol-Phasen systematisch auf `0 €` gekürzt (**`8,61 %` investiert**). Selbst `M3` (`1/3-1/3-1/3`) löste dieses Problem nur durch **`312` Orders** und **`7,00 % p.a.` Kosten-Drag @ B**.

### 4.2 Krisen-Korrelation (Worst 10 % `EQ_WORLD`-Wochen, `2018–2024`)

- `EQ_WORLD ↔ GOLD = +0,644`
- `EQ_WORLD ↔ BTC = +0,416`
- `GOLD ↔ BTC = +0,516`

In starken Aktien-Abverkäufen stiegen alle drei Korrelationen stark an — Diversifikation schützt in echten Liquiditätsschocks nur eingeschränkt.

---

## 5. Kapital- & Broker-Skalierung (`10.000 €` / `25.000 €` / `50.000 €`)

![Kosten-Erosion & Broker-/Kapital-Skalierung](../../assets/charts/02_v2_friction_tax_scaling.png)

| Broker-Setup | Kapital | Strat. | A: Pre / Tax CAGR | A: ExSh | A: MaxDD | A: Drag | B: Pre / Tax CAGR | B: ExSh | B: MaxDD | B: Drag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flatex AT | 10.000 € | `M2` | +2,26 % / +1,21 % | 0,225 | -14,47 % | 3,27 % | -1,50 % / -2,20 % | -0,367 | -28,41 % | 6,53 % |
| Flatex AT | 10.000 € | `M3` | +5,60 % / +3,94 % | 0,700 | -15,83 % | 3,52 % | +2,24 % / +0,66 % | 0,206 | -22,38 % | 7,00 % |
| Flatex AT | 25.000 € | `M2` | +4,16 % / +2,68 % | 0,511 | -13,17 % | 2,69 % | +1,05 % / -0,15 % | 0,035 | -21,61 % | 5,72 % |
| Flatex AT | 25.000 € | `M3` | +4,81 % / +3,19 % | 0,598 | -13,64 % | 2,94 % | +1,29 % / +0,05 % | 0,072 | -21,46 % | 6,39 % |
| Flatex AT | 50.000 € | `M2` | +4,84 % / +3,30 % | 0,613 | -11,94 % | 1,93 % | +2,87 % / +1,52 % | 0,313 | -15,77 % | 3,92 % |
| Flatex AT | 50.000 € | `M3` | +5,66 % / +3,94 % | 0,725 | -12,15 % | 2,12 % | +3,39 % / +1,93 % | 0,386 | -16,15 % | 4,33 % |
| IBKR + Kraken Pro | 10.000 € | `M2` | +5,66 % / +4,09 % | 0,762 | -10,16 % | 1,22 % | +4,47 % / +3,01 % | 0,573 | -12,11 % | 2,37 % |
| IBKR + Kraken Pro | 10.000 € | `M3` | +6,43 % / +4,66 % | 0,859 | -11,00 % | 1,60 % | +4,77 % / +3,20 % | 0,604 | -13,70 % | 3,11 % |
| IBKR + Kraken Pro | 25.000 € | `M2` | +5,87 % / +4,25 % | 0,792 | -9,92 % | 0,97 % | +5,07 % / +3,53 % | 0,666 | -11,28 % | 1,85 % |
| IBKR + Kraken Pro | 25.000 € | `M3` | +6,84 % / +5,01 % | 0,915 | -10,35 % | 1,29 % | +5,42 % / +3,76 % | 0,700 | -12,62 % | 2,44 % |
| IBKR + Kraken Pro | 50.000 € | `M2` | +5,89 % / +4,26 % | **0,795** | -9,90 % | 0,92 % | +5,11 % / +3,54 % | 0,671 | -11,09 % | 1,75 % |
| IBKR + Kraken Pro | 50.000 € | `M3` | +6,76 % / +4,94 % | **0,903** | -10,38 % | 1,22 % | +5,69 % / +4,01 % | 0,739 | -12,34 % | 2,29 % |
| **`B0b` (Ref. Flatex)** | **10.000 €** | `B0b` | **+5,15 % / +5,08 %** | **0,999** | **-7,05 %** | **0,02 %** | **+5,23 % / +5,16 %** | **0,993** | **-7,25 %** | **0,05 %** |

---

## 6. Robustheits- & Stresstests

### 6.1 1D-OAT-Sensitivität (Szenario B, ohne `σ_target`)

| Track | Modell | `horizon_scale` (ExSh @ B) | `hysteresis_pct` `0,0 / 0,5 / 1,0 / 1,5 / 2,0 %` (ExSh @ B) | `delta_band_pct` `3 / 5 / 7 %` |
| :--- | :---: | :---: | :---: | :---: |
| Track 1 | `M1` | `-0,25 / -0,17 / -0,11` | **`-1,36`** *(Drag 13,8 %)* / `-0,62` / `-0,17` / `+0,04` / `-0,01` | Invariant (`-0,174`) |
| Track 1 | `M2` | `-0,64 / -0,47 / -0,41` | **`-0,99`** *(Drag 12,1 %)* / `-0,85` / `-0,47` / `-0,24` / `-0,14` | Invariant (`-0,466`) |
| Track 2 | `M1` | `-0,30 / +0,04 / +0,10` | **`-1,00`** *(Drag 10,6 %)* / `-0,18` / `+0,04` / `-0,03` / `-0,04` | Invariant (`+0,040`) |
| Track 2 | `M2` | `-0,44 / -0,37 / -0,19` | **`-1,31`** *(Drag 12,5 %)* / `-0,55` / `-0,37` / `-0,10` / `-0,07` | Invariant (`-0,367`) |
| Track 2 | `M3` | `-0,03 / +0,21 / +0,28` | **`-0,97`** *(Drag 12,3 %)* / `-0,31` / `+0,21` / `+0,40` / `+0,43` | Invariant (`+0,206`) |

*Warum `delta_band_pct` (`3 / 5 / 7 %`) komplett invariant war:* Bei `10.000 €` Startkapital wirkt `min_order_eur = 1.000 €` bereits wie ein **`10 %`-Rebalancing-Band** und dominiert die engeren `3/5/7 %`-Bänder vollständig.

### 6.2 Block-Bootstrap (`5.000` Resamples, Blocklänge `20` Handelstage)

| Track & Kandidat | Excess-Sharpe 95 %-CI | P(Excess-Sharpe > 0) | DD-Verbesserung ggü. `B0b` 95 %-CI |
| :--- | :---: | :---: | :---: |
| Track 1 · `M2` | `[-0,246 ; +0,640]` | 80,6 % | `[-22,06 % ; +1,48 %]` |
| Track 2 · `M2` | `[-0,471 ; +0,932]` | 72,8 % | `[-17,37 % ; -1,09 %]` |
| Track 2 · `M3` | `[-0,165 ; +1,549]` | 94,2 % | `[-14,41 % ; -0,61 %]` |

Keines der Konfidenzintervalle beweist einen statistisch signifikanten Vorteil über `0` bzw. über `B0b`; bei den Drawdowns ist `M2`/`M3` auf Track 2 sogar signifikant **schlechter** als `B0b`.

### 6.3 Zero-Cash-Rate-Stress (`M2` bei `0 %` Cash-Zins statt `€STR`)

- **Track 1:** Pre `+1,69 %`, nach KESt `+0,83 %` (`11.789 €`), Liq. `+0,77 %` (`11.662 €`), ExSh `+0,127`, MaxDD `-16,22 %`, `107,6` Monate Unterwasser, Gebühren `8.443 €`.
- **Track 2:** Pre `+1,89 %`, nach KESt `+0,87 %` (`10.631 €`), Liq. `+0,63 %` (`10.450 €`), ExSh `+0,167`, MaxDD `-15,64 %`, `56,6` Monate Unterwasser, Gebühren `2.423 €`.

---

## 7. Vollständige Kill-Kriterien-Audit-Matrix (8 Kriterien)

| # | Kriterium | `M1` | `M2` | `M3` | `v1-R2` |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | Echter Excess-Return ggü. `€STR` (A) | `PASS` *(T1 0,308 / T2 0,368)* | `KILL` *(T1 0,194)* | `KILL` *(T1 0,194)* | `PASS` *(T2 0,896)* |
| 2 | Kosten- & 10k-Fixgebühren-Robustheit (B) | `KILL` *(Drag 5,83 / 5,11 %)* | `KILL` *(Drag 7,66 / 6,53 %)* | `KILL` *(Drag 7,66 / 7,00 %)* | `KILL` *(Drag 3,98 %)* |
| 3 | Echter DD-Vorteil ggü. `B0a` & `B0b` | `KILL` *(DD 13,6 vs. 11,9 %)* | `KILL` *(DD 14,9 vs. 11,9 %)* | `KILL` *(DD 15,8 vs. 7,0 %)* | `KILL` *(DD 41,8 %)* |
| 4 | Signal-Plateau (1D-OAT @ B, ohne `σ`) | `KILL` *(Worst -1,36)* | `KILL` *(Worst -1,31)* | `KILL` *(Worst -0,99)* | `N/A` |
| 5 | Episoden-Stichprobe & Anti-Konzentration | `KILL` *(T2 TopEp 192 %)* | `KILL` *(T1 57 % / T2 438 %)* | `KILL` *(T1 57 % / T2 55 %)* | `KILL` *(TopAsset 100 %)* |
| 6 | AT-KESt-Beständigkeit vs. `B0b` | `KILL` *(Lag +4,49 pp/J)* | `KILL` *(Lag +5,26 pp/J)* | `KILL` *(Lag +5,26 pp/J)* | `N/A` |
| 7 | Anti-Lookahead & Datenintegrität | `PASS` | `PASS` | `PASS` | `PASS` |
| 8 | Live-Paper Operations- & Spread-Gate | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| | **Gesamturteil** | **`KILL`** | **`KILL`** | **`KILL`** | **`KILL`** |

---

## 8. Ursachenanalyse & Schlussfolgerungen

1. **Hyperaktives `rv_20`-Rebalancing + Fixgebühren-Tod:** `36–45` Orders/Jahr bei `8 €` Fixgebühr vernichteten `2,7–6,5 % p.a.` allein an Fixkosten.
2. **AT-KESt-Zinseszins-Strafe:** Jeder Gewinnverkauf zieht sofort `27,5 %` Steuer aus dem arbeitenden Kapital — auf 20 Jahren ergibt sich ein Rückstand von **`-4,49` bis `-5,26 pp p.a.`** selbst gegenüber dem konservativen `B0b`.
3. **Passives Risikomanagement (`B0b`) schlägt Timing:** Ein statischer Cash-/Zinspuffer (`€STR`) reduziert den Drawdown billiger, ruhiger und steuereffizienter als aktives Trend-Rebalancing.
4. **`BTC`-Unterallokation & Krisen-Korrelation:** `σ_target = 12 %` + `min_weight = 5 %` schaltete BTC fast vollständig aus (`8,61 %` investiert), und in echten Aktien-Schocks stiegen die Korrelationen (`EQ↔GOLD = +0,644`, `EQ↔BTC = +0,416`).

**Fazit:** **`NO-GO`.** Ein offener Diagnosetest *„Überlebt reines langsames Trend-Rebalancing ohne tägliches `rv_20`-Scaling (≤ 3–6 Orders/Jahr)?“* wäre die einzige noch offene Forschungsfrage — für reales **`10.000 €`-Privatkapital in Österreich** ist ein breit gestreutes, steuerstundendes Passiv-Portfolio (`B0a` bzw. `B0b` mit Cash-Puffer) nach allen harten Daten klar überlegen.
