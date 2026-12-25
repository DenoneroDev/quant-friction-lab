# 02 – Anlageuniversum, Datenquellen & Zeitsynchronisation (BTCJumper v2)

> **Kernfrage:** Wie konstruieren wir ein **kleines, echtes Multi-Asset-Universum**, beschaffen **reproduzierbare, fehlergeprüfte Historien** ohne Gratis-Daten-Illusionen und synchronisieren **24/7-Krypto mit XETRA-Handelszeiten** strikt ohne Lookahead?

**Dokumenten-Status:** Verbindliche Spezifikation (Entwurf vor Phase-0-Faktenprüfung). Jede nicht live bestätigte ISIN, TER, Handelsplatz-Eigenschaft und Datenverfügbarkeit ist mit **`[PHASE-0 VERIFIZIEREN]`** markiert.

---

## 1. Finales Ziel-Universum (`N = 3` Risiko-Assets + `1` Cash-Residual)

| Kürzel | Anlageklasse | Rolle / Ökonomische Risikoprämie | Erwartete Krisen-Korrelation | Option 1 (Primär: XETRA) | Option 2 (Sekundär: IBKR + Spot) | AT-Steuerfokus `[PHASE-0 VERIFIZIEREN]` |
| --- | --- | --- | --- | --- | --- | --- |
| **`EQ_WORLD`** | Globale Aktien | Langfristige Unternehmensgewinn- & Risikoprämie | Hoch in Aktien-/Liquiditätsschocks | **`EUNL.DE`** (iShares Core MSCI World UCITS ETF Acc, `IE00B4L5Y983`, TER `0,20 %`, XETRA `EUR`, seit `2009-09-25`, Stückpreis `~131 €`) | Identischer UCITS-ETF auf IBKR | **ÖKB-Meldefonds = Ja** (AgE-pflichtig, `27,5 % KESt`, Wertpapier-Topf) |
| **`GOLD`** | Edelmetall (Spot-nah) | Inflations-/Währungs- & Geopolitik-Hedge, kein Zins-/Kreditrisiko | Niedrig bis leicht negativ in Aktien-Crashs; gemischt bei scharfem Realzins-Schock (`2022`) | **`EWG2.SG`** (EUWAX Gold II, `DE000EWG2LD7`, TER `0,00 %`, keine Flatex-Verwahrgebühr, Stuttgart `EUR`, seit `2017-10-09`, Stückpreis `~111 €`; Kreuzcheck vs. `4GLD.DE`) | Identischer EUR-Gold-ETC (`EWG2.SG`) auf IBKR | `27,5 % KESt` beim Börsenverkauf (keine 1J-Steuerfreiheit ohne Auslieferung), Wertpapier-Topf |
| **`BTC`** | Krypto (Store-of-Value / High-Beta) | Frühe Adoption & Liquiditäts-/Momentum-Prämie | Sehr hoch in Risk-Off-Phasen (`2022`, `2020-03`); eigenständige Zyklik | **`VBTC.DE`** (VanEck Bitcoin ETN A, `DE000A28M8D0`, TER `1,00 %`, XETRA `EUR`, ab `2020-11-19`, Stückpreis `~23 €`) + davor Binance `1h`-Proxy | Echtes Spot `BTC/EUR` (Kraken; Historie aus Binance `BTCUSDT 1h / EURUSD`) | Option 1: `27,5 % KESt`, **separater Krypto-Verlusttopf** bei Flatex AT; Option 2: `27,5 % KESt` (`E1kv`) |
| **`CASH_EUR`** | **Residual-Anker** *(kein Risiko-Asset!)* | Kapitalschutz & Trockenpulver (`w_cash = 1 - ∑w_risky`) | `0` | EUR-Verrechnungskonto / Geldmarkt (`€STR`-Referenz) | 2 getrennte Cash-Silos (`IBKR EUR`, `Kraken EUR`) | ggf. `25 %` (Bankzins) bzw. `27,5 %` (Geldmarkt-ETF) |

### Bewusst **ausgeschlossene** Instrumente (mit Begründung)

| Ausgeschlossen | Grund |
| --- | --- |
| **`ETH` & Altcoins** | `0,85–0,95` Crash-Korrelation zu `BTC` → **Scheindiversifikation**, frisst `BTC`-Ordergröße und erhöht E1kv-/Custody-Komplexität. |
| **Staatsanleihen (kurz- bis mittelfristig) im `10k`-Kern** | Bei `10.000 €` erzeugt ein 4. Risiko-Asset kleinere Buckets (`~2.500 €`) und mehr Fixgebühr-Reibung; kurzlaufende Anleihen (`2–4 %` Vol) würden im Vol-Parity-Ansatz zudem Kapital fressen. `CASH_EUR` (`€STR`) bildet den defensiven Anker sauberer und gebührenfrei ab. *(Mittelfristige Anleihen `IEF` werden nur als Kontext im Proxy-Check geprüft, nicht als Pflicht-Asset im `10k`-Portfolio.)* |
| **`PAXG` (tokenisiertes Gold)** | Dünnere Orderbücher, Smart-Contract-/Emittentenrisiko und `0,30–0,60 %` Krypto-Taker-Kosten statt liquidem EUR-ETC. |
| **Sektor-/Factor-ETFs, Rohstoff-Baskets** | Höhere TER, Overfitting-Gefahr bei Instrumentenwahl, zu kleine Ordergrößen bei `10.000 €`. |
| **Perpetual Futures / Leverage / Short-ETPs** | MiCA-/Retail-Restriktionen, Liquidations- & Pfadrisiko, Finanzierungskosten (Carry in v2 explizit verboten). |

---

## 2. Zwei ehrlich getrennte Historien-Tracks (Gratis-Daten-Falle offenlegen!)

Kostenlose Yahoo-/Stooq-Historien für europäische UCITS-ETFs sind notorisch lückenhaft (Split-Fehler, fehlende Ausschüttungs-Adjustierung, kurze Auflagedaten wie `VWCE` erst seit 2019). Deshalb werden **zwei strikt getrennte Daten-Tracks** gefahren:

| Track | Zeitraum (Dev / Holdout) | Instrumente | Datenquellen | Rolle & Ehrlichkeitshinweis |
| --- | --- | --- | --- | --- |
| **Track 1 — Langfrist-Mechanik-Stresstest** *(ohne BTC)* | **`2005-01-01` – `2024-12-31`** *(Regime-Check: GFC `2008`, Eurokrise `2011`, COVID `2020`, Zinsschock `2022`)* | **`SPY`** (US-Aktien-Proxy) + **`GLD`** (Gold-Proxy) + **`EURUSD`** + **`EONIA`/`€STR`** *(optional `IEF` nur deskriptiv)* | **Yahoo Finance v8 JSON API** (Stooq blockiert per JS-Challenge; verifiziert: `SPY` ab `2004-01-02`, `GLD` ab `2004-11-18`, `0` Jumps >25%) + **EZB Data Portal** (`EXR/D.USD.EUR.SP00.A`, `EON/D.EONIA_TO.RATE`, `EST/B.EU000A2X2A25.WT`) | **Reiner Proxy-Mechanik-Test!** Abweichende Handelszeiten (NYSE vs. XETRA), andere TER, US-Quellensteuer, kein `BTC`. Darf **nicht** mit realen EUR-UCITS-Renditen verwechselt werden. |
| **Track 2 — Reale EUR-Produkt-Historie** *(inkl. BTC)* | Dev: **`2018-01-01` – `2024-12-31`** · **Holdout: `2025-01-01` – heute** *(gesperrt!)* | **`EUNL.DE`**, **`EWG2.SG`**, **`VBTC.DE`** (ab `2020-11-19`; Proxy davor!) + **`€STR`** | **Yahoo Finance v8 JSON API** (`EUNL.DE` ab `2009-09-25`, `EWG2.SG` ab `2017-10-09`, `VBTC.DE` ab `2020-11-19`, Kreuzcheck `4GLD.DE`) + **`data.binance.vision` (`BTCUSDT 1h`)** + **EZB Data Portal** (`EURUSD`, `€STR`) | **Reale Portfolio- & Kosten-Simulation.** Vor `2020-11-19` wird `BTCUSDT 1h / EURUSD` abzgl. `1,00 % / 252` TER-Drag und am Stichtag nahtlos ratio-skaliert als `is_proxy = True` eingesetzt. **`BTC 2018–2024` ist Cross-Generation-In-Sample!** |

### Bekannte Daten-Fallstricke (verbindlich abzufangen)
1. **`data.binance.vision` Timestamp-Trap (`ms` vs. `µs`):** Spot-Kline-ZIPs nutzen bis Ende `2024` Millisekunden (13-stellig) und ab `2025-01-01` Mikrosekunden (16-stellig). Zwingende automatische Normalisierung auf `datetime64[ns, UTC]` inkl. Unit-Test (aus v1 übernommen).
2. **`BTC/EUR` vs. `BTCUSDT × EURUSD`:** `BTCEUR` auf Binance hat deutlich kürzere Historie als `BTCUSDT` (ab `2017`). Bis `BTCEUR` sauber verfügbar ist, erfolgt die Umrechnung konsistent über `BTCUSDT / EURUSD` (EZB-Referenzkurs bzw. Intraday-FX `[PHASE-0 VERIFIZIEREN]`), danach Kreuzcheck gegen reale `BTCEUR`-Kurse.
3. **Stooq-/Yahoo-Qualitätsfehler bei `.DE`-ETFs:** Split-Artefakte (10×-Sprünge), Tage mit `Volume = 0`, fehlende `Adj Close`-Adjustierung bei Ausschüttern und stille Ticker-Umbenennungen müssen explizit geprüft werden (automatischer Jump-Check: `|r_1d| > 25 %` außerhalb bekannter Crash-Tage bricht den Build hart ab!).
4. **`EONIA` → `€STR` Übergang (Oktober 2019 / Januar 2022):** Historische EUR-Geldmarktreihe vor `€STR`-Start (`2019-10-02`) nahtlos aus `EONIA - 8,5 bps` (offizieller EZB-Spread) bis `2019-10-01` und danach `€STR` zusammensetzen. `[PHASE-0 VERIFIZIEREN]`
5. **Strukturbruch-Markierungen (nur Transparenz, kein Filter):** Binance `0 %`-Fee-Promo (`2022-07-08` – `2023-03-22`) wird als Metadaten-Flag mitgeführt; `BTC`-ETP-Einführung/US-Spot-ETF-Start (`Jan 2024`) als Kontext annotiert.

---

## 3. Ziel-Dateischema (lokales Raw-Caching + `Parquet`)

Alle Downloads werden **einmalig roh gecacht** unter `data/v2/raw/` (kein redundantes Nachladen) und normalisiert nach `data/v2/processed/*.parquet` geschrieben:

| Datei | Primärschlüssel | Pflichtspalten |
| --- | --- | --- |
| `data/v2/processed/panel_track1_us_proxy.parquet` | `(trade_date, asset_id)` | `trade_date`, `asset_id` (`SPY`/`GLD`), `decision_time_utc`, `exec_open_time_utc`, `open_eur`, `close_eur`, `adj_close_eur`, `fx_eurusd`, `is_tradable`, `is_stale_price`, `is_proxy`, `data_source` |
| `data/v2/processed/panel_track2_eur.parquet` | `(trade_date, asset_id)` | `trade_date`, `asset_id` (`EQ_WORLD`/`GOLD`/`BTC`), `venue`, `decision_time_utc`, `exec_open_time_utc`, `open_eur`, `close_eur`, `adj_close_eur`, `raw_ccy`, `fx_rate_to_eur`, `is_tradable`, `is_stale_price`, `is_proxy`, `ter_daily_drag`, `data_source` |
| `data/v2/processed/rates_eur_estr.parquet` | `trade_date` | `trade_date`, `rate_annual_pct`, `rate_daily_simple`, `source` (`EONIA_MINUS_8.5BP` / `ESTR`) |
| `data/v2/processed/data_quality_v2.json` | — | Lückenliste, `>25%`-Jump-Check, Auflagedaten, Proxy-Anteile, CET/CEST-Check, Alignment-Stichproben |

*Einheitliche Währungsbasis:* **Alle** Preise, Renditen, Kosten, Drawdowns und Volatilitäten im gesamten System werden in **`EUR`** geführt. Für USD-basierte Reihen (`Track 1` & `BTCUSDT`-Proxy) wird der FX-Anteil (`ΔEURUSD`) zusätzlich als eigene Spalte bzw. Zerlegung ausgewiesen.

---

## 4. Zeitsynchronisation: XETRA vs. 24/7-Krypto & CET/CEST

### Primärarchitektur — Option 1 (Ein-Broker, einheitlich XETRA)
- **Kalender:** Offizieller XETRA-Handelskalender (ca. `252` Handelstage/Jahr, Feiertage & Wochenenden **nicht** im Entscheidungsraster).
- **Decision-Cutoff:** Täglicher **XETRA-Schlussauktions-Close**:
  - **Winterzeit (CET, UTC+1):** `17:35 CET` = **`16:35 UTC`**
  - **Sommerzeit (CEST, UTC+2):** `17:35 CEST` = **`15:35 UTC`**
  - *(Abbildung strikt über `zoneinfo.ZoneInfo("Europe/Berlin")` — **niemals** feste UTC-Offsets hartcodieren!)*
- **Ausführung (`Next Open`):** Nächster regulärer XETRA-Handelstag bei **Eröffnungsauktion (`09:00 Europe/Berlin` = `08:00 UTC` Winter / `07:00 UTC` Sommer)**.
- **Vorteil:** Alle 3 Assets (`EQ_WORLD`, `GOLD`, `BTC`-ETP) schließen und öffnen **exakt synchron** — kein 16h-Drift zwischen Krypto und Aktien, keine Wochenend-Schein-Bars, kein Capital-Siloing.
- **Konsequenz für `BTC`-Proxy vor ETP-Auflage:** Statt `00:00 UTC`-Tageskerzen von `data.binance.vision` werden **`1h`-Spot-Klines** so auf `Europe/Berlin` gesampelt, dass `close_t` dem Kurs um `16:00/17:00 UTC` (nächste abgeschlossene Stunde `<= XETRA Close`) und `open_{t+1}` dem Kurs um `07:00/08:00 UTC` entspricht. `[PHASE-0 VERIFIZIEREN: Download-Umfang 1h-ZIPs 2018–2024]`

### Sekundärarchitektur — Option 2 (Zwei-Broker: IBKR + Krypto-Spot)
- **Gewählter Cutoff:** **Derselbe `Europe/Berlin` XETRA-Close** (Option B: `00:00 UTC` wird **verworfen**, weil der XETRA-Close dort bereits `7,5–8,5h` alt wäre und bis XETRA-Open weitere `8–9h` vergehen → `~16h` Drift auf BTC und EUR/USD!).
- **Behandlung von Wochenenden & XETRA-Feiertagen:**
  - Auf `EQ_WORLD`/`GOLD` gilt **`is_tradable = False`**; **keine** Order-Simulation an geschlossenen Tagen; **kein** Forward-Fill-Lookahead für zukünftige Kurse.
  - `is_stale_price = True` kennzeichnet übernommene Schlusskurse — solche Tage dürfen **nicht** als `0 %`-Rendite in `rv_20` einfließen (sonst wird die Volatilität künstlich nach unten verzerrt!).
  - `BTC`-Spot bleibt an Wochenenden im Risikomanagement *beobachtbar*; Rebalancings auf TradFi-Legs warten jedoch strikt auf den nächsten Tag mit `is_tradable = True` (und **ohne** Cash-Zugriff aus dem jeweils anderen Broker-Silo!).

---

## 5. Phase-0-Daten- & Produkt-Checkliste (Status: Live-API & Produkte verifiziert)

- [x] **ISINs & TERs festgelegt:** `EUNL.DE` (`IE00B4L5Y983`, `0,20 %`), `EWG2.SG` (`DE000EWG2LD7`, `0,00 %`, keine Verwahrgebühr), `VBTC.DE` (`DE000A28M8D0`, `1,00 %`, `~23 €` Stückpreis; `8PSB.DE` = Silber & `8PSG.DE` = `~323 €` verworfen).
- [x] **AT-Steuerprüfung (Grundsatz):** `EUNL.DE` = ÖKB-Meldefonds; `EWG2.SG` & `VBTC.DE` = `27,5 % KESt` über Flatex AT (`VBTC.DE` separater Krypto-Verlusttopf). *Offen vor Echtgeld: schriftliche Depot-Bestätigung `[PHASE-0 VERIFIZIEREN]`.*
- [x] **Gebühren- & Lot-Check:** Flatex AT XETRA `8,00 / 12,00 / 22,00 €` inkl. Fremdspesen; IBKR Tiered `0,05 %` (Min `1,25 €`); Kraken Pro Tier 1 `0,80 %` (`0,60 %` ab 2,5k).
- [x] **Historien-Qualität:** Stooq liefert JS-Challenge; **Yahoo Finance v8 JSON API** (`adjclose`) verifiziert für `SPY`, `GLD`, `EUNL.DE`, `EWG2.SG`, `4GLD.DE`, `VBTC.DE`.
- [x] **EZB-Referenzreihen:** `EXR/D.USD.EUR.SP00.A`, `EON/D.EONIA_TO.RATE` und `EST/B.EU000A2X2A25.WT` liefern HTTP 200 CSV.

---

## 6. Pflicht-Datenqualitäts- & Alignment-Tests

1. **Timestamp-Normalisierung:** Gemischte `ms` (13-stellig) & `µs` (16-stellig) → `datetime64[ns, UTC]` ohne Überlauf oder Verschiebung.
2. **CET/CEST-Umstellungstest:** Prüfe die letzten März- und Oktober-Handelstage (`Europe/Berlin`) — korrekter Wechsel zwischen `16:35 UTC` und `15:35 UTC` sowie `08:00 UTC` und `07:00 UTC`.
3. **Wochenend-/Feiertags-Leak-Test:** An keinem geschlossenen XETRA-Tag darf `is_tradable == True` oder ein Trade auftreten; `is_stale_price` wird korrekt aus `rv_20` ausgeschlossen.
4. **Total-Return- & Jump-Check:** Keine unplausiblen `> 25 %`-Sprünge durch unbereinigte ETF-Splits; `adj_close` vs. `close` Plausibilitätsprüfung an Ausschüttungsterminen.
5. **Proxy-Grenzcheck:** Nahtloser Übergang `BTC/EUR`-Proxy → reales `BTC`-ETP (bzw. `EONIA-8.5bp` → `€STR`) ohne Preissprung-Artefakt am Umschaltdatum.

---

## Offene Risiken & bewusste Trade-offs

- **Proxy-Risiko vor `2020/2021`:** Vor der Auflage realer `BTC`-ETPs (bzw. bei Track 1 auf `SPY`/`GLD`) basieren Backtests auf Proxys. Abweichende Handelszeiten, Tracking-Differences und TERs führen zu kleineren Differenzen gegenüber realen EUR-Produkten.
- **Qualitätsrisiko kostenloser `.DE`-Daten:** Yahoo Finance/Stooq bieten keine institutionelle Garantie für europäische ETF-Total-Return-Reihen; manuelle Kreuzprüfung in Phase 0 ist unverzichtbar.
- **Kleinheits-Trade-off (`N = 3` Risiko-Assets):** Der bewusste Verzicht auf Staatsanleihen und Rohstoffkörbe reduziert die Diversifikation in spezifischen Deflationsszenarien – vermeidet aber bei `10.000 €` gebührenfressende Mikro-Positionen.
- **Währungsrisiko bleibt implizit im `EQ_WORLD`/`GOLD`/`BTC`-Exposure:** Auch wenn die ETFs in `EUR` notieren, sind ihre Basiswerte primär USD- bzw. global-denominiert; der EUR-Backtest fängt dieses Risiko real ein, sichert es aber bewusst nicht ab (FX-Hedge-Kosten würden bei `10.000 €` Rendite fressen).
