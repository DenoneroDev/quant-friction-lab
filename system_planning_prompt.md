Übernimm die Rolle eines skeptischen Senior Quantitative Researchers und Trading-System-Architekten. Erstelle in **dieser Phase ausschließlich die vollständige fachliche und technische Spezifikation** in Form von **genau 5 verbindlichen Planungsdokumenten unter `docs/v2/`** – **noch keinen Programmcode**, keine Prototypen, keine fiktiven Backtest-Zahlen.

> **Wichtige Repo-Schutzregel:** Die bestehenden v1-Dokumente in `docs/` (`01_feasibility_and_constraints.md` bis `05_roadmap_mvp.md`) dürfen **nicht** überschrieben oder verändert werden. Alle 5 neuen Dokumente gehören ausschließlich in **`docs/v2/`** (`docs/v2/01_feasibility_and_constraints.md` bis `docs/v2/05_roadmap_paper_and_operations.md`).

> **Phase-0-Faktenregel (keine halluzinierten 2026-Werte!):** Bevor die 5 Dokumente endgültig eingefroren werden, muss eine kurze **Phase-0-Reality-Spike** durchgeführt werden (aktuelle Broker-Gebühren, reale Spreads, TERs, ÖKB-Meldefonds-Status, AT-Steuereinstufung von Gold-ETCs/BTC-ETPs sowie die tatsächliche Gratis-Datenqualität der konkreten Ticker). Wo eine Zahl oder Einstufung noch nicht live verifiziert wurde, markiere sie explizit mit **`[PHASE-0 VERIFIZIEREN]`** — rate niemals Gebührentabellen, Ticker-Eigenschaften oder Steuerstatus.

Dein Ziel ist die Planung eines **schlanken, robusten, niedrig gewarteten Multi-Horizont- & Multi-Asset-Systems** auf Basis der ehrlich korrigierten Lehren aus unserem Vorgängerprojekt (**BTCJumper v1**).

---

### 1. Ausgangslage & korrigierte Lehren aus BTCJumper v1 (Startbedingungen)

**Kapital- & Rechtsrahmen:**
- **Referenzkapital-Analyse (`10.000 €` / `25.000 €` / `50.000 €`):** Gegenüber v1 (hartes Lernlimit `max. 10 €`) springt v2 auf `10.000 €` Referenzkapital. Kläre und dokumentiere explizit, ob das System auf **echtes `10.000 €`-Privatkapital in Österreich** ausgelegt wird (dann ist **AT-Steuereinfachheit** ein Primärkriterium!) oder als **skalierbare Forschungs-Engine für später größeres Kapital** dient. Zeige den **Break-even je Kapitalstufe** nach Order-Fixgebühren, Spreads und Steuer-/Wartungsaufwand.
- **Steuer-/Rechtsstandort:** **Österreich / EU** (`27,5 % KESt` auf realisierte Gewinne bei Krypto & Wertpapieren, gleitender Durchschnittspreis — in AT gilt *nicht* FIFO!, `MiCA`-Regeln, reale EU-Broker- und Börsengebühren).
- **Betriebsziel:** **Daily (`1D`) / sehr niedriger Turnover**, minimaler Wartungsaufwand, **Paper-First** (keine API-Keys, keine Echtgeld-Order-Ausführung im MVP).

**Korrigierte empirische Befunde aus BTCJumper v1 (`2022–2024`, Fold 4 `2025+` unberührt):**
1. **Niedriges Signal-to-Noise auf Einzel-Asset `BTCUSDT 1D` (Long-only):** `ML-LogReg-A` (8 Spot-Features) erreichte OOS auf `R1 == 1`-Tagen nur **`ROC-AUC = 0,556`** (Fold 1: `0,452`, Fold 2: `0,537`, Fold 3: `0,619`), `Spearman = +0,109` und `Brier = 0,253` (nahe Münzwurf `0,250`).
2. **Komplexeres ML, mehr Features & Post-Processing haben versagt:**
   - `LightGBM` (Spot-only): `Sharpe -0,53` / `CAGR -16,3 %` (durch Gebühren & Rauschen zerrieben).
   - Derivate-Features (`Dataset B`: Funding/Basis): `LogReg-B` fiel von `Sharpe 1,31` auf `0,47`.
   - `ML-LogReg-A` zeigte eine **steile Schwellen-Klippe** (`τ ∈ [0,45..0,65]` → `60-bps`-Sharpe brach von `1,188` auf **`0,522`** ein) und **13 Kurztrades ≤ 3 Tage** (`8` Eintages-Whipsaws, `-1.712 €`).
   - `HystVol` (`0,55/0,45` × `R2`) beseitigte die Whipsaws (`0` Trades ≤ 3T), fiel aber auf `Sharpe 1,069` (@ 60 bps) und schlechtesten Nachbarn **`0,943`**. `SoftVol` scheiterte (`Sharpe 0,873`, `56 %` Top-Trade).
   - Die Promo-Ablation (`6` ohne Volumen-Features vs. `8` Features) zeigte, dass die Binance 0-%-Fee-Promo (Jul 2022 – Mär 2023, `5,23×` Volumen) kein versteckter Haupttreiber war.
3. **Ehrliche Korrektur zum `R2`-Befund (keine Schönfärberei!):**
   - Das häufig zitierte `R2`-„Plateau“ (`1,024–1,054` @ 60 bps) war in v1 ein **Mess-Artefakt**: `R2` wurde *ausschließlich* über `sigma_target` (`24–36 %`) gestört, wo die Sharpe Ratio unterhalb des Caps `1,0` mathematisch fast invariant ist!
   - Auf den **echten Signalparametern** des zugrundeliegenden `R1`-Filters brach der `60-bps`-Sharpe bei `SMA 60` auf **`0,744`** und bei `0 %` Hysterese auf **`0,765`** ein.
   - Zudem fiel **`R2` selbst durch Kill-Kriterium #5** (`17 < 20` Trades), hatte **`48,2 %` Top-Trade-Gewinnanteil** und verlor **2022 `-33,8 %` bei `0 %` Win-Rate (`8/8` Verlusttrades, MaxDD `-34,4 %`)**.
4. **Cross-Generation-Leakage explizit anerkennen:** Da die gesamte v2-Idee (ML verwerfen, Multi-Asset & Multi-Horizont bauen, Whipsaws reduzieren) aus den Erfahrungen auf **`BTC 2018–2024`** abgeleitet wurde, gilt **`BTC 2018–2024` als Researcher-In-Sample**! Eine v2-Pre-Registration heilt das rückwirkend nicht — **echtes Out-of-Sample sind ausschließlich der unberührte Holdout (`2025+`) und zukünftiges Live-Paper**.

---

### 2. Verbindliche Definition von „Zuverlässigkeit“ & Zielbild

Definiere das System **strikt gegen diese Messlatte** (nicht gegen „BTC im Bullenmarkt schlagen“):
- **Kein CTA-Krisen-Alpha-Mythos:** Ein un gehebeltes 3–4-Asset-**Long-Only**-System erzeugt in einem Zinsschock wie `2022` (Aktien, Anleihen und BTC fallen gleichzeitig) *keine* positiven Krisen-Gewinne wie ein 30-Märkte-Long/Short-CTA. Es **bremst Drawdowns lediglich zeitverzögert** durch Übergang in Cash (und ggf. EUR-Gold).
- **Maximaler Portfolio-Drawdown (nach Kosten):** Zielbereich **`≤ 20–25 %`**, zwingend geprüft gegen **Vol-Matched Buy & Hold** (damit der DD-Vorteil kein bloßer Cash-Effekt ist!).
- **Echte Überrendite ggü. risikofreiem Geldmarkt:** Zentrale Kennzahl ist der **Excess-Return-Sharpe mit historischem `r_f = €STR` (EUR-Geldmarktzins)** — *zusätzlich* zu `r_f = 0 %`!
- **Kostenrobustheit bei realen Ordergrößen:** Stabiler Ertrag nach **realistischen Retail-Kosten (Szenario A)** **und** **2×-Kostenstress (Szenario B)** inkl. **Fixgebühr pro Order**, prozentualer Fee, Spread und ggf. FX-Konvertierung bei `10.000 €` (plus Vergleich für `25.000 €` / `50.000 €`).
- **Plateau-Robustheit auf Signalparametern:** Primäre Robustheitskennzahl ist der **schlechteste Nachbar-Sharpe (Worst-Neighbor Excess-Sharpe @ 2× Kosten)** über ein eindeutiges **1D-OAT-Störungsraster** der **Signalparameter** (Horizonte, Hysterese, Rebalance-Band) — **`sigma_target` zählt ausdrücklich NICHT als Sharpe-Plateau-Achse!**
- **Nachsteuer-Realismus (`AT-KESt 27,5 %`):** Direktvergleich des **Nachsteuer-Compoundings** (inkl. Verlust der **Steuerstundung** bei aktiven Exits, gerechnet nach **gleitendem Durchschnittspreis**) gegen steuerstundendes Buy & Hold (inkl. jährlicher AgE-Schätzung).

---

### 3. Architektur-Säulen (radikal entschlackt & rechnerisch konsistent)

#### Säule 1 — Schlankes Multi-Horizont-Trend-Ensemble (Kern-Signal, ML-frei, max. 3–4 freie Parameter!)
Vermeide den verdeckten Komplexitäts-Rückfall in eine 6–7-Parameter-Maschine und **eliminiere zwingend die doppelte Vol-Skalierung (`1/rv²`)**!
- **Horizonte:** **`K = 2` oder `K = 3` feste, weit auseinanderliegende Trend-Horizonte** (z. B. `20/60/120T` oder `50/150T` — **nicht** 4 Stufen bei `10.000 €`, weil `25 %` einer Teil-Allokation dort zu gebührenfressenden `250–600 €`-Mikro-Orders führt!). Prüfe rechnerisch die resultierende **Ordergröße vs. Fixgebühr**!
- **Strikte Gleichgewichtung (`1/K`)**, keine geschätzten Optimierungsgewichte, kein In-Sample-Fitting.
- **Genau EINE Volatilitäts-Skalierung (KEINE Kombination aus Asset-Vol-Target × Vol-Parity!):**
  - Wähle **genau einen** Weg und begründe ihn mathematisch:
    - *Variante A (empfohlene Einfachheit):* **Feste Risikobudgets `b_i` (Summe = 1,0)** ausschließlich über die **risikobehafteten Assets** × **einmaliges Per-Asset-Vol-Scaling** `clip(sigma_target / rv_i, 0, cap_i)`, **oder**
    - *Variante B:* **Einmalige inverse Volatilität** ausschließlich über die risikobehafteten Assets (skaliert mit aktivem Signal-Anteil).
  - **Cash / EUR-Geldmarkt (`€STR` / `XEON`) ist ausschließlich das unallokierte Residual (`w_cash = 1 - sum(w_risky)`)** — **niemals** ein Asset in einem Vol-Parity-Schema (sonst frisst ein `2–4 %`-Vol-Geldmarkt `70–85 %` des Kapitals!).
- **Order- & Band-Logik ohne Widerspruch:**
  - Definiere exakt, auf welcher Ebene das Rebalance-Band wirkt (Asset-Bucket vs. Portfolio) und wie es mit der Stufengröße `1/K` harmoniert, sodass **weder** `1/K`-Schritte totgeschluckt **noch** `300 €`-Mikro-Orders erzeugt werden!
  - Definiere **`min_order_eur`** (z. B. abhängig von der Fixgebühr: Fixgebühr ≤ `0,15–0,25 %` der Ordergröße!), **`min_weight`**, **`force_zero_exit`** bei vollständigem Trendbruch und Rundung auf reale Lot-/Stückzahlen.
  - Exakte Gleichungen für Warmup (`NaN` → `0 %` Cash) und Volatilitätsschocks.

#### Säule 2 — Kompaktes, echtes Multi-Asset-Universum (`3–4` risikobehaftete Assets + Cash-Residual)
- Entwirf ein **minimalistisches, liquides Universum** mit echten strukturellen Gegengewichten — explizit **kein** überfüllter 6-Asset-Korb, der bei `10.000 €` an Fixgebühren zerbricht:
  - **Globale Aktien:** 1 breiter, liquider EUR-UCITS-ETF (z. B. MSCI World / FTSE All-World, `[PHASE-0 VERIFIZIEREN]`: konkrete ISIN, TER, ÖKB-Meldefondsstatus).
  - **Gold:** 1 physisch besicherter, in AT steuerlich sauber geprüfter Gold-ETC (`[PHASE-0 VERIFIZIEREN]`: Lieferanspruch/AT-KESt vs. physisches Gold 1J-Spekulationsfrist vs. `PAXG`-Gegenparteirisiko!).
  - **Krypto (`BTC`):** entweder **physisch besicherter BTC-ETP** (für Option 1: steuereinfaches Ein-Broker-Setup) oder **Spot `BTC/EUR`** (für Option 2: Zwei-Broker-Setup). Begründe klar, warum `ETH` und Altcoins wegen `0,85–0,95` Crash-Korrelation **ausgeschlossen** werden.
  - **Optional (nur falls rechnerisch gerechtfertigt bei `10.000 €`):** Staatsanleihen mittlerer Laufzeit (kein Geldmarkt als Risk-Asset!) — prüfe kritisch, ob ein 4. Risiko-Asset nach Mindestordergrößen überhaupt Mehrwert bringt oder gestrichen werden sollte.
  - **Anker:** EUR-Cash / Geldmarkt (`€STR` als Benchmark-Zinssatz bzw. Residual-Parkplatz).
- Für jedes Instrument dokumentieren: ökonomische Risikoprämie, erwartete Krisen-Korrelation, Handelsplatz, reale Datenverfügbarkeit, Mindestordergröße bei `10.000 €` und AT-Steuerbehandlung.

#### Säule 3 — Broker-, Venue- & Steuer-Architektur (direkter Vergleich zweier Optionen!)
Vergleiche **zwei konkrete, AT-reale Architektur-Optionen** ehrlich gegeneinander (aktuelle 2026-Konditionen mit `[PHASE-0 VERIFIZIEREN]` markieren; keine veralteten Namen wie `Bitpanda Pro` oder problematische `Binance EU`-Standardannahmen!):
- **Option 1 — Steuereinfaches Ein-Broker-Setup in Österreich (z. B. Flatex AT, XETRA):**
  - Instrumente: World-ETF + Gold-ETC + physisch besicherter BTC-ETP + EUR-Cash.
  - *Vorteile:* **automatischer KESt-Abzug & Verlustausgleich**, kein E1kv-/ÖKB-Aufwand, **ein gemeinsamer Cash-Pool (kein SEPA-Siloing!)**, einheitliche **XETRA-Handelszeiten** (eliminiert 24/7-Asynchronität & 16h-Gaps!).
  - *Nachteile:* höhere Fixgebühr je Order (erzwingt extrem niedrigen Turnover!), Wochenend-Gap-Risiko beim BTC-ETP, ETP-TER & Emittenten-/Insolvenzrisiko (Besicherungsstruktur prüfen!).
- **Option 2 — Zwei-Broker-Setup (z. B. Interactive Brokers + MiCA-regulierte EU-Krypto-Spot-Börse wie Kraken):**
  - Instrumente: ETF/ETC auf IBKR + echtes Spot `BTC/EUR` auf Krypto-Börse.
  - *Vorteile:* niedrigere variable Kosten, echtes 24/7-Spot-BTC ohne ETP-TER.
  - *Nachteile:* **nicht steuereinfach** (manuelle **E1kv**, **ÖKB-Meldefonds-AgE**, **gleitender Durchschnittspreis**!), **getrennte Venue-Cash-Silos** (SEPA-Latenz 1–2 Banktage → **muss im Backtest zwingend als getrennte Cash-Pools modelliert werden**, kein magischer Gesamt-Cash-Topf!), **24/7-vs.-XETRA-Asynchronität** (inkl. CET/CEST-Sommerzeit & 16h-Gap bzw. eigener `1h`-BTC-Aggregation).
- **Ausführungs-Policy:** Backtest streng **Taker-Only** (Szenario A: realistisch; Szenario B: `2×` variable Kosten + reale Fixgebühren + Spread + FX). **Kein optimistisches Limit-/Maker-Backtesting** (Adverse Selection).

#### Säule 4 — Knappe Go/No-Go-Notiz zu exogenen Makro-Daten (max. 1 Seite!)
- **Exogene Makro-/Liquiditäts-Regime** (z. B. US-Realrenditen, DXY, globale Liquidität): Nur zulässig, wenn **revisionsfreie Point-in-Time-Langfristreihen (`≥ 10 Jahre`)** mit exakten Publication-Lags vorliegen; sonst **sofort streichen**. Spot-BTC-ETFs (`seit 2024`) sind explizit zu kurz.
- *(Hinweis: **Carry / Funding-Rate-Harvesting** ist bereits in Abschnitt 4 fest gestrichen — keine unnötige Go/No-Go-Studie.)*

---

### 4. Explizite Verbote & Anti-Sackgassen

Verankere folgende Verbote verbindlich in allen 5 Dokumenten:
- **Kein Carry / Funding-Rate-Harvesting** bei `10.000 €` in Österreich (MiCA-Derivate-Hürden, Kontrahenten-/Liquidationsrisiko, `< 5.000 €`/Leg, E1kv-Steuerkomplexität).
- **Kein Intraday (`< 1D`)** bei `10.000 €` Retail-Kosten.
- **Kein Deep Learning, LSTM, Transformer, LightGBM/XGBoost oder anderes ML** auf wenigen tausend Tagesbars (empirisch in v1 widerlegt).
- **Kein Indikator-Friedhof** (`RSI`, `MACD`, `Bollinger`, `Ichimoku`, …).
- **Kein Grid-Search, keine Optimierung von Ensemble-Gewichten, kein nachträgliches Retuning.**
- **Keine Altcoin-Korrelationstäuschung** (`10` Altcoins ≠ Diversifikation).
- **Keine doppelte Vol-Skalierung** und **kein Geldmarkt/Kurzläufer-Anleihen-Asset im Vol-Parity-Schema.**
- **Kein optimistisches Limit-Fill-Audit ohne Live-Orderbuch-/Quote-Tape.**
- **Keine Echtgeld-Order-Ausführung und keine Exchange-/Broker-API-Keys im MVP** (Read-Only Marktdaten + atomares Paper-Trading).
- **Kein Überschreiben von `docs/` (v1) und kein Programmcode in dieser Planungsphase.**

---

### 5. Wissenschaftliche Disziplin & Multi-Asset-Spezialfallstricke

Spezifiziere lückenlos:
1. **Saubere Zeitsynchronisation & Datenrealität (kein Schönreden von Gratis-Daten!):**
   - **Option 1 (XETRA-basiert):** Gemeinsamer `UTC`-Cutoff nach XETRA-Close (mit exakter **CET/CEST-Sommer-/Winterzeit-Abbildung**!).
   - **Option 2 (24/7-BTC vs. XETRA):** Explizite Wahl und Fehleranalyse zwischen `00:00 UTC` (7,5–8,5h veralteter XETRA-Close + ~16h Drift bis XETRA-Open!) **oder** XETRA-nahem `17:00 UTC`-Cutoff (erfordert eigene BTC-Aggregation aus `1h`-Klines statt fertiger Binance-`1D`-ZIPs!). Keine Forward-Fill-Lookaheads, explizite **`is_tradable_t`**- und **Stale-Price**-Markierung für Wochenenden/Feiertage.
   - **Zwei ehrlich getrennte Historien-Tracks (Gratis-Daten-Falle offenlegen!):**
     - *Track 1 — Langfrist-Mechanik-Stresstest (`~2005–2024`, ohne BTC):* Über **US-Proxies (`SPY`, `GLD`, ggf. `IEF`) + `EURUSD`** — explizit gekennzeichnet als **Proxy-Test** (abweichende Handelszeiten, TER, US-Quellensteuer, Yahoo/Stooq-Split-Qualitätsprüfung Pflicht!).
     - *Track 2 — Reale EUR-Produkt-Historie (`~2018–2024`, inkl. BTC):* Mit realen UCITS-ETFs/ETCs (ab tatsächlichem Auflagedatum!) und `BTC` (inkl. `ms`/`µs`-Timestamp-Trap bei `data.binance.vision`).
   - **Währungsbasis `EUR`:** Total-Return-Adjustierung (`Splits`, `Dividenden`, `TER`) und getrennte Ausweisung des FX-Effekts auf USD-Assets.
2. **Ehrliche Validierung ohne ML-Cargo-Cult:**
   - **Kein Walk-Forward mit Purge/Embargo** für rein regelbasierte, fest parametrierte, ML-freie Strategien (dort gibt es kein Training und keine überlappenden Labels!).
   - Ersetzen durch:
     - **Feste Regime-/Subperioden-Auswertung** (Track 1: GFC `2008`, Eurokrise `2011`, COVID `2020`, Zinsschock `2022`; Track 2: `2018–2021`, `2022`, `2023–2024`).
     - **Strikte Kennzeichnung von `BTC 2018–2024` als Cross-Generation-In-Sample** (durch v1 beeinflusst).
     - **One-Shot-Holdout-Tresor (`2025-01-01` – heute)** mit unveränderlichem `append-only JSONL`-Audit-Log.
3. **Pre-Registration, faire Benchmarks & eindeutiges Sensitivitäts-Protokoll:**
   - Feste, schmale Kandidaten-Liste (`B0a` Equal-Weight Buy & Hold, `B0b` **Vol-Matched Buy & Hold + `€STR`-Cash**, `B1` `€STR`-Geldmarkt, `v1-R2` BTC-only Erbe, `M1` Single-Horizon Multi-Asset, `M2` Multi-Horizont Trend-Ensemble Multi-Asset als **Primärkandidat** — max. 1 weitere klar begründete Ablation `M3`).
   - **Sensitivität eindeutig spezifizieren:** **1D One-at-a-Time (OAT)** (kein verdecktes N-D-Grid!), auf den **Signalparametern**: gemeinsame Horizont-Skalierung (`×0,8 / ×1,0 / ×1,2`), Hysterese, Rebalance-Band. **`sigma_target` wird separat nur auf MaxDD/CAGR-Skalierung geprüft — NICHT als Sharpe-Plateau-Achse!**

---

### 6. Exakte Lieferstruktur (genau 5 Dateien in `docs/v2/`)

Erstelle genau diese 5 vollständigen, in sich widerspruchsfreien Markdown-Dateien. **Jedes Dokument endet mit einer eigenen Sektion `## Offene Risiken & bewusste Trade-offs`.** Keine unmarkierten Platzhalter; offene Live-Werte konsequent mit `[PHASE-0 VERIFIZIEREN]` kennzeichnen.

1. **`docs/v2/01_feasibility_and_constraints.md`**
   - Korrigierte Lehren aus v1 (inkl. `R2`-Artefakt & Cross-Generation-Leakage).
   - Kapital- & Break-even-Analyse für **`10.000 €` / `25.000 €` / `50.000 €`** (inkl. Zielklärung: echtes Privatkapital vs. Forschungs-Engine).
   - Direkter Vergleich **Option 1 (steuereinfaches Ein-Broker-Setup AT)** vs. **Option 2 (IBKR + EU-Krypto-Spot inkl. Capital-Siloing & E1kv)**.
   - Österreichische Steuer-Realität (`27,5 % KESt`, **gleitender Durchschnittspreis**, Steuerstundungs-Effekt, ÖKB-Meldefonds, Gold-ETC- & BTC-ETP-Sonderprüfung, Hinweis: keine Steuerberatung).
   - Kurze Go/No-Go-Notiz zu **exogenen Makro-Daten** (max. 1 Seite; Carry/Funding direkt gestrichen).
   - Explizite Anti-Sackgassen-Liste.
   - `## Offene Risiken & bewusste Trade-offs`.

2. **`docs/v2/02_universe_data_and_alignment.md`**
   - Finales, kompaktes Ziel-Universum (`3–4` Risiko-Assets + Cash-Residual) inkl. explizit ausgeschlossener Assets/Altcoins.
   - Datenquellen & Raw-Caching (`Parquet`-Schema, Total-Return-Adjustierung, `EUR`/`€STR`-Referenzdaten, `data.binance.vision` `ms`/`µs`-Trap, Proxy-Qualitätsprüfung bei Yahoo/Stooq).
   - Vollständige **Synchronisations-Spezifikation** für Option 1 (XETRA + CET/CEST) **und** Option 2 (`24/7`-BTC vs. XETRA inkl. `is_tradable_t`, Stale-Price-Schutz, 16h-Gap bzw. `1h`-BTC-Aggregation).
   - Strikte Trennung **Track 1 (US-Proxy-Langfristtest `2005–2024`)** vs. **Track 2 (EUR-Produkte + BTC `2018–2024`)** + **Phase-0-Daten-Checkliste**.
   - Spezifikation der Pflicht-Datenqualitäts- & Alignment-Tests.
   - `## Offene Risiken & bewusste Trade-offs`.

3. **`docs/v2/03_portfolio_and_signal_architecture.md`**
   - Exakte Gleichungen des **`K = 2..3`-Horizont-Trend-Ensembles** (`1/K` Gleichgewichtung, Hysterese, Warmup).
   - **Einfache, doppel-vol-freie Risikobudgetierung** (entweder feste `b_i` × einmaliges Vol-Scaling oder einmaliges Inverse-Vol nur über Risiko-Assets; Cash/Geldmarkt rein als Residual `1 - sum(w_risky)`).
   - Eindeutige **Rebalance-Band-, `min_order_eur`-, `min_weight`-, `force_zero_exit`- & Lot-Size-Logik** (mit Rechenbeispiel für `10.000 €`!).
   - Vollständige **Pre-Registration-Tabelle** (`B0a`, `B0b` Vol-Matched, `B1` `€STR`, `v1-R2`, `M1`, `M2`, ggf. `M3`) inkl. eingefrorener Default-Parameter.
   - `## Offene Risiken & bewusste Trade-offs`.

4. **`docs/v2/04_backtest_validation_and_kill_criteria.md`**
   - Exakte, leakfreie **Multi-Asset-Backtest-Gleichungen in `EUR`** inkl. **getrennter Venue-Cash-Pools für Option 2** (vs. gemeinsamem Pool für Option 1), Fixgebühr **+** prozentuale Fee **+** Spread **+** FX, **`€STR`-Verzinsung auf Cash-Residuale** (und `0 %`-Stresstest-Vergleich!).
   - **Regime- & Subperioden-Validierung** (ohne ML-Cargo-Cult-Purge!) + **One-Shot-Holdout-Tresor (`2025+`)** + offener Ausweis von Cross-Generation-Leakage.
   - **1D-OAT-Sensitivitäts- & Plateau-Protokoll** auf Signalparametern (Worst-Neighbor Excess-Sharpe @ 2× Kosten; `sigma_target` separat).
   - **AT-KESt-Nachsteuer-Compounding (`27,5 %`, gleitender Durchschnittspreis)** direkt gegen steuerstundendes Buy & Hold + Asset-Contribution & Stress-Tail-Korrelationsmatrix + Block-Bootstrap-CIs + Experiment-Zähler.
   - **Genau 8 harte numerische Kill-Kriterien (PASS / KILL)** — explizit unter Vermeidung des v1-Trade-Anzahl-Paradoxons (exakte Definition „Signalwechsel / effektive Stichprobe“ für gestufte Positionen!).
   - Vorab fixierte **Holdout-Auswahlregel** für genau einen Kandidaten.
   - `## Offene Risiken & bewusste Trade-offs`.

5. **`docs/v2/05_roadmap_paper_and_operations.md`**
   - Zielarchitektur (strikte Trennung `src/`, `tests/`, `ui/` — schlankes UI erst nach bestandenem Core-Nachweis!).
   - Phasenplan **Phase 0 bis Phase 6** (Phase 0 Reality-Spike → Setup & Datenpipeline → Multi-Asset-Backtester inkl. Venue-Silos & AT-Steuermodell → Pre-Registrierter Entwicklungs-Run → One-Shot-Holdout `2025+` → **60–90-tägiges Operations-, Daten-, Steuer-Log- & Real-Spread-Paper-Audit** → Go/No-Go-Tor vor erstem Echtgeld).
   - **Ehrliche Einordnung des Paper-Audits:** ausdrücklich **kein Performance-Gate** (zu wenig Rebalancings in 60–90 Tagen!), und **kein Limit-Fill-Audit ohne kontinuierliches Live-Orderbuch/Quote-Tape**.
   - Pflicht-Tests je Phase (u. a. Truncate-and-Compare `atol=1e-12` über alle Assets, CET/CEST- & Wochenend-Leak-Test, EUR-Handrechnung inkl. Fixgebühr + FX + Venue-Cash-Silo, gleitender-Durchschnittspreis-Steuertest, Lot-Size-Test, Holdout-One-Shot-Test, Paper-Kill-Switch-Test).
   - Operatives Daily-Runbook (Cron/`launchd` nach Cutoff, Stale-Data-Abort, Kill-Switches, Steuer-/Export-CSV für E1kv bzw. Abgleich mit steuereinfachem Broker).
   - `## Offene Risiken & bewusste Trade-offs`.

---

### 7. Qualitäts- & Ehrlichkeitsmaßstab

- **Brutale Ehrlichkeit statt Optimismus:** Wenn bei `10.000 €` ein Baustein (z. B. ein 4. Risiko-Asset, 2-Broker-Siloing oder ein eigener Carry-Ansatz) rechnerisch oder steuerlich keinen Sinn ergibt, **streiche ihn aktiv** und belege warum.
- **Keine geratenen Live-Fakten:** Alles Unverifizierte sauber mit **`[PHASE-0 VERIFIZIEREN]`** markieren.
- **Vollständige interne Konsistenz:** Alle Parameter, Pfade (`docs/v2/`), Cutoffs, Kostenszenarien, Universums-Annahmen und Kill-Schwellen müssen über alle 5 Dokumente hinweg exakt zusammenpassen.
- **Keine ungefragten Nebenartefakte:** Erstelle ausschließlich die 5 genannten Dateien unter `docs/v2/`. Liefere am Ende im Chat nur eine knappe Übersicht der wichtigsten Design-Entscheidungen, der gestrichenen Ideen, der `[PHASE-0 VERIFIZIEREN]`-Punkte und der größten offenen Risiken.
