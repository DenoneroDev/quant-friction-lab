# 01 – Machbarkeit, Kapitalrealität, Broker-Architektur & AT-Rahmenbedingungen (BTCJumper v2)

> **Kernfrage:** Ist ein rein regelbasiertes, ML-freies **Multi-Horizont- & Multi-Asset-Trendsystem** mit **`N = 3` Risiko-Assets + Cash-Residual** unter österreichischer Steuerrealität (`27,5 % KESt`, gleitender Durchschnittspreis) und realen Retail-Fixgebühren bei **`10.000 €`** wirtschaftlich und operativ sinnvoll – und wo liegt der ehrliche Break-even gegenüber steuerstundendem Buy & Hold?

**Dokumenten-Status:** Verbindliche Spezifikation (Entwurf vor Phase-0-Faktenprüfung). Alle nicht live bestätigten 2026-Konditionen, ISINs, TERs, ÖKB-Meldefonds-Status und steuerlichen Einordnungen sind mit **`[PHASE-0 VERIFIZIEREN]`** markiert. **Die v1-Dokumente in `docs/` bleiben unangetastet.**

---

## 1. Verbindliche Architekturentscheidungen (Auswahl)

Um Scheinkomplexität und verdeckte Inkonsistenzen aus v1 zu vermeiden, werden zwei Grundentscheidungen hiermit verbindlich getroffen:

| Entscheidung | Gewählte Lösung | Begründung |
| --- | --- | --- |
| **Broker-/Venue-Architektur** | **Primär: Option 1** (Steuereinfaches Ein-Broker-Setup in Österreich auf XETRA, Referenz: Flatex AT) · **Sekundär: Option 2** (IBKR + MiCA-regulierte EU-Krypto-Spot-Börse wie Kraken als skalierbare Vergleichsoption ab `≥ 25.000–50.000 €`) | Bei `10.000 €` frisst der manuelle E1kv-/ÖKB-/Gleitender-Durchschnittspreis-Aufwand sonst einen großen Teil des realistischen Euro-Ertrags. Ein gemeinsamer Cash-Pool auf XETRA eliminiert zudem SEPA-Siloing und 24/7-Asynchronität. |
| **Kapital-Scope** | **Dual-Mode-Realismus:** Hartes Machbarkeits-Tor bei **`10.000 €` realem AT-Privatkapital** + transparente Skalierungsanalyse bei **`25.000 €`** und **`50.000 €`** | Alle Kill-Kriterien, Fixgebühren und Stückzahl-Rundungen müssen bereits bei `10.000 €` überleben. Gleichzeitig zeigt die Analyse ehrlich, ob sich die Architektur erst ab `25k–50k €` richtig rechnet. |

*(Hinweis zum Sprung ggü. v1: In `docs/01_feasibility_and_constraints.md` galt ein Lernlimit von `max. 10 €` Echtgeld. v2 bewertet `10.000 €` als reales AT-Referenzkapital; Paper-First ohne API-Keys bleibt dennoch verbindlich.)*

---

## 2. Korrigierte Lehren aus BTCJumper v1 (unveränderliche Startbedingungen)

Die empirischen Befunde aus v1 (`2022–2024`, Fold 4 `2025+` weiterhin gesperrt) werden hier **ungeschönt und ohne Mess-Artefakte** festgehalten:

1. **Niedriges Signal-to-Noise auf Einzel-Asset `BTCUSDT 1D` (Long-only):**
   - `ML-LogReg-A` (8 Spot-Features) erreichte OOS auf `R1 == 1`-Tagen nur **`ROC-AUC = 0,556`** (Fold 1: `0,452`, Fold 2: `0,537`, Fold 3: `0,619`), `Spearman = +0,109` und `Brier = 0,253` (nahe Münzwurf `0,250`).
2. **Komplexeres ML, mehr Features & Post-Processing haben versagt:**
   - `LightGBM` (Spot-only): `Sharpe -0,533` / `CAGR -16,34 %` (durch Gebühren und Rauschen zerrieben).
   - Derivate-Features (`Dataset B`: Funding/Basis): `ML-LogReg-B` fiel von `Sharpe 1,308` auf `0,465`.
   - `ML-LogReg-A`: steile Schwellen-Klippe bei `τ = 0,55` (über `τ ∈ [0,45..0,65]` brach der `60-bps`-Sharpe von `1,188` auf **`0,522`** ein) und `13` Kurztrades `≤ 3` Tage (`8` Eintages-Whipsaws, `-1.712 €`).
   - `ML-LogReg-A-HystVol` (`0,55/0,45` × `R2`): beseitigte die Whipsaws (`0` Trades `≤ 3` Tage), fiel aber auf `Sharpe 1,069` (@ 60 bps) und schlechtesten Nachbarn **`0,943`**.
   - `ML-LogReg-A-SoftVol`: scheiterte mit `Sharpe 0,873` (@ 60 bps) und `56,0 %` Top-Trade-Konzentration.
   - Promo-Ablation (`6` ohne Volumen-Features vs. `8` Features): bestätigte, dass die Binance 0-%-Fee-Promo (Jul 2022 – Mär 2023, `5,23×` Volumen) kein versteckter Haupttreiber war.
3. **Ehrliche Korrektur zum `R2`-Befund:**
   - Das häufig zitierte v1-„Plateau“ von `R2` (`1,024–1,054` @ 60 bps) war ein **Mess-Artefakt**: `R2` wurde ausschließlich über `sigma_target` (`24–36 %`) variiert, wo die Sharpe Ratio unterhalb des Caps `1,0` mathematisch fast invariant ist.
   - Auf den **echten Signalparametern** des zugrundeliegenden `R1`-Signals brach der `60-bps`-Sharpe bei `SMA 60` auf **`0,744`** und bei `0 %` Hysterese auf **`0,765`** ein.
   - Zudem fiel **`R2` selbst durch Kill-Kriterium #5** (`17 < 20` Trades), hatte **`48,2 %` Top-Trade-Gewinnanteil** und verlor **2022 `-33,83 %` bei `0 %` Win-Rate (`8/8` Verlusttrades, MaxDD `-34,38 %`)**.
4. **Cross-Generation-Leakage (verbindlich offenlegen!):**
   - Die gesamte v2-Ausrichtung (ML streichen, Multi-Asset & Multi-Horizont bauen, Whipsaws dämpfen) wurde aus den Erfahrungen auf **`BTC 2018–2024`** abgeleitet. **`BTC 2018–2024` ist daher Researcher-In-Sample.** Keine Pre-Registration heilt das rückwirkend; echtes Out-of-Sample sind ausschließlich der unberührte **Holdout (`2025-01-01` – heute)** und zukünftiges Live-Paper.

---

## 3. Broker-, Venue- & Kosten-Architektur (Option 1 vs. Option 2)

| Kriterium | **Option 1 — Primär: Ein-Broker AT (XETRA)** | **Option 2 — Sekundär: Zwei-Broker (IBKR + EU-Krypto-Spot)** |
| --- | --- | --- |
| **Referenz-Venues** | Flatex AT (XETRA / Direkthandel) — *manuelle Depot-Bestätigung vor Echtgeld `[PHASE-0 VERIFIZIEREN]`* | Interactive Brokers (XETRA Tiered) + Kraken Pro (EUR Spot, MiCA-konformer EU-Zugang) |
| **Instrumente** | `EQ_WORLD` (`EUNL.DE`) + `GOLD` (`EWG2.SG`) + `BTC` (`VBTC.DE`) + `CASH_EUR` | `EQ_WORLD` (`EUNL.DE`) + `GOLD` (`EWG2.SG`) auf IBKR + Spot `BTC/EUR` (Kraken) + 2× `CASH_EUR` |
| **AT-Steuerabwicklung** | **Steuereinfach** (`27,5 % KESt` automatisch): `EUNL.DE` & `EWG2.SG` im Wertpapier-Topf; **`VBTC.DE` in separatem Krypto-Verlusttopf** (Topf-übergreifend nur per `E1kv`) | **Nicht steuereinfach:** manuelle `E1kv`, ÖKB-Meldefonds-AgE, **gleitender Durchschnittspreis** je Wertpapier/Coin |
| **Cash-Pool-Struktur** | **1 gemeinsamer EUR-Cash-Pool** (kein Siloing, kein SEPA-Verzug) | **2 getrennte Cash-Silos** (`E_tradfi_cash`, `E_crypto_cash`), SEPA-Transfer `1–2` Banktage |
| **Zeitsynchronisation** | **Einheitlicher XETRA-Kalender** (keine 24/7-Asynchronität, kein 16h-Gap) | **24/7-BTC vs. XETRA** (erfordert `1h`-BTC-Aggregation für XETRA-Cutoff & CET/CEST-Handling) |
| **Typ. Fixgebühr / Order** | **Verifiziert (PLV):** `≤ 3.500 €`: **`8,00 €`** (`5,90 € + ~2,10 €` Fremdspesen) · `3.500,01–12.500 €`: **`12,00 €`** · `> 12.500 €`: **`22,00 €`** | **Verifiziert:** IBKR `0,05 %`, **Min `1,25 €`**, Max `29,00 €`; Kraken Pro Tier 1 (`≤ 2.500 €` 30d-Vol): **`0,80 %` Taker** (`0,60 %` bei `2.500–10.000 €`), keine Fixfee |
| **Laufende ETP-TER (BTC)** | **`VBTC.DE`: `1,00 % p.a.`** (`EUNL.DE`: `0,20 %`, `EWG2.SG`: `0,00 %`, keine Verwahrgebühr) | `0,00 %` (Spot-Verwahrung; Börsen-/Kontrahentenrisiko) |
| **Spezifisches Risiko** | **Wochenend-/Nacht-Gap-Risiko** bei `BTC`-ETP, Emittenten-/Verwahrstellenrisiko | **Steuerfehler- & E1kv-Risiko**, Capital-Siloing, API-/Börsen-Ausfallrisiko |
| **Sinnvolle Mindest-Order** | **`min_order_eur = 1.000 €`** (Fixfee `5,90 €` → `0,59 %` / Seite!) | **`min_order_eur = 500 €`** (IBKR `3,00 €` → `0,60 %` / Seite) |
| **Empfehlung nach Kapital** | **Pflicht-Default für `10.000 €`** | **Erst prüfen ab `25.000–50.000 €`** (falls E1kv-Aufwand bewusst in Kauf genommen) |

### Exakte Kostenszenarien für den Backtest (Taker-Only)

Alle Fixgebühren- und Spread-Werte sind konservative Arbeitsannahmen bis zum Abschluss von Phase 0:

| Szenario | Option 1: Fixfee / Order (XETRA) | Option 1: Spread+Slip / Seite | Option 2: IBKR Fixfee / Min | Option 2: IBKR var. + Slip / Seite | Option 2: Krypto-Spot Fee + Slip / Seite | Option 2: FX EUR/USD (falls nötig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A (Basis, realistisch)** | **`8,00 € / 12,00 € / 22,00 €`** *(Flatex PLV + ~2,10 € Fremdspesen)* | `0,10 %` (`10 bps`) | **`1,25 €` Min (`0,05 %`, Max `29 €`)** | `0,05 %` Slippage | **`0,80 %` (`0,60 %` ab 2,5k) + `0,05 %` Slip** | `0,02 %` (min. `2 €`) |
| **B (2× Stress / Kill-Hürde)** | **`16,00 € / 24,00 € / 44,00 €`** | `0,20 %` (`20 bps`) | **`2,50 €` Min (`0,10 %`)** | `0,10 %` Slippage | **`1,60 %` (`1,20 %` ab 2,5k) + `0,10 %` Slip** | `0,04 %` (min. `4 €`) |

**Warum streng Taker-Only:** Limit-/Maker-Orders werden im Backtest nicht optimistisch simuliert (*Adverse Selection Bias*: fallende Märkte füllen Kauf-Limits zuverlässig, starke Ausbrüche laufen ohne Fill weg).

---

## 4. Kapital- & Break-even-Analyse (`10.000 €` / `25.000 €` / `50.000 €`)

Rechnung für das **Primärsystem `M2` (`N = 3` Risiko-Assets, `b = (0,40, 0,40, 0,20)`, `K = 3` Horizonte `{20, 60, 120}`)**:

| Kennzahl | **`10.000 €`** | **`25.000 €`** | **`50.000 €`** |
| --- | ---: | ---: | ---: |
| Ziel-Bucket `EQ_WORLD` (`40 %`) / 1 Horizont-Stufe (`1/3`) | `4.000 €` / `1.333 €` | `10.000 €` / `3.333 €` | `20.000 €` / `6.667 €` |
| Ziel-Bucket `GOLD` (`40 %`) / 1 Horizont-Stufe (`1/3`) | `4.000 €` / `1.333 €` | `10.000 €` / `3.333 €` | `20.000 €` / `6.667 €` |
| Ziel-Bucket `BTC` (`20 %`) / 1 Horizont-Stufe (`1/3`) | `2.000 €` / `667 €` *(unter `min_order`!)* | `5.000 €` / `1.667 €` | `10.000 €` / `3.333 €` |
| Fixgebühr `5,90 €` bei `1.000 €` Order (einseitig / RT) | `0,59 %` / **`1,18 %`** | `0,24 %` / `0,47 %` *(bei `2,5k`)* | `0,12 %` / `0,24 %` *(bei `5k`)* |
| Fixkosten bei `~8` Orders/Jahr (Option 1, Szenario A) | `47,20 €` (`0,47 % p.a.`) | `47,20 €` (`0,19 % p.a.`) | `47,20 €` (`0,09 % p.a.`) |
| Fixkosten + Spread bei `~8` Orders/Jahr (Option 1, A) | `~70–95 €` (`0,7–1,0 % p.a.`) | `~105–150 €` (`0,4–0,6 % p.a.`) | `~160–240 €` (`0,3–0,5 % p.a.`) |
| Steuerberater-Break-even (Option 2, geschätzt `300–600 € p.a.`) | **`3,0–6,0 % p.a.`** *(tödlich!)* | `1,2–2,4 % p.a.` *(grenzwertig)* | `0,6–1,2 % p.a.` *(machbar)* |
| **Gesamturteil Wirtschaftlichkeit** | **Nur Option 1 mit strengem `min_order_eur = 1.000 €` & niedrigem Turnover (`≤ 8–10` Orders/Jahr)** | Option 1 weiter überlegen; Option 2 erst bei Eigen-E1kv | Option 1 & 2 beide wirtschaftlich tragfähig |

**Wichtige arithmetische Folge für `10.000 €`:**
- Eine einzelne `1/3`-Stufe von `BTC` (`667 €`) liegt **unter** `min_order_eur = 1.000 €`.
- Bei `10.000 €` baut sich `BTC` daher durch die Mindestorder-Regel effektiv erst ab `S_BTC ≥ 2/3` (`1.333 €`) bzw. vollständigem Entry auf – statt teure `300–600 €`-Mikro-Orders zu feuern. **Das ist gewollt** und muss im Backtest exakt so abgebildet werden (`min_order_eur` nicht weglassen!).
- Bei `4`–`6` Assets oder `4` Horizonten würde das Problem sofort eskalieren; deshalb ist das v2-Universum hart auf **`N = 3` Risiko-Assets + Cash-Residual** und **`K = 3` Horizonte** begrenzt.

---

## 5. Österreichische Steuer-Realität (`AT-KESt`) & MiCA-Hinweis

*(Ausschließlich als technische Rahmenbedingung – **keine Steuerberatung**. Alle Details in Phase 0 mit BMF/ÖKB/Broker-FAQ verifizieren!)*

1. **Steuersatz & Bewertungsmethode:**
   - **27,5 % KESt** auf realisierte Veräußerungsgewinne bei Wertpapieren (ETFs/ETCs/ETPs) und Krypto-Neubestand (Anschaffung ab `01.03.2022`).
   - **Gleitender Durchschnittspreis (nicht FIFO!):** Sowohl für Wertpapiere als auch für Kryptowährungen schreibt das österreichische Steuerrecht bei gleichartigen Beständen den gleitenden Durchschnitt der Anschaffungskosten vor. Das Backtest-Steuermodell (siehe [04_backtest_validation_and_kill_criteria.md](04_backtest_validation_and_kill_criteria.md)) implementiert zwingend diese Methode.
2. **Steuerstundungs-Nachteil von aktivem Trend-Trading:**
   - **Buy & Hold** verzinst unversteuerte Kursgewinne über Jahre weiter (bei thesaurierenden Meldefonds-ETFs fallen lediglich laufende *ausschüttungsgleiche Erträge* / AgE an).
   - **Aktives Trend-Following** entzieht dem Zinseszins bei jedem Exit **`27,5 %` der realisierten Gewinne**. Dieser Effekt ist kein Nebensatz, sondern wird im Backtest als **harte Nachsteuer-Vergleichskurve** gegen steuerstundendes `B0a` / `B0b` ausgewiesen.
3. **Sonderprüfungen in Phase 0 (entscheiden über Steuereinfachheit in Option 1!):**
   - **Meldefonds-Status (`EQ_WORLD`):** `EUNL.DE` (`IE00B4L5Y983`) ist bei der ÖKB als thesaurierender **Meldefonds** registriert (verifiziert).
   - **Gold-ETC (`GOLD`):** `EWG2.SG` (EUWAX Gold II, `DE000EWG2LD7`, TER `0,00 %`, keine Flatex-Verwahrgebühr wie bei `4GLD.DE`). Beim Börsenverkauf über Flatex AT fallen **`27,5 % KESt`** im Wertpapier-Topf an (keine 1J-Steuerfreiheit ohne physische Auslieferung!). *Schriftliche Depot-Bestätigung vor Echtgeld `[PHASE-0 VERIFIZIEREN]`.*
   - **BTC-ETP (`BTC`, Option 1):** `VBTC.DE` (VanEck Bitcoin ETN A, `DE000A28M8D0`, TER `1,00 %`) wird bei Flatex AT steuereinfach mit **`27,5 % KESt`** abgerechnet — allerdings in einem **separaten Krypto-Verlusttopf** (kein automatischer bankseitiger Ausgleich gegen `EUNL.DE`/`EWG2.SG`; Topf-übergreifende Verrechnung nur manuell über `E1kv`). *Schriftliche Depot-Bestätigung vor Echtgeld `[PHASE-0 VERIFIZIEREN]`.*
   - **Verlustausgleichs-Töpfe:** In AT dürfen realisierte Verluste aus Kryptowährungen und Wertpapieren/ETFs **nicht beliebig zwischen Töpfen** (z. B. Spot-Krypto vs. Aktien-ETF) verrechnet werden. In Option 1 greift der automatische KESt-Ausgleich nur für gleichartige Wertpapier-Einkünfte. `[PHASE-0 VERIFIZIEREN]`
4. **MiCA-Hinweis:** Für Option 2 dürfen nur in der EU/EEA MiCA-konform zugelassene CASPs genutzt werden; Krypto-zu-Krypto-Tausch (`BTC ↔ USDC/EURC`) vs. Fiat-Tausch (`BTC ↔ EUR`) ist steuerlich sauber zu trennen (`BTC/EUR` bevorzugen!). `[PHASE-0 VERIFIZIEREN]`

---

## 6. Go/No-Go-Notiz: Exogene Makro-Daten (max. 1 Seite)

- **Bewertete Idee:** Zusätzlicher Regime-Filter auf Basis langsamer Makro-/Liquiditätsreihen (z. B. US-Realrenditen, DXY, globale Geldmenge).
- **Harte Zulassungsbedingung:** Revisionsfreie **Point-in-Time-Langfristreihen (`≥ 10 Jahre`)** inklusive exakter historischer **Publication-Lags** (keine nachträglich revidierten FRED-Daten mit Lookahead!). Spot-BTC-ETFs (`seit 2024`) sind explizit **zu kurz** für jeden belastbaren Backtest.
- **Entscheidung für v2:** **`STREICHEN` (No-Go im MVP).** Preisbasierte Trend-Signale auf Aktien, Gold und BTC bilden Makro-/Liquiditäts-Regime bereits verzögert und revisionsfrei ab. Eine exogene Makro-Schicht fügt neue Datenquellen, Lags, potenzielle Revisionen und zusätzliche Parameter hinzu, ohne dass bei `10.000 €` und `K = 3` ein sauberer Mehrwert belegt ist. *(Spätere Prüfung erst als eigenständiges v3-Projekt.)*
- **Carry / Funding-Rate-Harvesting:** **Sofort gestrichen** (siehe Abschnitt 7).

---

## 7. Explizite Verbote & Anti-Sackgassen

Diese Verbote gelten **verbindlich für alle 5 Dokumente** in `docs/v2/`:
1. **Kein Carry / Funding-Rate-Harvesting** bei `10.000 €` in Österreich (MiCA-Derivate-Hürden, Kontrahenten-/Liquidationsrisiko, `< 5.000 €`/Leg, E1kv-Steuerkomplexität).
2. **Kein Intraday (`< 1D`)** bei `10.000 €` Retail-Kosten.
3. **Kein Deep Learning, LSTM, Transformer, LightGBM/XGBoost oder anderes ML** auf wenigen tausend Tagesbars (empirisch in v1 widerlegt).
4. **Kein Indikator-Friedhof** (`RSI`, `MACD`, `Bollinger`, `Ichimoku`, …).
5. **Kein Grid-Search, keine Optimierung von Ensemble-Gewichten, kein nachträgliches Retuning.**
6. **Keine Altcoin-Korrelationstäuschung** (`ETH` / Altcoins ≠ Diversifikation).
7. **Keine doppelte Vol-Skalierung (`1/rv²`)** und **kein Geldmarkt-/Kurzläufer-Asset im Vol-Parity-Schema.**
8. **Kein optimistisches Maker-/Limit-Backtesting** und **kein Limit-Fill-Audit ohne kontinuierliches Live-Orderbuch/Quote-Tape.**
9. **Keine Echtgeld-Order-Ausführung und keine Exchange-/Broker-API-Keys im MVP** (Read-Only-Marktdaten + atomares Paper-Trading).
10. **Kein Überschreiben von `docs/` (v1) und kein Programmcode vor Abschluss von Phase 0.**

---

## Offene Risiken & bewusste Trade-offs

- **Steuereinfachheit vs. Fixgebühren (Option 1):** Option 1 spart massiv Zeit und E1kv-Fehlerpotenzial, bestraft aber kleine Rebalancings mit `5,90–15,90 €` Fixgebühr. Bei `10.000 €` erzwingt das einen trägeren, gröberen Positionsaufbau (insb. bei `BTC`).
- **ETP-Emittenten- & Wochenend-Gap-Risiko:** Ein physisch besicherter BTC-ETP auf XETRA kann an Wochenenden oder nachts nicht verkauft werden; bei einem `-20 %`-Samstags-Crash entsteht der Fill erst am Montag-Open.
- **Steuerliche Asymmetrie bei Gold-ETC & BTC-ETP:** Sollte sich in Phase 0 herausstellen, dass Flatex AT das gewählte BTC-ETP oder Gold-ETC *nicht* steuereinfach oder *nicht* verlustausgleichsfähig abrechnet, verliert Option 1 einen Teil ihres Hauptvorteils.
- **Kein CTA-Krisen-Alpha in Zinsschocks:** Ein ungehebeltes Long-Only-3-Asset-System erzielt bei gleichzeitigen Aktien-/Gold-/BTC-Abverkäufen (z. B. `2022`) keine positiven Krisen-Gewinne; es reduziert Verluste lediglich verzögert über Cash.
- **Fragwürdiger Euro-Hebel bei `10.000 €`:** Selbst `+2 % p.a.` Überrendite nach Steuern entsprechen bei `10.000 €` nur `200 € p.a.`. Wenn der persönliche Aufwand für Betrieb und Kontrolle zu hoch wird, schlägt ein passiver Welt-ETF-Sparplan dieses System im Aufwand-zu-Euro-Verhältnis klar.
