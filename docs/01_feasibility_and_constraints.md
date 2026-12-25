# 01 – Machbarkeit, Kostenmathematik & Rahmenbedingungen

> **Kernfrage:** Kann ein BTC-Spot-System für einen Retail-Lernenden in Österreich **nach realistischen Taker-Gebühren, Slippage und Marktstruktur** überhaupt einen positiven Erwartungswert liefern – und auf welchem Timeframe?

---

## 1. Zweck, Standort & strikte Zwei-Umgebungen-Regel

- **Standort & Regulatorik:** Österreich (EU / MiCA / AT-KESt).
- **Projektzweck:** Reines Lern- und Forschungsprojekt. Reales Kapital ist hart auf **max. 10 €** begrenzt.
- **Konsequenz – Zwei getrennte Umgebungen:**

| Umgebung | Kapital | Zweck | Validierungskraft |
| --- | --- | --- | --- |
| **Research, Backtest & Paper-Trading** | **10.000 € virtuell** | Sauberes Position-Sizing, Vol-Targeting, Kosten- & Risiko-Analyse unter realen Retail-Gebühren | **Ja** (einzige Strategie-Validierung) |
| **Live-Echtgeld** | **max. 10 €** | Optionaler einmaliger API-Smoke-Test ganz am Ende (Order absetzen, Status prüfen, schließen) | **Nein** (ungeeignet für Strategie-Tests) |

**Warum 10 € kein Strategie-Test sein können:**
- **Mindestordergrößen (`Min-Notional`):** Auf Spot-Börsen liegen Mindestorderwerte typischerweise bei ~5–10 € (oder Equivalent in USDC). Teil-Positionen (z. B. 30 % Investitionsquote) oder Rebalancing-Schritte sind damit technisch nicht ausführbar.
- **Steuer- & Dokumentations-Overhead (AT-KESt, *keine Steuerberatung*):** In Österreich gilt für Krypto-Neubestand (Anschaffung seit 01.03.2022) grundsätzlich **27,5 % KESt** auf realisierte Gewinne. Auslandsbörsen (Binance, Kraken Pro) sind *nicht* steuereinfach → jede reale Veräußerung löst Selbstberechnungs- und Dokumentationspflichten (E1kv) aus. Umgekehrt sind steuereinfache Broker (z. B. Bitpanda) im Retail-Bereich oft mit ~1–1,5 % Spread/Gebühren pro Seite belegt, was aktives Swing-Trading rechnerisch zerstört.
- **MiCA-/Stablecoin-Hinweis:** Vor jedem realen Kapital-Einsatz über 10 € ist zu klären, wie Täusche zwischen BTC und MiCA-regulierten E-Money-Token (`USDC`/`EURC`) steuerlich behandelt werden (Stichwort Krypto-zu-Krypto-Steuerneutralität vs. Fiat-Tausch `EUR`). Im Paper-Backtest rechnen wir Vorsteuer, da Brutto-Edge nach Gebühren überhaupt erst existieren muss.

---

## 2. Handelsprodukt & Börsenwahl

### Handelsprodukt: BTC Spot (Long / Cash)
- **Positionsraum:** $w_t \in \{0, 1\}$ (bzw. mit Vol-Targeting $w_t \in [0, 1]$). Kein Leverage, kein Shorting.
- **Bewusst *keine* Perpetual Futures als Handelsvehikel:**
  1. Regulatorische Einschränkungen für EU-/AT-Retail unter MiCA.
  2. Laufende **Funding-Kosten** (in Bullenmärkten häufig ~10–40 %+ p.a. Drain für Longs).
  3. **Liquidationsrisiko** bei Flash-Crashes und erhöhter operativer Komplexität.

### Trennung: Datenquelle vs. Ausführungs-Referenz

| Rolle | Plattform / Paar | Begründung |
| --- | --- | --- |
| **Research-Daten (0 €)** | `data.binance.vision` – **`BTCUSDT` Spot** (+ Perp-Kontext) | Längste, liquideste öffentliche Historie (Spot ab Aug. 2017, Perp ab Sept. 2019). Voll reproduzierbar. |
| **EU-Ausführungs- & Kosten-Referenz** | **Binance EU Spot** (`BTC/USDC` / `BTC/EUR`) & **Kraken Pro** (`BTC/EUR`) | Realistische Retail-Gebührenstruktur für Österreich. Live-Fee-Tier wird an Tag 1 direkt auf der Börsenseite verifiziert. |

> **Währungs- & Liquiditäts-Vorbehalt:** Der Backtest läuft auf `BTCUSDT`. Ein reales `BTC/EUR`-Konto unterliegt zusätzlich EUR/USD-Wechselkursschwankungen und leicht breiteren Spreads. Das konservative Kosten-Szenario B puffert diese Differenz bewusst ab.

---

## 3. Konservatives Kostenmodell (Taker-Only)

### Warum kein Maker-Backtest? (Adverse Selection Bias)
Limit-Orders (Maker) haben niedrigere Gebühren (z. B. 0,02–0,10 %), täuschen im Backtest aber systematisch **Phantom-Profite** vor:
- **Fällt der Markt gegen dich**, wird deine Kauf-Limit-Order zuverlässig gefüllt → du sitzt im vollen Verlust.
- **Läuft dein Signal sofort stark weg**, bleibt deine Limit-Order oft ungefüllt → du verpasst die besten Gewinner.

Dieses Phänomen heißt **Adverse Selection Bias** (negative Auswahl). Ohne echte L2-Queue-Simulation sind Maker-Fills nicht seriös modellierbar. Deshalb gilt strikt: **Taker-Orders only.**

### Referenz-Szenarien & verpflichtende Stresstests

| Szenario | Referenz | Taker-Fee / Seite | Slippage + Half-Spread / Seite | Einseitig | Roundtrip ($c_{\text{RT}}$) | 1,5x Stress | 2,0x Stress |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A (Basis)** | Binance Spot Proxy | 0,10 % | 0,05 % | 0,15 % | **0,30 % (30 bps)** | 0,45 % (45 bps) | **0,60 % (60 bps)** |
| **B (Konservativ)** | Kraken Pro Entry-Tier / EUR-Buch | 0,25 % | 0,05 % | 0,30 % | **0,60 % (60 bps)** | 0,90 % (90 bps) | **1,20 % (120 bps)** |

*(1 bp = 0,01 %. Bei 2x Stress auf Szenario A entspricht der Test exakt dem konservativen Basis-Szenario B.)*

---

## 4. Kostenmathematik nach Timeframes

Ein Handelssystem lebt nur, wenn die typische mitgenommene Preisbewegung ein **Vielfaches** der Roundtrip-Kosten beträgt.

**Jährlicher Kosten-Drag:**
$$D_{\text{p.a.}} = N_{\text{RT}} \cdot c_{\text{RT}}$$

- $N_{\text{RT}}$ = Anzahl abgeschlossener Roundtrip-Trades (Kauf + Verkauf) pro Jahr
- $c_{\text{RT}}$ = Roundtrip-Kosten (0,30 % bis 0,60 %)

**Rechenbeispiel:**
- **150 Trades/Jahr** (aktives Intraday) × 0,30 % = **45 % p.a. Fee-Drag** (bei Szenario B: **90 % p.a.**) → rechnerisch tot.
- **10–35 Trades/Jahr** (Swing / Regime) × 0,30 % = **3,0–10,5 % p.a. Fee-Drag** (bei Szenario B: **6,0–21,0 % p.a.**) → überlebbar, *wenn* echtes Signal existiert.

| Timeframe | Typische Bar-Spanne* | Typische Ziel-Bewegung | Kostenanteil (30–60 bps RT) | Haupt-Gegenseite im Markt | Lokal ohne 24/7-VPS? | Urteil |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `1m` / `5m` | ~0,15–0,45 % | ~0,3–0,8 % | **38–200 %** (unspielbar) | HFT, Market-Maker, L2-Bots | Nein | **Ausgeschlossen** |
| `15m` | ~0,4–0,8 % | ~0,8–1,5 % | **20–75 %** | Prop-Desks, Intraday-Algos | Nein | **Ausgeschlossen** |
| `1h` | ~0,8–1,5 % | ~1,5–3,5 % | **9–40 %** | Kurzfrist-Quants, Perp-Flow | Eingeschränkt | Zurückgestellt |
| `4h` | ~1,6–3,0 % | ~4–10 % | **3–15 %** | Swing-Fonds, Trend-Trader | Ja (6x/Tag) | **Sekundär-Option** |
| **`1D`** | **~3,5–6,0 %** | **~10–30 %+** | **1–6 %** | **Makro-/ETF-Flows, Retail-Panik** | **Ja (1x/Tag)** | **Primär (MVP)** |

*\*Grobe Größenordnung in normalen BTC-Phasen (in Low-Vol-Chop deutlich kleiner, in Crashs deutlich größer).*

### Entscheidung
- **Primär-Timeframe für das MVP: `1D` (UTC 00:00 Close).** Beste Signal-zu-Kosten-Ratio, längste saubere Historie, minimaler Turnover, läuft als simples lokales Tages-Skript ohne bezahlten Server.
- **Sekundär-Option: `4h`.** Erst prüfen, wenn die `1D`-Pipeline steht und sauber verstanden ist – und nur, falls der Turnover ähnlich niedrig bleibt.
- **Strikt ausgeschlossen:** Sekunden, `1m`, `5m`, `15m`.

---

## 5. Kritischer Realitätscheck vor dem Start

1. **BTC-Drift & Benchmark-Falle:** BTC hatte historisch starken Aufwärtsdrift. Eine Long-Strategie mit positivem Erwartungswert ist noch kein Erfolg, wenn sie schlechter abschneidet als einfaches **Buy & Hold** (siehe harte Kill-Kriterien in [04_backtest_and_validation.md](04_backtest_and_validation.md)).
2. **Winzige Stichprobengröße:** Liquide BTC-Historie seit 2018 umfasst nur ~2 volle Marktzyklen (~3.000 Daily-Bars). Das schließt komplexe Modelle aus und erzwingt maximale Bescheidenheit bei Parametern.
3. **Wann wir zufrieden sind:** Entweder finden wir eine simple, robuste Regel/Filterung, die nach Kosten das Risiko-Rendite-Profil (Sharpe/Calmar, Max Drawdown) spürbar verbessert – **oder** wir falsifizieren die Idee sauber. Beides ist für ein Lernprojekt ein volles Ergebnis.
