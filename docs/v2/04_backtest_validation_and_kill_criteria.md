# 04 – Backtest-Gleichungen, Validierung, AT-KESt & 8 Kill-Kriterien (BTCJumper v2)

> **Grundsatz:** Ein Backtest beweist keinen Edge – er tötet fragile Ideen. Weil v2 **ML-frei** ist, verzichten wir bewusst auf Cargo-Cult-Purge/Embargo und setzen stattdessen auf **Regime-Konsistenz, Excess-Return ggü. `€STR`, Vol-Matched Buy & Hold, AT-Nachsteuer-Compounding und Signal-Plateau-Tests**.

**Dokumenten-Status:** Verbindliche Spezifikation (Entwurf vor Phase-0-Faktenprüfung). Alle Kostensätze mit `[PHASE-0 VERIFIZIEREN]` stammen konsistent aus [01_feasibility_and_constraints.md](01_feasibility_and_constraints.md).

---

## 1. Exakte, leakfreie Multi-Asset-Backtest-Gleichungen in `EUR`

### Option 1 (Primär: **1 gemeinsamer EUR-Cash-Pool**, XETRA)
Für jeden XETRA-Handelstag $t$:
1. **Signalentscheidung bei `decision_time_utc[t]` (`17:35 Europe/Berlin`):** Berechne $w^{\text{target}}_{i,t}$ ausschließlich aus Daten $\le \text{Close}_t$.
2. **Ausführung am nächsten regulären XETRA-Open (`09:00 Europe/Berlin`, Tag $t+1$):**
   - Portfoliowert unmittelbar vor Rebalancing:
     $$E^{\text{pre}}_{t+1} = C_t \cdot (1 + r^{\text{cash}}_t) + \sum_{i=1}^{3} q_{i,t} \cdot O_{i,t+1}$$
   - Gedriftetes Gewicht je Asset: $w^{\text{drifted}}_{i,t} = \frac{q_{i,t} \cdot O_{i,t+1}}{E^{\text{pre}}_{t+1}}$.
   - **Band- & Mindestorder-Prüfung (identisch zu Paper-Trading):**
     - Falls $S_{i,t} = 0$ (`force_zero_exit`): Zielstückzahl $q^{\text{tgt}}_{i} = 0$.
     - Sonst falls $|w^{\text{target}}_{i,t} - w^{\text{drifted}}_{i,t}| \le \text{delta\_band}$ (`0,05`): $q^{\text{tgt}}_i = q_{i,t}$.
     - Sonst berechne $\Delta \text{EUR}_i = w^{\text{target}}_{i,t} \cdot E^{\text{pre}}_{t+1} - q_{i,t} \cdot O_{i,t+1}$.
     - Falls $|\Delta \text{EUR}_i| < \text{min\_order\_eur}$ (`1.000 €` Option 1 / `500 €` Option 2): Order unterdrücken ($q^{\text{tgt}}_i = q_{i,t}$).
     - Sonst **ganze Stückzahl**: $\Delta q_i = \text{sign}(\Delta \text{EUR}_i) \cdot \left\lfloor \frac{|\Delta \text{EUR}_i|}{O_{i,t+1} \cdot (1 + c_{\text{var}})} \right\rfloor$, `Verkäufe vor Käufen`!
   - **Exakte Orderkosten (gestaffelte Fixgebühr + variabel + Spread/Slippage):**
     $$\text{Cost}_{i,t+1} = \mathbb{1}_{\Delta q_i \neq 0} \cdot \left( f_{\text{fix}}(\text{notional}) + |\Delta q_i| \cdot O_{i,t+1} \cdot (f_{\text{var}} + s_{\text{slip}}) \right)$$
     *(Option 1 Szenario A: `8 / 12 / 22 €` inkl. XETRA-Fremdspesen + `10 bps`; Szenario B: `16 / 24 / 44 €` + `20 bps`.)*
   - **Cash-Prüfung:** Reicht $C^{\text{post}}$ nach Verkäufen nicht für alle Käufe + Kosten, skaliere Kauf-Stückzahlen abwärts (`floor`) — **kein implizites Margin/Überziehen!**
3. **Verzinsung des Cash-Residuals:**
   - **Hauptauswertung:** Historischer `€STR` (`EONIA - 8,5 bps` vor Okt. 2019), konservativ `0` an Tagen mit negativem Leitzins (*realistischer Bank-/Tagesgeldkonto-Boden: `max(0, €STR - 0,25 %)`*, um Negativzinsen/Bankmarge abzubilden).
   - **Pflicht-Stresstest:** Komplett ohne Cash-Zins (`0,0 %`).
4. **Portfolio-Update & Drawdown:**
   $$E_{t+1} = C_{t+1} + \sum_i q_{i,t+1} \cdot O_{i,t+1}, \qquad r^{\text{net}}_{t+1} = \frac{E_{t+1}}{E^{\text{pre}}_{t+1}} - 1$$
   *(Niemals Fill am Signal-`Close_t`!)*

### Option 2 (Sekundär: **2 getrennte Venue-Cash-Silos**)
- Identische Logik, aber mit **zwei separaten Cash-Variablen**: `C_tradfi` (IBKR: `EQ_WORLD`, `GOLD`) und `C_crypto` (Kraken: `BTC/EUR`).
- **Strenges Silo-Gesetz:** Ein Verkauf von `BTC` füllt ausschließlich `C_crypto`; `EQ_WORLD`-/`GOLD`-Käufe dürfen nur aus `C_tradfi` bezahlt werden!
- **SEPA-Transfer-Modellierung (falls explizit ausgelöst):** Nur wenn die Imbalance `> 1.500 €` beträgt und kein Trade offen ist; **Transferdauer `2` Banktage** ohne Verzinsung/Marktexposure.
- **Asynchronität:** TradFi-Orders werden nur an Tagen mit `is_tradable == True` ausgeführt.

---

## 2. AT-KESt-Nachsteuer-Compounding (`27,5 %`, gleitender Durchschnittspreis)

Jede Strategie und jeder Benchmark wird **zusätzlich zur Vorsteuer-Kurve** parallel mit einem **eigenen österreichischen Steuer-Ledger** simuliert *(kein Steuerberater-Ersatz; Näherung für fairen Vergleich ggü. Buy & Hold!)*:

1. **Gleitender Durchschnittspreis (je Asset $i$, nicht FIFO!):**
   - Bei Kauf von $\Delta q > 0$ zu Preis $O$ und Anschaffungskosten $\text{Cost}$:
     $$\text{basis}^{\text{neu}}_i = \frac{q_i \cdot \text{basis}^{\text{alt}}_i + \Delta q \cdot O + \text{Cost}}{q_i + \Delta q}$$
   - Bei Verkauf von $\Delta q < 0$ zu Preis $O$ und Kosten $\text{Cost}$:
     $$\text{gain}_i = |\Delta q| \cdot (O - \text{basis}_i) - \text{Cost}$$
2. **Realisierte Steuer & Verlustausgleich:**
   - **Getrennte Verlusttöpfe (sowohl Option 1 als auch Option 2!):** `pot_securities` (`EQ_WORLD` + `GOLD`) und `pot_crypto` (`BTC`) werden konservativ **streng getrennt** saldiert (bei Flatex AT erfolgt zwischen Krypto-ETP und Wertpapieren kein automatischer bankseitiger Ausgleich; Topf-übergreifende Verrechnung nur manuell per `E1kv`). Kalendertags-/Jahressaldierung (`27,5 %` auf positiven laufenden Topf-Saldo; Verlustvortrag nur im laufenden Kalenderjahr, Reset am `01.01.`).
3. **Steuerstundung bei Buy & Hold (`B0a`, `B0b`):**
   - Kursgewinne bleiben **unversteuert im Depot**, bis ein Rebalancing-Verkauf oder das Enddatum erreicht wird; für `EQ_WORLD` wird eine konservative **jährliche AgE-Steuerlast** (ca. `0,5 %` des ETF-Werts als pauschale Vorabbelastung `[PHASE-0 VERIFIZIEREN]`) abgezogen.
   - **End-Liquidation:** Zur Fairness wird **sowohl** die **laufende Nachsteuer-Equity (Steuerstundung sichtbar!)** als auch die **End-Equity nach fiktiver Liquidation** ausgewiesen.

---

## 3. Ehrliche Validierung ohne ML-Cargo-Cult

- **Kein Walk-Forward mit Purge/Embargo:** Da `M1`, `M2` und `M3` **keine** trainierten Parameter und **keine** überlappenden Forward-Labels besitzen, gibt es nichts zu purgen oder zu embargieren.
- **Regime- & Subperioden-Auswertung (Pflicht):**
  - **Track 1 (`2005–2024`, US-Proxys `SPY`/`GLD`):** Gesamtzeitraum **plus** einzeln:
    - `2008–2009` (Globale Finanzkrise / GFC)
    - `2011–2012` (Eurokrise / Gold-Peak)
    - `2020` (COVID-Crash & V-Reversal)
    - `2022` (Globaler Inflations- & Zinsschock)
    - `2013–2019` (Langer Bullenmarkt / Niedrigzins)
  - **Track 2 (`2018–2024`, EUR-Produkte + BTC):** Gesamtzeitraum **plus** einzeln:
    - `2018–2021` (Krypto-Winter + COVID + Bullrun — *Cross-Generation-In-Sample*)
    - `2022` (Krypto- & Zins-Crash — *Cross-Generation-In-Sample*)
    - `2023–2024` (Erholung & Bullrun — *Cross-Generation-In-Sample*)
- **One-Shot-Holdout-Tresor (`2025-01-01` – heute):**
  - Strikter Hard-Lock auf `trade_date >= 2025-01-01`.
  - Freigabe nur einmalig für **genau einen** eingefrorenen Finalisten per expliziter Bestätigung (`UNLOCK V2 HOLDOUT ONCE`).
  - Unveränderliches Append-Only-Protokoll: **`data/audit/v2_holdout_access.jsonl`** (eigenes Log, kollidiert nicht mit v1!).

---

## 4. Pflicht-Metriken, 1D-OAT-Sensitivität & Statistik

### Pflicht-Metriken (vor und nach AT-KESt, für Szenario A & B)
- **Rendite & Risiko:** CAGR, annualisierte Volatilität, **Excess-Return-Sharpe** ($\frac{\overline{r - r_f}}{\sigma(r - r_f)} \cdot \sqrt{252}$ mit $r_f = \text{€STR}$) **und** klassischer Sharpe ($r_f = 0$), Sortino, Max Drawdown, Calmar ($\text{CAGR}/|\text{MaxDD}|$), längste Underwater-Dauer (Monate).
- **Kosten & Aktivität:** Annual Turnover ($\sum |\Delta \text{EUR}| / \overline{E} / \text{Jahre}$), **Fixfee-Drag (% p.a.)**, **Gesamt-Kosten-Drag (% p.a.)**, Order-Anzahl pro Jahr, **Ø Ordergröße in €**, **verworfene Orders** (durch `min_order_eur` bzw. `min_weight`), Time-in-Market je Asset.
- **Diversifikations-Nachweis:** Rendite-Beitrag je Asset (`EUR` & `%`), **Stress-Tail-Korrelationsmatrix** (Korrelation nur an den schlechtesten `10 %` der `EQ_WORLD`-Wochen!), Vergleich **M2 vs. `B0b` (Vol-Matched Buy & Hold)**.

### Eindeutiges 1D-OAT-Sensitivitäts-Protokoll (kein verdecktes N-D-Grid!)
Jede Achse wird **einzeln (One-at-a-Time)** bei festgehaltenen übrigen Standardparametern geprüft — **`sigma_target` ist explizit KEINE Sharpe-Plateau-Achse!**

| Achse | Raster (5 / 3 Punkte, identisch für `M1`, `M2`, `M3`) | Bewertet als |
| --- | --- | --- |
| **Gemeinsame Horizont-Skalierung** | `H × {0,80,\; 1,00,\; 1,20}` → `{16,48,96}`, `{20,60,120}`, `{24,72,144}` | **Signal-Plateau** (Worst-Neighbor Excess-Sharpe @ Szenario B) |
| **Hysterese $h$** | `{0,0\,\%,\; 0,5\,\%,\; 1,0\,\%,\; 1,5\,\%,\; 2,0\,\%}` | **Signal-Plateau** (Worst-Neighbor Excess-Sharpe @ Szenario B) |
| **Rebalance-Band `delta_band`** | `{3\,\%,\; 5\,\%,\; 7\,\%}` | **Signal-Plateau** (Worst-Neighbor Excess-Sharpe @ Szenario B) |
| *`sigma_target` (separat!)* | `{9\,\%,\; 12\,\%,\; 15\,\%}` | *Nur Skalierungs-Check für MaxDD & CAGR — **nicht** im Plateau-Score!* |

### Statistische Anti-Overfitting-Kontrollen
- **Stationärer Block-Bootstrap** (Blocklänge `20` Handelstage, `5.000` Resamples) für **95-%-Konfidenzintervalle** von Excess-Sharpe und MaxDD-Differenz (`M2 - B0b`).
- **Experiment-Zähler:** Fest dokumentierte Anzahl aller getesteten Kandidaten (`7`) + OAT-Läufe — dient als explizite Warnung gegen Multiple-Testing (Deflated-Sharpe-Abschätzung als Zusatzinfo, kein alleiniger Gatekeeper).

---

## 5. Genau 8 harte numerische Kill-Kriterien (PASS / KILL)

**Problem aus v1 gelöst:** Statt einer starren `≥ 20 Trades`-Regel (die in v1 `R1`/`R2` tötete und 1-Tages-Whipsaws belohnte!) messen wir **unabhängige Asset-Episoden** (ein vollständiger `S > 0 → S == 0`-Zyklus je Asset, **nicht** einzelne `1/3`-Aufstockungen oder Zitter-Orders!) **plus** maximale Einzel-Episoden-Konzentration.

**Ein einziges `KILL` bedeutet: Kandidat wird nicht für den Holdout freigegeben.**

| # | Kriterium | Harte Kill-Bedingung (Option 1, `10.000 €`) | Warum |
| ---: | --- | --- | --- |
| **1** | **Echter Excess-Return nach Kosten** | Track 1 (`2005–2024`) **oder** Track 2 (`2018–2024`) zeigt bei Szenario A (Basis): **Excess-CAGR ggü. `B1` (`€STR`) $\le 0\,\%$** oder **Excess-Sharpe $\le 0{,}20$**. | Muss Geldmarkt nach Kosten klar schlagen. |
| **2** | **Kosten- & `10k`-Fixgebühren-Robustheit** | Unter **Szenario B (2× Stress + Fixgebühr)** fällt der Excess-Sharpe auf **$\le 0{,}0$** oder bricht um **$> 40\,\%$** ggü. Szenario A ein — **oder** Gesamt-Kosten-Drag **$> 1{,}5\,\%$ p.a.** bei `10.000 €`. | Verhindert Fixgebühren-Tod bei `10.000 €`. |
| **3** | **Echter Drawdown-Vorteil ggü. `B0a` & `B0b`** | Auf Track 1 **und** Track 2 gilt *nicht*: `|MaxDD(M)| ≤ 0,80 × |MaxDD(B0a)|` **und** (`MaxDD` oder `Calmar` besser als **Vol-Matched `B0b`**). | Verhindert den „Cash-Trick“ bei Drawdown-Zielen. |
| **4** | **Signal-Plateau-Robustheit (OAT @ B)** | Der **Worst-Neighbor Excess-Sharpe** über `{Horizont-Skalierung, Hysterese, delta_band}` bei **Szenario B** fällt um **$> 35\,\%$** unter den Default-Wert (oder unter `0,15`). | Schließt scharfe Einzel-Peaks wie v1 `τ = 0,55` aus. |
| **5** | **Stichprobe & Anti-Konzentration** *(v1-Paradoxon behoben!)* | Auf Track 1 (`2005–2024`) **$< 15$ abgeschlossene Asset-Episoden** (`S>0→S=0`) **oder** **$> 50\,\%$** des Gesamtgewinns aus **einer einzigen Episode** **oder** **$> 80\,\%$** aus **einem einzigen Asset** (Track 2 zusätzlich: `Top-Episode ≤ 50 %`, Anzahl Episoden nur deskriptiv). | Misst echte Breite statt belohnter 1-Tages-Whipsaws. |
| **6** | **Nachsteuer-Beständigkeit (`AT-KESt 27,5 %`)** | Auf Track 1 (`2005–2024`, Szenario A) verliert der Kandidat **nach AT-KESt (laufend)** über `15+` Jahre **mehr als `1,5 %` p.a. CAGR** gegenüber **steuerstundendem `B0b`** *ohne* mindestens **`20 %` geringeren MaxDD**. | Erzwingt Ehrlichkeit beim Steuerstundungs-Verlust. |
| **7** | **Anti-Lookahead & Datenintegrität** | `test_no_lookahead.py` (`atol=1e-12`), CET/CEST-Alignment-Test oder Venue-Silo-Test schlagen fehl. | Sofortiger Abbruch; alle Backtests ungültig. |
| **8** | **Live-Paper Operations- & Spread-Gate** | Im 60–90-Tage-Paper-Audit liegen reale XETRA-/Venue-Spreads+Fixgebühren dauerhaft **$> 2{,}0\times$** über Szenario A **oder** unerklärter Execution-Drift **$> 0{,}5\,\%$** / technische Ausfälle (`> 2` unbemerkte Stale-Data-Runs). | Schützt vor Bruch zwischen Modell und Realität. |

---

## 6. Vorab fixierte Auswahlregel für den One-Shot-Holdout (`2025+`)

Genau **ein** Kandidat darf `data/audit/v2_holdout_access.jsonl` einmalig entsperren:
1. Streiche alle Kandidaten (`M1`, `M2`, `M3`), die **irgendein** Kill-Kriterium `#1–#7` reißen.
2. Falls **mehrere** bestehen: Wähle den Kandidaten mit dem **höchsten Worst-Neighbor Excess-Sharpe @ Szenario B** (gemittelt über Track 1 und Track 2; Gleichstand `±0,03` → **einfacheres System** gewinnt: `M1` vor `M2` vor `M3`!).
3. Falls **keiner** von `M1/M2/M3` alle 7 Kriterien besteht: **Projekt sauber beenden / bei passivem `B0a` bzw. `B0b` bleiben** — **kein** Holdout-Verbrauch durch Verzweiflungs-Tuning!

---

## Offene Risiken & bewusste Trade-offs

- **Näherung der AT-KESt-Simulation:** Pauschale `0,5 %`-AgE-Schätzungen für `B0a`/`B0b` und kalenderjährliche Verlustsaldierung bilden reale ÖKB-Meldungen nur näherungsweise ab; sie dienen dem fairen Vergleich, nicht der Steuererklärung.
- **Unbekannte `BTC`-Episode-Zahl in Track 2:** Bei nur `7` Jahren (`2018–2024`) sind wenige große `BTC`-Episoden unvermeidbar; deshalb liegt das harte Episoden-Minimum (`≥ 15`) fair auf Track 1 (`20` Jahre) und nicht auf dem kurzen Track 2.
- **Block-Bootstrap bei wenigen Krisen:** Auch `5.000` Resamples können aus `2005–2024` keine neuen Krisentypen erfinden – ein bisher unbekanntes Makro-Regime (z. B. Jahrzehnt-Stagflation) bleibt strukturell ungetestet.
- **Silo-Latenz in Option 2:** Ein festes `2`-Banktage-SEPA-Modell ignoriert Feiertage und Bank-Compliance-Verzögerungen; im Realfall kann ein Transfer `3–5` Tage dauern.
