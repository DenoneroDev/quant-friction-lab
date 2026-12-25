# 05 – Roadmap, Live-Paper-Betrieb, Tests & Go/No-Go (BTCJumper v2)

> **Grundsatz:** Zuerst Fakten (Phase 0), dann ein **kleiner, wasserfester, getesteter Core** (`src/v2/`), danach die Entscheidung anhand harter Kill-Kriterien. **Kein Dashboard-Bau und keine UI-Verschwendung, bevor der Core die Prüfung übersteht.**

**Dokumenten-Status:** Verbindliche Umsetzungs-Roadmap (Entwurf vor Phase-0-Faktenprüfung). Bestehende v1-Dateien (`docs/`, `src/`, `data/audit/holdout_access.jsonl`) bleiben unangetastet.

---

## 1. Zielarchitektur (strikte Entkopplung, v1-Isolation)

```text
BTCJumper/
├── docs/                           # v1 — UNVERÄNDERT
├── docs/v2/                        # v2 — diese 5 verbindlichen Spezifikationsdokumente
├── data/
│   ├── audit/
│   │   └── v2_holdout_access.jsonl # Append-only One-Shot-Log (v2, getrennt von v1!)
│   └── v2/
│       ├── raw/                    # Einmalig gecachte Rohdaten (CSV/ZIP/JSON)
│       ├── processed/              # panel_track1_us_proxy.parquet, panel_track2_eur.parquet, rates_eur_estr.parquet
│       ├── reports/                # Entwicklungs-, OAT-, AT-KESt- & Holdout-Artefakte
│       └── paper/                  # state_v2.db (SQLite, atomar, keine API-Keys)
├── src/v2/                         # Headless Core (0 % UI-Logik, voll testbar)
│   ├── config.py                   # Universum, Parameter, Kosten A/B, Pfade, Cutoff
│   ├── fetch_data.py               # Track 1/2 Loader, ms/µs-Norm, CET/CEST, EZB €STR
│   ├── signals.py                  # K=3 SMA-Hysterese, 1/K-Ensemble, einmaliges Vol-Scaling
│   ├── backtest.py                 # EUR-Engine, Option 1 Pool / Option 2 Silos, AT-KESt-Ledger
│   ├── validation.py               # Regimes, OAT-Plateau, Block-Bootstrap, HoldoutVault v2
│   ├── audit.py                    # 8 harte Kill-Kriterien & Holdout-Auswahlregel
│   └── paper_run.py                # Read-Only Daily-Runner (SQLite, Spread-Log, CSV-Export)
├── tests/v2/                       # Pflicht-Testsuite pro Phase
└── ui/v2/                          # OPTIONAL: schlankes Read-Only-Overwatch (erst NACH Phase 3/4!)
```

---

## 2. Phasenplan: Phase 0 bis Phase 6

| Phase | Inhalt & Deliverable | Exit-Gate (hart!) |
| --- | --- | --- |
| **Phase 0 — Reality-Spike** *(abgeschlossen)* | Ticker/ISINs (`EUNL.DE`, `EWG2.SG`, `VBTC.DE`), TERs, ÖKB-Meldefonds, Flatex AT `8/12/22 €` + getrennter Krypto-Topf, IBKR `0,05 % / min 1,25 €`, Kraken Pro `0,80 % / 0,60 %`, Yahoo v8 + ECB + Binance `1h` live geprüft. | **Erfüllt** *(schriftliche Depot-Bestätigung vor Echtgeld weiter Pflicht)*. |
| **Phase 1 — Setup & Datenpipeline** | `src/v2/config.py`, `src/v2/fetch_data.py`; einmaliges Caching von Track 1 (`2005–2024`), Track 2 (`2018+`) und `€STR`. `data_quality_v2.json` erzeugen. | Alle Phase-1-Tests grün; `0` ungeklärte `>25%`-Split-Sprünge; CET/CEST-Wechsel exakt. |
| **Phase 2 — Signal- & Multi-Asset-Backtest-Core** | `src/v2/signals.py`, `src/v2/backtest.py` (inkl. Option-1-Cash-Pool, Option-2-Venue-Silos, Fixfee+var+Spread+FX, `floor()`-Lots, `min_order_eur`, AT-KESt-Durchschnittspreis-Ledger). | Alle Phase-2-Tests grün (inkl. exakter Handrechnung & `atol=1e-12` Truncate-and-Compare). |
| **Phase 3 — Pre-Registrierter Entwicklungs-Run** | `src/v2/validation.py`, `src/v2/audit.py`. Ausführen aller **7** vorab definierten Strategien (`B0a`, `B0b`, `B1`, `v1-R2`, `M1`, `M2`, `M3`) auf Track 1 & Track 2 (`< 2025-01-01`), OAT-Sensitivität, Block-Bootstrap, Stress-Tail-Korrelation, AT-KESt-Vergleich & Kill-Audit `#1–#7`. | **Maximal 1 Kandidat** überlebt gemäß Abschnitt 6 von Doc 04. *(Wenn keiner überlebt: sauberer Projekt-Stopp → passives `B0a`/`B0b`!)* |
| **Phase 4 — One-Shot-Holdout (`2025+`)** | Genau **einmalige** Ausführung des ausgewählten Finalisten gegen `2025-01-01` – heute über `HoldoutVault` (`UNLOCK V2 HOLDOUT ONCE`, Log in `data/audit/v2_holdout_access.jsonl`). **Keine Nachbesserung danach!** | Ehrliche Bewertung (kein Totalverlust, konsistent mit Szenario-A/B-Erwartung). *Erst bei Bestehen folgt UI/Paper!* |
| **Phase 5 — Operations-, Daten- & Spread-Paper-Audit (`60–90` Tage)** | Täglicher Read-Only-Betrieb von `src/v2/paper_run.py` (SQLite `state_v2.db`, Live-Bid/Ask-Snapshots um `09:00` / `17:35 Europe/Berlin`, Steuer- & Order-CSV-Export). Optional minimales Read-Only-Dashboard (`ui/v2/`). | **Rein technisches Audit (kein Performance-Gate!):** `≥ 60` fehlerfreie Handelstage, Kill-Kriterium `#8` = `PASS`. |
| **Phase 6 — Go/No-Go-Tor vor erstem Echtgeld** | Manuelle Überprüfung aller Checklistenpunkte unten. Falls `GO`: Start mit **kleinem Testkapital (`500–1.000 €` — bei `min_order_eur = 1.000 €` nur `1` Position bzw. `2.500–3.000 €` realistisch!)**, manuelle Orderaufgabe, Re-Check nach **90 Tagen**. | Explizite schriftliche Freigabe durch den Nutzer. |

> **Ehrliche Einordnung des 60–90-Tage-Paper-Audits:**
> Ein langsames `20/60/120T`-Multi-Asset-Ensemble führt in 60–90 Tagen typischerweise nur **`0–6` Teil-Rebalancings** aus. Das besitzt **null statistische Aussagekraft** über Sharpe, Drawdown oder Edge! Phase 5 prüft ausschließlich: **(a) Daten-Stabilität & CET/CEST-Timing, (b) echte Live-Spreads & Fixgebühren vs. Szenario A, (c) korrekte Stückzahl-/Band-/Steuer-Logik und (d) reibungslose Alarmierung.**
> **Kein Limit-Fill-Audit:** Ohne kontinuierliches Live-Orderbuch-/Quote-Tape wird bewusst **kein** Limit-Order-Fill-Audit simuliert.

---

## 3. Pflicht-Tests je Phase (`tests/v2/`)

| Phase | Testdatei | Was zwingend bewiesen wird |
| --- | --- | --- |
| **1** | `test_v2_data_alignment.py` | `ms`/`µs`-Timestamp-Normalisierung; CET/CEST-Wechsel (`16:35 UTC` ↔ `15:35 UTC`); geschlossene XETRA-Tage haben `is_tradable=False` und fließen nicht in `rv_20` ein; Proxy-Grenzcheck (`EONIA-8.5bp → €STR`, `BTC`-Proxy → ETP); Jump-Check erkennt injizierten `10×`-Split-Fehler. |
| **2** | `test_v2_no_lookahead.py` | **Truncate-and-Compare (`atol=1e-12`)** über **alle 3 Assets** gleichzeitig für `S_{i,t}`, `rv_{i,t}` und Zielgewichte `w^{\text{target}}_{i,t}` (inkl. Gegenprobe mit injiziertem `shift(-1)`-Leak!). |
| **2** | `test_v2_backtest_accounting.py` | Exakte **Handrechnung in `EUR`** inkl. Flatex-Fixgebühr (`8,00 €`) + variabler Fee + Spread + FX + `floor()`-Lot-Rounding + `min_order_eur` + `force_zero_exit`; **Option-2-Silo-Beweis** (`BTC`-Verkauf erhöht nicht `C_tradfi`!); `B1` reproduziert `€STR`; **no-close-fill** Invariante. |
| **2** | `test_v2_at_tax_ledger.py` | **Gleitender-Durchschnittspreis-Test** (Kauf 10 @ 100 €, Kauf 10 @ 140 € → Basis `120 €` + anteilige Gebühr, **nicht** FIFO `100 €`!); getrennte Steuertöpfe in Option 2; Verlustausgleich nur innerhalb des Kalenderjahrs; Steuerstundungs-Unterschied ggü. `B0a`. |
| **3** | `test_v2_validation_and_audit.py` | `HoldoutVault` sperrt `< 2025` sauber ab, erzwingt Bestätigungsphrase, erlaubt exakt `1` Lauf und protokolliert append-only in `tmp_path` (**niemals** das echte Log!); alle 8 Kill-Kriterien (PASS & KILL Pfade) inkl. Episoden-Zählung (`S>0→S=0` ≠ `1/3`-Aufstockung!); `sigma_target` fließt nicht in OAT-Plateau-Score ein. |
| **5** | `test_v2_paper_ops.py` | SQLite-Atomarität; `Stale-Data-Abort` blockiert Orders bei veralteter Bar; Kill-Switch zwingt Flat-Signal & sperrt neue Einträge; Kill `#8` schlägt bei `> 2×` Spread korrekt an; CSV-Steuerexport enthält alle Felder für E1kv/Broker-Abgleich. |

---

## 4. Operatives Daily-Runbook (ruhiger Betrieb, ohne VPS)

- **Zeitplan (`cron` / macOS `launchd` in `Europe/Berlin`):**
  1. **`18:05 Europe/Berlin`** (Mo–Fr, nach XETRA-Schlussauktion `17:35`): `paper_run.py --mode signal` — Daten aktualisieren, Gesundheit prüfen, Signal & geplante Orders für den nächsten Morgen loggen.
  2. **`09:05 Europe/Berlin`** (Mo–Fr, kurz nach XETRA-Eröffnung `09:00`): `paper_run.py --mode snapshot` — Live-Bid/Ask-Snapshot abrufen, Spread gegen Szenario A messen (Kill `#8`), simulierte Paper-Order verbuchen.
- **Automatischer `Stale-Data-Abort`:** Wenn der neueste Kurs eines handelbaren Assets älter als der letzte reguläre XETRA-Tag ist oder die API-Abfrage einen Timeout liefert → **keine** Signaländerung, Status `DATA_ERROR`, klare Warnmeldung im Log.
- **Manuelle Kill-Switches (sofortiges Eingreifen):**
  - *Spreads/Gebühren:* reale Kosten `> 2×` Szenario A an `≥ 5` Handelstagen → **STOPP**.
  - *Portfolio-Drawdown:* Live-/Paper-MaxDD durchbricht das `1,25×`-fache des Track-2-Erwartungs-MaxDD → **PAUSE & Review** (nicht blind nachschrauben!).
  - *Daten-/Steuer-Diskrepanz:* Ungeklärte Differenz `> 0,5 %` zwischen System-Depot und Broker-Auszug → **STOPP & Abgleich**.
  - *Emittenten-/Produkt-Ereignis:* Delisting, Änderung der Besicherung, geänderter ÖKB-/KESt-Status → **sofort manuell prüfen**.
- **Steuer- & Audit-Export:** Monatlicher CSV-Export aller virtuellen/realen Transaktionen (`Datum`, `ISIN`, `Stück`, `Kurs EUR`, `Fixgebühr`, `gleitender Einstand`, `realisierter Gewinn/Verlust`, `Steuertopf`).

---

## 5. Explizites Go/No-Go-Tor vor erstem Echtgeld (Phase 6)

Alle 6 Punkte müssen **vor** dem ersten echten Euro schriftlich mit `JA` beantwortet sein:

1. Hat genau **ein** Finalist alle Kill-Kriterien `#1–#7` in Phase 3 **und** den One-Shot-Holdout `2025+` (Phase 4) ohne nachträgliches Tuning überlebt?
2. Sind **alle `[PHASE-0 VERIFIZIEREN]`-Punkte** (ISIN, TER, ÖKB-Meldefonds, `GOLD`-ETC- & `BTC`-ETP-KESt-Status, echte 2026-Broker-Fixgebühren) live beim Broker verifiziert?
3. Lief das **60–90-Tage-Paper-Audit** stabil mit Kill `#8 = PASS`?
4. Rechtfertigt der erwartete Euro-Mehrwert nach **Fixgebühren und AT-KESt** den laufenden Aufwand bei dem geplanten Kapital (`10.000 €` vs. `25k–50k €`) — **oder** ist ein passiver Welt-ETF-Sparplan rational überlegen?
5. Ist klar dokumentiert, **woher** der Verlustpuffer stammt (nur frei verfügbares Kapital, `max. Testbetrag` anfangs `1.000–3.000 €` wegen `min_order_eur`, **90-Tage-Re-Check**)?
6. **Kein blindes Automatisieren:** Im ersten Echtgeld-Quartal werden Orders bewusst **manuell** beim Broker aufgegeben (Null API-Key-Risiko, volle Endkontrolle).

---

## Offene Risiken & bewusste Trade-offs

- **Kein echtes Automatisierungs-Ziel im MVP:** Manuelle Orderaufgabe beim steuereinfachen Broker kostet ~2 Minuten pro Signalwechsel — bewusst akzeptiert zugunsten von `0` API-Key-Hacks, `0` Fehlorder-Bugs und voller AT-Steuereinfachheit.
- **Rechnerische Spannung zwischen Testbetrag und `min_order_eur`:** Ein vorsichtiger Echtgeld-Start mit `500–1.000 €` kollidiert mit `min_order_eur = 1.000 €` bei `3` Assets; in der Praxis bedeutet ein erster Echtgeld-Test mit `Option 1` entweder nur `1` Kern-Asset oder mindestens `~2.500–3.000 €` für teilbare Positionen (Fixfee-Anteil beachten!).
- **Erhöhte Wahrscheinlichkeit eines ehrlichen `NO-GO` in Phase 3:** Bei strengen 8 Kill-Kriterien (insb. `#3` ggü. `B0b` Vol-Matched und `#6` ggü. steuerstundendem Buy & Hold) ist ein Scheitern aller aktiven Kandidaten realistisch – das ist **kein Projektfehler**, sondern ein gespartes Risiko.
- **Dünne Datenbasis des Paper-Audits:** Ein `60–90`-Tage-Lauf kann nur die Technik prüfen, niemals den zukünftigen Markt-Edge garantieren.
