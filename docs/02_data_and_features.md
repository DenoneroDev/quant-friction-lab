# 02 – Datenstrategie, Schema & Features

> **Grundregel:** Strikte **0 € Datenkosten**. Keine L2/L3-Orderbuch-Fantasien, kein Indikator-Zoo, null Toleranz für Lookahead-Bias.

---

## 1. Datenquellen (0 €) & bewusste Ausgrenzungen

Einzige historische Datenquelle im MVP: **`data.binance.vision`** (offizielle, kostenlose ZIP-Archive, lokal nach Parquet konvertiert unter `data/processed/`). Im späteren Paper-Trading werden die zugehörigen öffentlichen REST-Endpunkte genutzt.

| Bewusst ausgeschlossen | Warum? |
| --- | --- |
| **L2/L3-Orderbuch-Historie** | Mehrjährige, saubere Tick-/Depth-Daten sind nicht kostenlos verfügbar; für `1D`-/`4h`-Swings zudem kaum relevant. |
| **Öffentliche Liquidations-Feeds** | Stark gedrosselt (z. B. Binance-Stream historisch auf ~1 Event/Sekunde pro Symbol) → verzerrtes Abbild echter Kaskaden. |
| **Social-/Sentiment-/On-Chain-Abos** | Verletzen das 0 €-Budget, sind häufig retrospektiv revidiert (Lookahead-Risiko) oder haben unklare Verfügbarkeits-Zeitstempel. |

---

## 2. Zwei-Track-Datenschema (gegen Sample-Size-Kollaps)

Derivate-Daten starten später als Spot-Daten. Würden wir alles blind auf den kürzesten gemeinsamen Zeitraum abschneiden, verlören wir den Bärenmarkt 2018 und die Erholung 2019. Deshalb trennen wir sauber:

| Datensatz | Zeitraum (UTC) | Inhalt | Rolle im Projekt |
| --- | --- | --- | --- |
| **Dataset A (Core Spot-Only)** | **`2018-01-01` – heute** | `BTCUSDT` Spot Klines `1D` (optional `4h`), inkl. `quote_asset_volume`, `number_of_trades`, `taker_buy_quote_asset_volume` | **Haupt-Basis.** Deckt 2018-Crash, 2019, COVID 2020, Bull 2020–21, 2022-Crash, 2023-Chop/Erholung und 2024–2026 ab. |
| **Dataset B (Spot + Derivate-Kontext)** | **`2020-01-01` – heute** | Dataset A + `BTCUSDT` USD-M Perp Klines & 8h-Funding-Rates (00/08/16 UTC; auf Binance ab Sept. 2019 verfügbar, sauber ab 2020) | **Ablations-Test.** Prüft, ob Positionierungs-Signale echten Zusatzwert gegenüber reinem Spot liefern. |
| **Optional (Futures Metrics)** | ca. **`2021-12` – heute** *(Tag 1/3 exakt verifizieren)* | Open Interest, Taker-Buy/Sell-Ratio aus Binance Futures Metrics | **Nur optionaler Zusatztest**, da für Walk-Forward über Zyklen viel zu kurz. Keine Haupt-Abhängigkeit. |

---

## 3. Tabellen-Schema & Timestamp-Konvention

**Goldene Zeitstempel-Regel:** Alle Zeitstempel streng **UTC**. Primärschlüssel ist **`decision_time_utc`** (= Bar-Close = `open_time + bar_duration`).

- Beispiel: Die Daily-Kerze für den `2024-01-01` läuft von `2024-01-01 00:00:00Z` bis `2024-01-02 00:00:00Z`. Ihr `decision_time_utc` ist **`2024-01-02 00:00:00Z`**.
- **Verbindliche Bedeutung einer Zeile:** *„Jeder Wert in dieser Zeile war spätestens zum Zeitpunkt `decision_time_utc` vollständig veröffentlicht und bekannt.“*

| Spalte | Typ | Quelle / Track | Beschreibung |
| --- | --- | --- | --- |
| `decision_time_utc` | `datetime64[ns, UTC]` | alle | Entscheidungszeitpunkt (Bar-Close, Primärschlüssel) |
| `open`, `high`, `low`, `close` | `float64` | Spot (A) | `BTCUSDT` Spot OHLC |
| `volume_base`, `quote_vol` | `float64` | Spot (A) | Volumen in BTC und in USDT |
| `n_trades` | `int64` | Spot (A) | Anzahl Spot-Trades in der Bar |
| `taker_buy_quote_vol` | `float64` | Spot (A) | Aggressives Kaufvolumen in USDT (kostenloser Orderflow-Proxy!) |
| `perp_close` | `float64` | Perp (B) | USD-M Perpetual Close, streng `<= decision_time_utc` |
| `funding_24h_sum` | `float64` | Perp (B) | Summe der letzten 3 abgeschlossenen 8h-Funding-Rates (`available_time <= decision_time_utc`) |
| `oi_value_usd` | `float64` | Optional (B+) | Letzter abgeschlossener Open-Interest-Wert `<= decision_time_utc` |

*(Hinweis: Das `open` von `t+1` für die Fill-Simulation in [04_backtest_and_validation.md](04_backtest_and_validation.md) gehört streng in die Ausführungs-/Label-Tabelle – niemals in den Feature-Vektor von Zeile `t`!)*

---

## 4. Feature-Katalog (10 Kern-Features + 1 optional)

Bei ~3.000 Daily-Bars darf der Feature-Raum nicht explodieren. Jedes Feature braucht eine **ökonomische Hypothese** – kein zufälliges Indikator-Sammeln.

### Gruppe 1 – Trend & Momentum (Spot, Dataset A ab 2018)
| # | Feature | Formel (alle Fenster kausal) | Hypothese | Risiko / Fehlmodus |
| ---: | --- | --- | --- | --- |
| 1 | `ret_log_20d` | $\ln(\text{close}_t / \text{close}_{t-20})$ | Langsames Momentum persistiert durch schrittweise Kapitalzuflüsse & Trendfolger. | Späte Spikes drehen scharf um (Mean-Reversion). |
| 2 | `dist_ema50_atr` | $(\text{close}_t - \text{EMA}_{50}) / \text{ATR}_{20}$ | Volatilitätsnormierter Trendabstand trennt gesunde Trends von Überdehnung. | In langen Bärenmärkten oft dauerhaft negativ/verrauscht. |
| 3 | `trend_ratio_20_100` | $(\text{EMA}_{20} - \text{EMA}_{100}) / \text{close}_t$ | Beschreibt Regime-Struktur (Aufbau vs. Abbau mittelfristiger Trends). | Starke Verzögerung an V-förmigen Wendepunkten. |

### Gruppe 2 – Volatilität & Risiko (Spot, Dataset A ab 2018)
| # | Feature | Formel | Hypothese | Risiko / Fehlmodus |
| ---: | --- | --- | --- | --- |
| 4 | `rv_20` | $\text{std}(r_{\log}, 20) \cdot \sqrt{365}$ | Hohe Volatilität tritt gehäuft in Crashs/Distribution auf (Volatility Clustering). | Auch explosive Bull-Breakouts starten mit steigender Vol. |
| 5 | `vol_ratio_10_60` | $\text{rv}_{10} / \text{rv}_{60}$ | Kurze vs. lange Vol misst Vol-Expansion (Stress) vs. Kompression (Ausbruchsvorbereitung). | Instabil bei extrem niedriger Basis-Volatilität (Division). |
| 6 | `drawdown_90d` | $\text{close}_t / \max(\text{close}_{t-89..t}) - 1$ | Differenzierung zwischen ruhigem Allzeithoch-Trend und beschädigtem Marktregime. | Tiefer Drawdown kann sowohl Crash-Fortsetzung als auch Boden sein. |

### Gruppe 3 – Spot-Volumen & Aggression (Spot gratis aus Klines, Dataset A ab 2018)
| # | Feature | Formel | Hypothese | Risiko / Fehlmodus |
| ---: | --- | --- | --- | --- |
| 7 | `taker_buy_imbalance_5d` | $\text{SMA}_5(\text{taker\_buy\_quote\_vol} / \text{quote\_vol} - 0{,}5)$ | Anhaltende aggressive Käufe stützen Breakout-Qualität. | Strukturbrüche bei Gebührenaktionen (z. B. Binance 0-%-BTC-Promo 2022–23!). |
| 8 | `vol_zscore_20d` | Z-Score von $\ln(\text{quote\_vol})$ über 20d | Ungewöhnliches Volumen markiert Regimewechsel oder Erschöpfung. | Gleiche Promos/Börsen-Migrationen erzeugen Artefakte; *muss* auf 2022–23 geprüft werden. |

### Gruppe 4 – Derivate-Kontext (Dataset B ab 2020 / optional 2022)
| # | Feature | Formel | Hypothese | Risiko / Fehlmodus |
| ---: | --- | --- | --- | --- |
| 9 | `funding_zscore_30d` | Rollender 30d-Z-Score von `funding_24h_sum` | Extrem positives Funding zeigt überfüllte gehebelte Longs (Crowding / Fragilität). | In echten Parabel-Bullenmärkten bleibt Funding wochenlang hoch → verpasste Gewinne. |
| 10 | `perp_spot_basis_7d` | $\text{SMA}_7((\text{perp\_close} - \text{spot\_close}) / \text{spot\_close})$ | Spekulative Prämie vs. Abschlag als Stress-/Gier-Indikator. | Kurze Historie (erst ab 2020); starke Abhängigkeit vom Zinsumfeld/Basis-Arb. |
| 11* | `oi_chg_7d_z` *(optional)* | Rollender 30d-Z-Score der 7d-OI-Änderung | Schneller Leverage-Aufbau ohne Spot-Rückhalt erhöht Rückschlag-Risiko. | Erst ab ~2021-12 verfügbar → nur Ablation, nicht im Kern-Modell. |

> **Wichtiger Daten-Fallstrick (Binance 0-%-Fee-Promo 2022–2023):** Zwischen Juli 2022 und März 2023 lief auf `BTCUSDT` Spot eine Null-Gebühren-Aktion. Das hat das berichtete Volumen und die Taker-Struktur künstlich verzerrt! Features #7 und #8 werden deshalb an Tag 6 explizit visuell gegen diesen Zeitraum geprüft (und im Zweifel mit `vol_zscore` relativ normalisiert oder verworfen).

---

## 5. Verbindliche Anti-Lookahead- & Alignment-Regeln

Lookahead-Bias bedeutet: *Informationen aus der Zukunft sickern unbemerkt in eine heutige Entscheidung ein.* Im Backtest sieht das großartig aus, live bricht alles sofort zusammen.

1. **Keine globalen Normalisierungen:** Niemals `df.mean()` / `StandardScaler().fit(df)` auf dem Gesamtdatensatz. Entweder streng kausales `rolling(window)` oder `fit()` ausschließlich innerhalb des jeweiligen Train-Folds.
2. **Striktes Rückwärts-Alignment (`merge_asof`):**
   ```python
   pd.merge_asof(
       spot.sort_values("decision_time_utc"),
       funding.sort_values("available_time_utc"),
       left_on="decision_time_utc",
       right_on="available_time_utc",
       direction="backward",
   )
   ```
   **Konkretes Beispiel:** Ein Funding-Satz, der um **`08:00 UTC`** abgerechnet wird, darf **niemals** in die Daily-Entscheidung um **`00:00 UTC`** desselben Tages einfließen – er ist erst ab der nächsten Entscheidung (`00:00 UTC` des Folgetages bei `1D`, bzw. `08:00/12:00 UTC` bei `4h`) bekannt.
3. **Verbotene Operationen in `features.py`:** `bfill()`, `interpolate()` über Zukunftswerte, `center=True`, negative Shifts `shift(-k)`. Negative Shifts sind ausschließlich bei der *Zielvariablen (Label)* erlaubt.
4. **Pflicht-Unit-Test (`Truncate-and-Compare`):**
   - Berechne Features einmal auf dem vollen DataFrame `[0..T]`.
   - Berechne Features mehrfach auf abgeschnittenen DataFrames `[0..t]` für mehrere zufällige Zeitpunkte `t`.
   - **Assertion:** Die Feature-Zeile an `t` muss in beiden Läufen identisch sein (`np.allclose(..., atol=1e-12, equal_nan=True)`). Schlägt der Test fehl → sofortiger Abbruch (Kill-Kriterium #6).
5. **Basis-Datenqualitäts-Checks (`fetch_data.py`):**
   - Keine Duplikate auf `decision_time_utc`.
   - Lückenlose Zeitachse (Börsen-Downtimes/Wartungsfenster explizit loggen, nicht still überspringen).
   - Plausibilität: `high >= max(open, close)`, `low <= min(open, close)`, `open/high/low/close > 0`, `volume >= 0`.
