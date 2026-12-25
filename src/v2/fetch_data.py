"""Reproducible Phase-1 data pipeline for Quant Friction Lab v2.

Sources (verified live in Phase 0; zero API keys required):
- Yahoo Finance v8 chart API (raw JSON cached under `data/v2/raw/yahoo/`):
  - Track 1 US proxies: SPY, GLD
  - Track 2 XETRA/EUR products: EUNL.DE, EWG2.SG, VBTC.DE (+ 4GLD.DE crosscheck)
- ECB Data Portal (raw CSV cached under `data/v2/raw/ecb/`):
  - EURUSD reference rate (`EXR/D.USD.EUR.SP00.A`)
  - EONIA (`EON/D.EONIA_TO.RATE`) shifted by -8.5 bps up to 2019-10-01
  - €STR (`EST/B.EU000A2X2A25.WT`) from 2019-10-02 onward
- Binance Vision `BTCUSDT` 1h spot kline ZIPs (`data/v2/raw/binance_1h/`):
  - Normalized ms/µs -> datetime64[ns, UTC]
  - Sampled causally to Europe/Berlin XETRA Open (09:00) & Close (17:35)
    for CET/CEST-exact alignment and pre-ETP VBTC proxy.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from src.v2.config import (
    BINANCE_VISION_BASE,
    DATA_QUALITY_V2_PATH,
    ECB_DATA_BASE,
    GOLD_CROSSCHECK_TICKER,
    HOLDOUT_START_DATE,
    PROMO_END_DATE,
    PROMO_START_DATE,
    RATES_ESTR_PATH,
    RAW_BINANCE_1H_DIR,
    RAW_ECB_DIR,
    RAW_YAHOO_DIR,
    TICKER_MAP_TRACK1,
    TICKER_MAP_TRACK2,
    TRACK1_PANEL_PATH,
    TRACK2_PANEL_PATH,
    VBTC_TER_ANNUAL,
    XETRA_CLOSE_HOUR_MIN,
    XETRA_OPEN_HOUR_MIN,
    XETRA_TZ,
    YAHOO_CHART_BASE,
    ensure_v2_directories,
)

logger = logging.getLogger(__name__)
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; QuantFrictionLabV2/1.0)"}
BERLIN_TZ = ZoneInfo(XETRA_TZ)


def normalize_binance_timestamp_series(values: pd.Series) -> pd.Series:
    """Auto-normalize mixed s (10d) / ms (13d) / µs (16d) epoch timestamps to UTC ns."""
    nums = pd.to_numeric(values, errors="raise").astype("int64")
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    abs_n = nums.abs()

    mask_us = abs_n >= 10**14
    mask_ms = (abs_n >= 10**11) & (abs_n < 10**14)
    mask_s = abs_n < 10**11

    if mask_us.any():
        out.loc[mask_us] = pd.to_datetime(nums.loc[mask_us], unit="us", utc=True).dt.as_unit("ns")
    if mask_ms.any():
        out.loc[mask_ms] = pd.to_datetime(nums.loc[mask_ms], unit="ms", utc=True).dt.as_unit("ns")
    if mask_s.any():
        out.loc[mask_s] = pd.to_datetime(nums.loc[mask_s], unit="s", utc=True).dt.as_unit("ns")
    return out.dt.as_unit("ns")


def xetra_cutoff_timestamps(trade_dates: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Return exact CET/CEST-aware (open_utc, close_utc) for XETRA trade dates."""
    dates = pd.to_datetime(trade_dates).dt.date
    opens: List[pd.Timestamp] = []
    closes: List[pd.Timestamp] = []
    oh, om = XETRA_OPEN_HOUR_MIN
    ch, cm = XETRA_CLOSE_HOUR_MIN
    for d in dates:
        op_loc = datetime(d.year, d.month, d.day, oh, om, tzinfo=BERLIN_TZ)
        cl_loc = datetime(d.year, d.month, d.day, ch, cm, tzinfo=BERLIN_TZ)
        opens.append(pd.Timestamp(op_loc).tz_convert("UTC"))
        closes.append(pd.Timestamp(cl_loc).tz_convert("UTC"))
    return (
        pd.Series(opens, index=trade_dates.index, dtype="datetime64[ns, UTC]"),
        pd.Series(closes, index=trade_dates.index, dtype="datetime64[ns, UTC]"),
    )


def fetch_yahoo_daily(symbol: str, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch full daily OHLC + AdjClose from Yahoo Finance v8 chart API with raw caching."""
    ensure_v2_directories()
    cache_path = RAW_YAHOO_DIR / f"{symbol.replace('.', '_').replace('=', '_')}.json"
    if cache_path.exists() and not force_refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        url = f"{YAHOO_CHART_BASE}/{symbol}?period1=1072915200&period2=1893456000&interval=1d"
        r = requests.get(url, headers=HTTP_HEADERS, timeout=25)
        r.raise_for_status()
        payload = r.json()
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    res = payload["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).as_unit("ns")
    q = res["indicators"]["quote"][0]
    adj_list = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
    adj_close = adj_list if adj_list is not None else q["close"]

    df = pd.DataFrame(
        {
            "bar_ts_utc": ts,
            "open": pd.to_numeric(q["open"], errors="coerce"),
            "high": pd.to_numeric(q["high"], errors="coerce"),
            "low": pd.to_numeric(q["low"], errors="coerce"),
            "close": pd.to_numeric(q["close"], errors="coerce"),
            "adj_close": pd.to_numeric(adj_close, errors="coerce"),
            "volume": pd.to_numeric(q.get("volume"), errors="coerce"),
        }
    )
    df = df.dropna(subset=["close", "adj_close"]).copy()
    df = df[df["close"] > 0].copy()
    df["trade_date"] = df["bar_ts_utc"].dt.tz_convert(BERLIN_TZ).dt.strftime("%Y-%m-%d")
    df = df.sort_values("bar_ts_utc").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    # Preserve total-return ratio on open for leak-free Open-to-Open execution.
    df["open"] = df["open"].where(df["open"].notna() & (df["open"] > 0), df["close"])
    factor = df["adj_close"] / df["close"]
    df["adj_open"] = df["open"] * factor
    return df[["trade_date", "bar_ts_utc", "open", "close", "adj_open", "adj_close", "volume"]]


def fetch_ecb_csv(flow_ref: str, key: str, start_period: str, cache_name: str, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch CSV series from ECB Data Portal with local raw caching."""
    ensure_v2_directories()
    cache_path = RAW_ECB_DIR / f"{cache_name}.csv"
    if cache_path.exists() and not force_refresh:
        text = cache_path.read_text(encoding="utf-8")
    else:
        url = f"{ECB_DATA_BASE}/{flow_ref}/{key}?format=csvdata&startPeriod={start_period}"
        r = requests.get(url, headers=HTTP_HEADERS, timeout=30)
        r.raise_for_status()
        text = r.text
        cache_path.write_text(text, encoding="utf-8")

    raw = pd.read_csv(io.StringIO(text), usecols=["TIME_PERIOD", "OBS_VALUE"])
    raw["trade_date"] = raw["TIME_PERIOD"].astype(str).str.slice(0, 10)
    raw["value"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    return raw.dropna(subset=["value"])[["trade_date", "value"]].sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)


def build_ecb_rates_and_fx(force_refresh: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build seamless EONIA-8.5bp -> €STR daily rates & EURUSD FX reference series."""
    eurusd = fetch_ecb_csv("EXR", "D.USD.EUR.SP00.A", "2004-01-01", "ecb_eurusd", force_refresh=force_refresh)
    eurusd = eurusd.rename(columns={"value": "eurusd"})

    eonia = fetch_ecb_csv("EON", "D.EONIA_TO.RATE", "2004-01-01", "ecb_eonia", force_refresh=force_refresh)
    estr = fetch_ecb_csv("EST", "B.EU000A2X2A25.WT", "2019-10-01", "ecb_estr", force_refresh=force_refresh)

    eonia_pre = eonia[eonia["trade_date"] < "2019-10-02"].copy()
    eonia_pre["rate_annual_pct"] = eonia_pre["value"] - 0.085  # official ECB spread
    eonia_pre["source"] = "EONIA_MINUS_8.5BP"

    estr_cur = estr[estr["trade_date"] >= "2019-10-02"].copy()
    estr_cur["rate_annual_pct"] = estr_cur["value"]
    estr_cur["source"] = "ESTR"

    rates = pd.concat(
        [eonia_pre[["trade_date", "rate_annual_pct", "source"]], estr_cur[["trade_date", "rate_annual_pct", "source"]]],
        ignore_index=True,
    )
    rates = rates.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    rates["rate_daily_simple"] = (rates["rate_annual_pct"] / 100.0) / 252.0
    rates.to_parquet(RATES_ESTR_PATH, index=False)
    return rates, eurusd


def _parse_binance_1h_zip(zip_bytes: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        name = zf.namelist()[0]
        raw = zf.read(name).decode("utf-8")
    first_line = raw.splitlines()[0]
    has_header = first_line.lower().startswith("open_time")
    df = pd.read_csv(
        io.StringIO(raw),
        header=0 if has_header else None,
        usecols=[0, 1, 2, 3, 4, 6],
        names=["open_time_raw", "open", "high", "low", "close", "close_time_raw"],
    )
    df["open_time_utc"] = normalize_binance_timestamp_series(df["open_time_raw"])
    df["close_time_utc"] = normalize_binance_timestamp_series(df["close_time_raw"])
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["open_time_utc", "close_time_utc", "open", "close"]].dropna()


def fetch_binance_1h_btc(start_ym: str = "2017-08", end_ym: Optional[str] = None, force_refresh: bool = False) -> pd.DataFrame:
    """Download & cache monthly BTCUSDT 1h spot kline ZIPs from data.binance.vision."""
    ensure_v2_directories()
    if end_ym is None:
        now = datetime.now(timezone.utc)
        # Last fully closed calendar month
        y, m = (now.year - 1, 12) if now.month == 1 else (now.year, now.month - 1)
        end_ym = f"{y:04d}-{m:02d}"

    months = pd.period_range(start=start_ym, end=end_ym, freq="M")
    frames: List[pd.DataFrame] = []
    for p in months:
        ym = str(p)
        zip_path = RAW_BINANCE_1H_DIR / f"BTCUSDT-1h-{ym}.zip"
        if zip_path.exists() and not force_refresh:
            zbytes = zip_path.read_bytes()
        else:
            url = f"{BINANCE_VISION_BASE}/data/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-{ym}.zip"
            r = requests.get(url, headers=HTTP_HEADERS, timeout=25)
            if r.status_code == 404:
                logger.warning("Binance 1h ZIP missing for %s (404)", ym)
                continue
            r.raise_for_status()
            zbytes = r.content
            zip_path.write_bytes(zbytes)
        frames.append(_parse_binance_1h_zip(zbytes))

    # Also read cached v1 tail only if current month is missing (strictly read-only).
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("open_time_utc").drop_duplicates("open_time_utc", keep="last").reset_index(drop=True)
    return df


def sample_btc_at_xetra_times(btc_1h: pd.DataFrame, trade_dates: pd.Series) -> pd.DataFrame:
    """Sample 24/7 BTC 1h candles causally at CET/CEST-exact XETRA Open & Close.

    - open_utc (09:00 Europe/Berlin): open of the 1h bar starting at open_utc (exact match).
    - close_utc (17:35 Europe/Berlin): close of the LAST completed 1h bar with close_time_utc <= close_utc
      (never peeks into the 17:00-18:00 bar which finishes at 17:59:59!).
    """
    op_utc, cl_utc = xetra_cutoff_timestamps(trade_dates)
    cal = pd.DataFrame(
        {
            "trade_date": trade_dates.to_numpy(),
            "exec_open_time_utc": op_utc.to_numpy(),
            "decision_time_utc": cl_utc.to_numpy(),
        }
    )
    cal["exec_open_time_utc"] = pd.to_datetime(cal["exec_open_time_utc"], utc=True).dt.as_unit("ns")
    cal["decision_time_utc"] = pd.to_datetime(cal["decision_time_utc"], utc=True).dt.as_unit("ns")
    cal = cal.sort_values("decision_time_utc").reset_index(drop=True)

    b_open = btc_1h[["open_time_utc", "open"]].copy()
    b_open["open_time_utc"] = pd.to_datetime(b_open["open_time_utc"], utc=True).dt.as_unit("ns")
    b_open = b_open.sort_values("open_time_utc").rename(columns={"open": "btc_usdt_open"})

    b_close = btc_1h[["close_time_utc", "close"]].copy()
    b_close["close_time_utc"] = pd.to_datetime(b_close["close_time_utc"], utc=True).dt.as_unit("ns")
    b_close = b_close.sort_values("close_time_utc").rename(columns={"close": "btc_usdt_close"})

    m1 = pd.merge_asof(
        cal.sort_values("exec_open_time_utc"),
        b_open,
        left_on="exec_open_time_utc",
        right_on="open_time_utc",
        direction="backward",
        tolerance=pd.Timedelta(hours=2),
    )
    m2 = pd.merge_asof(
        m1.sort_values("decision_time_utc"),
        b_close,
        left_on="decision_time_utc",
        right_on="close_time_utc",
        direction="backward",
        tolerance=pd.Timedelta(hours=2),
    )
    return m2[["trade_date", "exec_open_time_utc", "decision_time_utc", "btc_usdt_open", "btc_usdt_close"]].sort_values("trade_date").reset_index(drop=True)


def detect_large_jumps(df: pd.DataFrame, col: str = "adj_close_eur", threshold: float = 0.25) -> List[Dict[str, Any]]:
    """Detect unadjusted split/data spikes exceeding |r_1d| > threshold."""
    s = df.sort_values("trade_date").copy()
    r = s[col].pct_change().abs()
    bad = s.loc[r > threshold, ["trade_date", col]].copy()
    bad["abs_ret_pct"] = (r.loc[bad.index] * 100.0).round(2)
    return [
        {"trade_date": str(row.trade_date), "price": round(float(getattr(row, col)), 4), "abs_ret_pct": float(row.abs_ret_pct)}
        for row in bad.itertuples(index=False)
    ]


def build_track1_panel(eurusd: pd.DataFrame, force_refresh: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build Track 1 US-proxy panel (SPY + GLD converted to EUR via ECB EURUSD)."""
    raw_frames: Dict[str, pd.DataFrame] = {}
    for asset_id, sym in TICKER_MAP_TRACK1.items():
        raw_frames[asset_id] = fetch_yahoo_daily(sym, force_refresh=force_refresh)

    # Common trading date intersection (post GLD launch 2004-11-18).
    dates = sorted(set(raw_frames["EQ_WORLD"]["trade_date"]).intersection(set(raw_frames["GOLD"]["trade_date"])))
    cal = pd.DataFrame({"trade_date": dates})
    cal = pd.merge_asof(
        cal.sort_values("trade_date").assign(_dt=lambda x: pd.to_datetime(x["trade_date"])),
        eurusd.sort_values("trade_date").assign(_dt=lambda x: pd.to_datetime(x["trade_date"]))[["_dt", "eurusd"]],
        on="_dt",
        direction="backward",
    ).drop(columns=["_dt"])

    rows: List[pd.DataFrame] = []
    jumps: Dict[str, List[Dict[str, Any]]] = {}
    for asset_id, sym in TICKER_MAP_TRACK1.items():
        df_a = cal.merge(raw_frames[asset_id], on="trade_date", how="left")
        op_utc, cl_utc = xetra_cutoff_timestamps(df_a["trade_date"])
        part = pd.DataFrame(
            {
                "trade_date": df_a["trade_date"],
                "asset_id": asset_id,
                "source_ticker": sym,
                "decision_time_utc": cl_utc,
                "exec_open_time_utc": op_utc,
                "open_eur": df_a["open"] / df_a["eurusd"],
                "close_eur": df_a["close"] / df_a["eurusd"],
                "adj_open_eur": df_a["adj_open"] / df_a["eurusd"],
                "adj_close_eur": df_a["adj_close"] / df_a["eurusd"],
                "fx_eurusd": df_a["eurusd"],
                "is_tradable": df_a["close"].notna(),
                "is_stale_price": df_a["close"].isna(),
                "is_proxy": True,
                "data_source": "yahoo_v8+ecb_eurusd",
            }
        )
        jumps[asset_id] = detect_large_jumps(part, col="adj_close_eur", threshold=0.25)
        rows.append(part)

    panel = pd.concat(rows, ignore_index=True).sort_values(["trade_date", "asset_id"]).reset_index(drop=True)
    panel.to_parquet(TRACK1_PANEL_PATH, index=False)
    info = {
        "rows": int(len(panel)),
        "dates": int(len(dates)),
        "start_date": dates[0],
        "end_date": dates[-1],
        "jumps_gt_25pct": jumps,
    }
    return panel, info


def build_track2_panel(eurusd: pd.DataFrame, force_refresh: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build Track 2 EUR-product panel on XETRA calendar (EUNL.DE + EWG2.SG + VBTC.DE/proxy)."""
    eunl = fetch_yahoo_daily(TICKER_MAP_TRACK2["EQ_WORLD"], force_refresh=force_refresh)
    ewg2 = fetch_yahoo_daily(TICKER_MAP_TRACK2["GOLD"], force_refresh=force_refresh)
    vbtc = fetch_yahoo_daily(TICKER_MAP_TRACK2["BTC"], force_refresh=force_refresh)
    xetra_gold = fetch_yahoo_daily(GOLD_CROSSCHECK_TICKER, force_refresh=force_refresh)
    btc_1h = fetch_binance_1h_btc(start_ym="2017-08", force_refresh=force_refresh)

    # Master XETRA trading calendar driven by EUNL.DE from 2017-10-09 onward (EWG2.SG launch).
    start_cal = max(eunl["trade_date"].min(), ewg2["trade_date"].min(), "2017-10-09")
    cal_dates = sorted(eunl.loc[eunl["trade_date"] >= start_cal, "trade_date"].tolist())
    cal = pd.DataFrame({"trade_date": cal_dates})
    op_utc, cl_utc = xetra_cutoff_timestamps(cal["trade_date"])
    cal["exec_open_time_utc"] = op_utc
    cal["decision_time_utc"] = cl_utc

    cal = pd.merge_asof(
        cal.sort_values("trade_date").assign(_dt=lambda x: pd.to_datetime(x["trade_date"])),
        eurusd.sort_values("trade_date").assign(_dt=lambda x: pd.to_datetime(x["trade_date"]))[["_dt", "eurusd"]],
        on="_dt",
        direction="backward",
    ).drop(columns=["_dt"])

    btc_xetra = sample_btc_at_xetra_times(btc_1h, cal["trade_date"])
    cal = cal.merge(btc_xetra[["trade_date", "btc_usdt_open", "btc_usdt_close"]], on="trade_date", how="left")
    cal["btc_spot_open_eur"] = cal["btc_usdt_open"] / cal["eurusd"]
    cal["btc_spot_close_eur"] = cal["btc_usdt_close"] / cal["eurusd"]

    # Build BTC combined series: real VBTC.DE from 2020-11-19 onward;
    # pre-launch ratio-anchored Binance 1h EUR proxy minus 1.00%/252 TER drag.
    vbtc_m = cal[["trade_date", "btc_spot_open_eur", "btc_spot_close_eur"]].merge(
        vbtc[["trade_date", "open", "close", "adj_open", "adj_close"]], on="trade_date", how="left"
    )
    first_vbtc_date = vbtc["trade_date"].min()
    anchor_row = vbtc_m[vbtc_m["trade_date"] == first_vbtc_date].iloc[0]
    ratio = float(anchor_row["adj_close"] / anchor_row["btc_spot_close_eur"])
    vbtc_idx = vbtc_m.index[vbtc_m["trade_date"] == first_vbtc_date][0]

    # Cumulative daily TER drag backward from anchor (so pre-ETP proxy reflects 1.00% p.a. cost).
    daily_ter = VBTC_TER_ANNUAL / 252.0
    btc_open = vbtc_m["adj_open"].copy()
    btc_close = vbtc_m["adj_close"].copy()
    is_proxy_btc = pd.Series(False, index=vbtc_m.index)
    is_tradable_btc = vbtc_m["close"].notna().copy()
    is_stale_btc = pd.Series(False, index=vbtc_m.index)

    for i in range(len(vbtc_m)):
        d = vbtc_m.loc[i, "trade_date"]
        if d < first_vbtc_date:
            days_before = max(0, int(vbtc_idx - i))
            # Slightly higher price earlier = TER drag lowers price moving forward in time.
            drag_factor = (1.0 + daily_ter) ** days_before
            sp_o = vbtc_m.loc[i, "btc_spot_open_eur"]
            sp_c = vbtc_m.loc[i, "btc_spot_close_eur"]
            if np.isfinite(sp_c):
                btc_close.iloc[i] = sp_c * ratio * drag_factor
                btc_open.iloc[i] = (sp_o if np.isfinite(sp_o) else sp_c) * ratio * drag_factor
                is_proxy_btc.iloc[i] = True
                is_tradable_btc.iloc[i] = True
            else:
                is_stale_btc.iloc[i] = True
                is_tradable_btc.iloc[i] = False
        else:
            if pd.isna(btc_close.iloc[i]):
                is_stale_btc.iloc[i] = True
                is_tradable_btc.iloc[i] = False

    # Forward-fill stale missing bars strictly backward-looking (marked is_stale_price=True).
    btc_close = btc_close.ffill()
    btc_open = btc_open.where(btc_open.notna(), btc_close)

    # Helper to align XETRA ticker cleanly onto cal.
    def _align_xetra(raw_df: pd.DataFrame, asset_id: str, sym: str, ter_ann: float) -> pd.DataFrame:
        m = cal[["trade_date", "decision_time_utc", "exec_open_time_utc", "eurusd"]].merge(
            raw_df[["trade_date", "open", "close", "adj_open", "adj_close"]], on="trade_date", how="left"
        )
        tradable = m["close"].notna()
        stale = ~tradable
        adj_c = m["adj_close"].ffill()
        adj_o = m["adj_open"].where(m["adj_open"].notna(), adj_c)
        raw_c = m["close"].ffill()
        raw_o = m["open"].where(m["open"].notna(), raw_c)
        return pd.DataFrame(
            {
                "trade_date": m["trade_date"],
                "asset_id": asset_id,
                "source_ticker": sym,
                "venue": "XETRA",
                "decision_time_utc": m["decision_time_utc"],
                "exec_open_time_utc": m["exec_open_time_utc"],
                "open_eur": raw_o,
                "close_eur": raw_c,
                "adj_open_eur": adj_o,
                "adj_close_eur": adj_c,
                "btc_spot_open_eur": np.nan,
                "btc_spot_close_eur": np.nan,
                "fx_eurusd": m["eurusd"],
                "is_tradable": tradable,
                "is_stale_price": stale,
                "is_proxy": False,
                "ter_annual": ter_ann,
                "data_source": "yahoo_v8_xetra",
            }
        )

    p_eq = _align_xetra(eunl, "EQ_WORLD", TICKER_MAP_TRACK2["EQ_WORLD"], 0.0020)
    p_gold = _align_xetra(ewg2, "GOLD", TICKER_MAP_TRACK2["GOLD"], 0.0000)
    p_btc = pd.DataFrame(
        {
            "trade_date": cal["trade_date"],
            "asset_id": "BTC",
            "source_ticker": np.where(is_proxy_btc, "BINANCE_1H_PROXY->VBTC.DE", TICKER_MAP_TRACK2["BTC"]),
            "venue": "XETRA",
            "decision_time_utc": cal["decision_time_utc"],
            "exec_open_time_utc": cal["exec_open_time_utc"],
            "open_eur": btc_open,
            "close_eur": btc_close,
            "adj_open_eur": btc_open,
            "adj_close_eur": btc_close,
            "btc_spot_open_eur": cal["btc_spot_open_eur"].ffill(),
            "btc_spot_close_eur": cal["btc_spot_close_eur"].ffill(),
            "fx_eurusd": cal["eurusd"],
            "is_tradable": is_tradable_btc,
            "is_stale_price": is_stale_btc,
            "is_proxy": is_proxy_btc,
            "ter_annual": VBTC_TER_ANNUAL,
            "data_source": np.where(is_proxy_btc, "binance_1h+ecb_eurusd_ter_adj", "yahoo_v8_xetra"),
        }
    )

    panel = pd.concat([p_eq, p_gold, p_btc], ignore_index=True).sort_values(["trade_date", "asset_id"]).reset_index(drop=True)
    panel["promo_flag"] = (panel["trade_date"] >= PROMO_START_DATE) & (panel["trade_date"] <= PROMO_END_DATE)
    panel.to_parquet(TRACK2_PANEL_PATH, index=False)

    # Gold crosscheck: EWG2.SG vs 4GLD.DE daily return correlation.
    gc = ewg2[["trade_date", "adj_close"]].rename(columns={"adj_close": "ewg2"}).merge(
        xetra_gold[["trade_date", "adj_close"]].rename(columns={"adj_close": "x4gld"}), on="trade_date", how="inner"
    ).sort_values("trade_date")
    gc_corr = float(gc["ewg2"].pct_change().corr(gc["x4gld"].pct_change()))

    # CET/CEST verification samples (last trading day of March & October 2024).
    cet_sample = cal[cal["trade_date"].isin(["2024-03-28", "2024-04-02", "2024-10-25", "2024-10-28"])][
        ["trade_date", "exec_open_time_utc", "decision_time_utc"]
    ].copy()
    cet_samples = [
        {
            "trade_date": str(r.trade_date),
            "open_utc": pd.Timestamp(r.exec_open_time_utc).isoformat(),
            "close_utc": pd.Timestamp(r.decision_time_utc).isoformat(),
        }
        for r in cet_sample.itertuples(index=False)
    ]

    info = {
        "rows": int(len(panel)),
        "dates": int(len(cal_dates)),
        "start_date": cal_dates[0],
        "end_date": cal_dates[-1],
        "vbtc_first_real_date": first_vbtc_date,
        "btc_proxy_rows": int(is_proxy_btc.sum()),
        "gold_stale_rows": int(p_gold["is_stale_price"].sum()),
        "btc_stale_rows": int(p_btc["is_stale_price"].sum()),
        "ewg2_vs_4gld_ret_corr": round(gc_corr, 6),
        "cet_cest_samples": cet_samples,
        "jumps_gt_25pct": {
            "EQ_WORLD": detect_large_jumps(p_eq, "adj_close_eur", 0.25),
            "GOLD": detect_large_jumps(p_gold, "adj_close_eur", 0.25),
            "BTC": detect_large_jumps(p_btc, "adj_close_eur", 0.25),
        },
        "anchor_switch_check": {
            "first_vbtc_date": first_vbtc_date,
            "proxy_ratio_at_anchor": round(ratio, 8),
        },
    }
    return panel, info


def build_all_v2_datasets(force_refresh: bool = False) -> Dict[str, Any]:
    ensure_v2_directories()
    rates, eurusd = build_ecb_rates_and_fx(force_refresh=force_refresh)
    _, t1_info = build_track1_panel(eurusd, force_refresh=force_refresh)
    _, t2_info = build_track2_panel(eurusd, force_refresh=force_refresh)
    dq = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rates_estr": {
            "rows": int(len(rates)),
            "start_date": rates["trade_date"].min(),
            "end_date": rates["trade_date"].max(),
            "first_estr_date": rates.loc[rates["source"] == "ESTR", "trade_date"].min(),
        },
        "eurusd": {
            "rows": int(len(eurusd)),
            "start_date": eurusd["trade_date"].min(),
            "end_date": eurusd["trade_date"].max(),
        },
        "track1_us_proxy": t1_info,
        "track2_eur": t2_info,
    }
    DATA_QUALITY_V2_PATH.write_text(json.dumps(dq, indent=2), encoding="utf-8")
    return dq


def load_rates_estr(dev_only: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(RATES_ESTR_PATH)
    if dev_only:
        df = df[df["trade_date"] < HOLDOUT_START_DATE].copy()
    return df.sort_values("trade_date").reset_index(drop=True)


def load_track1_panel(dev_only: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(TRACK1_PANEL_PATH)
    if dev_only:
        df = df[df["trade_date"] < HOLDOUT_START_DATE].copy()
    return df.sort_values(["trade_date", "asset_id"]).reset_index(drop=True)


def load_track2_panel(dev_only: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(TRACK2_PANEL_PATH)
    if dev_only:
        df = df[df["trade_date"] < HOLDOUT_START_DATE].copy()
    return df.sort_values(["trade_date", "asset_id"]).reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    report = build_all_v2_datasets()
    print(json.dumps(report, indent=2))
