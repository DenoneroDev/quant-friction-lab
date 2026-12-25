"""Reproducible historical and incremental market data pipeline for Quant Friction Lab.

Sources (0 EUR, read-only public endpoints):
- Historical archives: https://data.binance.vision
  - Spot klines (1d, 4h): 2018-01-01 .. latest completed month/day
  - USD-M Perpetual klines (1d): 2020-01-01 .. latest completed month/day
  - USD-M Perpetual 8h funding rates: 2020-01-01 .. latest completed month
- Tail sync (recent incomplete month / days not yet archived on Vision):
  - Spot REST: GET https://api.binance.com/api/v3/klines
  - Perp REST: GET https://fapi.binance.com/fapi/v1/klines
  - Funding REST: GET https://fapi.binance.com/fapi/v1/fundingRate

Critical Binance Vision safeguard:
- Spot kline ZIPs use 13-digit millisecond timestamps through 2024-12-31 and
  16-digit microsecond timestamps starting 2025-01-01.
- `normalize_binance_timestamps()` normalizes mixed ms/us/s series strictly to
  `datetime64[ns, UTC]`.
- Causal alignment (`merge_asof(..., direction="backward")`) guarantees that
  every feature row at `decision_time_utc` only sees values strictly available
  at or before `decision_time_utc`.
"""

from __future__ import annotations

import calendar
import io
import json
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import (
    BINANCE_FAPI_REST_BASE,
    BINANCE_SPOT_REST_BASE,
    BINANCE_VISION_BASE,
    DATA_QUALITY_PATH,
    DATASET_A_START,
    DATASET_B_START,
    FUNDING_8H_PATH,
    MERGED_1D_PATH,
    PERP_1D_PATH,
    RAW_DIR,
    SPOT_1D_PATH,
    SPOT_4H_PATH,
    SYMBOL,
    ensure_directories,
)

logger = logging.getLogger(__name__)

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume_base",
    "close_time",
    "quote_vol",
    "n_trades",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]

INTERVAL_TO_TIMEDELTA: Dict[str, pd.Timedelta] = {
    "1d": pd.Timedelta(days=1),
    "4h": pd.Timedelta(hours=4),
}


def _make_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "QuantFrictionLab/1.0 (local research)"})
    return session


def normalize_binance_timestamps(values: pd.Series | Iterable[Any]) -> pd.Series:
    """Normalize Binance epoch timestamps (mixed s / ms / us) to datetime64[ns, UTC].

    - >= 10**14 -> microseconds (`us`, used by Binance Vision Spot from 2025-01-01)
    - >= 10**11 -> milliseconds (`ms`, used by Spot through 2024 and Futures/REST)
    - otherwise -> seconds (`s`)
    """
    raw = pd.Series(values).reset_index(drop=True)
    numeric = pd.to_numeric(raw, errors="coerce")
    if numeric.isna().any():
        bad = raw[numeric.isna()].head(5).tolist()
        raise ValueError(f"Unparseable epoch timestamps encountered: {bad}")

    arr = numeric.to_numpy(dtype=np.int64)
    # Convert everything into integer nanoseconds explicitly per element.
    ns = np.empty_like(arr, dtype=np.int64)
    us_mask = arr >= 10**14
    ms_mask = (~us_mask) & (arr >= 10**11)
    s_mask = ~(us_mask | ms_mask)

    ns[us_mask] = arr[us_mask] * 1_000
    ns[ms_mask] = arr[ms_mask] * 1_000_000
    ns[s_mask] = arr[s_mask] * 1_000_000_000

    dt = pd.to_datetime(ns, unit="ns", utc=True).as_unit("ns")
    return pd.Series(dt, name=getattr(values, "name", None))


def _has_csv_header(first_line: str) -> bool:
    first_token = first_line.split(",", 1)[0].strip().strip('"').strip("'")
    if not first_token:
        return True
    try:
        float(first_token)
        return False
    except ValueError:
        return True


def parse_kline_csv_bytes(raw_bytes: bytes, interval: str) -> pd.DataFrame:
    """Parse Binance Spot or USD-M Futures kline CSV bytes (headerless or headered)."""
    if interval not in INTERVAL_TO_TIMEDELTA:
        raise ValueError(f"Unsupported interval: {interval}")

    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        return pd.DataFrame()

    first_line = text.splitlines()[0]
    header = 0 if _has_csv_header(first_line) else None
    df = pd.read_csv(io.StringIO(text), header=header, dtype=str)
    if df.shape[1] < 11:
        raise ValueError(f"Expected >= 11 kline columns, got {df.shape[1]}")

    df = df.iloc[:, :12].copy()
    if df.shape[1] == 11:
        df["ignore"] = "0"
    df.columns = KLINE_COLUMNS

    bar_delta = INTERVAL_TO_TIMEDELTA[interval]
    open_time_utc = normalize_binance_timestamps(df["open_time"])
    close_time_utc = normalize_binance_timestamps(df["close_time"])
    decision_time_utc = (open_time_utc + bar_delta).dt.as_unit("ns")

    out = pd.DataFrame(
        {
            "open_time_utc": open_time_utc,
            "close_time_utc": close_time_utc,
            "decision_time_utc": decision_time_utc,
            "open": pd.to_numeric(df["open"], errors="coerce").astype("float64"),
            "high": pd.to_numeric(df["high"], errors="coerce").astype("float64"),
            "low": pd.to_numeric(df["low"], errors="coerce").astype("float64"),
            "close": pd.to_numeric(df["close"], errors="coerce").astype("float64"),
            "volume_base": pd.to_numeric(df["volume_base"], errors="coerce").astype("float64"),
            "quote_vol": pd.to_numeric(df["quote_vol"], errors="coerce").astype("float64"),
            "n_trades": pd.to_numeric(df["n_trades"], errors="coerce").fillna(0).astype("int64"),
            "taker_buy_base_vol": pd.to_numeric(df["taker_buy_base_vol"], errors="coerce").astype("float64"),
            "taker_buy_quote_vol": pd.to_numeric(df["taker_buy_quote_vol"], errors="coerce").astype("float64"),
        }
    )
    return out


def parse_funding_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse Binance USD-M Futures fundingRate CSV bytes."""
    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        return pd.DataFrame()

    first_line = text.splitlines()[0]
    if _has_csv_header(first_line):
        df = pd.read_csv(io.StringIO(text))
        time_col = "calc_time" if "calc_time" in df.columns else df.columns[0]
        rate_col = "last_funding_rate" if "last_funding_rate" in df.columns else df.columns[-1]
        interval_col = "funding_interval_hours" if "funding_interval_hours" in df.columns else None
        out = pd.DataFrame(
            {
                "available_time_utc": normalize_binance_timestamps(df[time_col]),
                "funding_interval_hours": (
                    pd.to_numeric(df[interval_col], errors="coerce").fillna(8).astype("int64")
                    if interval_col
                    else 8
                ),
                "last_funding_rate": pd.to_numeric(df[rate_col], errors="coerce").astype("float64"),
            }
        )
    else:
        df = pd.read_csv(io.StringIO(text), header=None)
        out = pd.DataFrame(
            {
                "available_time_utc": normalize_binance_timestamps(df.iloc[:, 0]),
                "funding_interval_hours": pd.to_numeric(df.iloc[:, 1], errors="coerce").fillna(8).astype("int64"),
                "last_funding_rate": pd.to_numeric(df.iloc[:, 2], errors="coerce").astype("float64"),
            }
        )
    return out


def _read_first_csv_from_zip(zip_path: Path) -> bytes:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        target = csv_names[0] if csv_names else zf.namelist()[0]
        return zf.read(target)


def download_zip_cached(
    url: str,
    dest_path: Path,
    session: Optional[requests.Session] = None,
    timeout: int = 20,
) -> Tuple[Optional[Path], str]:
    """Download a ZIP file to dest_path if not already cached.

    Returns (path_or_none, status) where status in {'cached', 'downloaded', 'missing_404', 'error:...'}.
    """
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path, "cached"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    own_session = session is None
    sess = session or _make_session()
    try:
        resp = sess.get(url, timeout=timeout)
        if resp.status_code == 404:
            return None, "missing_404"
        resp.raise_for_status()
        tmp_path = dest_path.with_suffix(".zip.tmp")
        tmp_path.write_bytes(resp.content)
        tmp_path.replace(dest_path)
        return dest_path, "downloaded"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to download %s: %s", url, exc)
        return None, f"error:{exc}"
    finally:
        if own_session:
            sess.close()


def _month_range(start_ym: Tuple[int, int], end_ym: Tuple[int, int]) -> List[Tuple[int, int]]:
    months: List[Tuple[int, int]] = []
    y, m = start_ym
    ey, em = end_ym
    while (y, m) <= (ey, em):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _prev_month(dt: datetime) -> Tuple[int, int]:
    if dt.month == 1:
        return dt.year - 1, 12
    return dt.year, dt.month - 1


def _fetch_rest_klines(
    base_url: str,
    endpoint: str,
    symbol: str,
    interval: str,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    session: requests.Session,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch closed klines from Binance public REST API between start_utc and end_utc."""
    rows: List[List[Any]] = []
    cursor_ms = int(start_utc.timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)

    while cursor_ms < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor_ms,
            "endTime": end_ms,
            "limit": 1000,
        }
        resp = session.get(f"{base_url}{endpoint}", params=params, timeout=timeout)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        next_cursor = last_open_ms + int(INTERVAL_TO_TIMEDELTA[interval].total_seconds() * 1000)
        if next_cursor <= cursor_ms:
            break
        cursor_ms = next_cursor
        if len(batch) < 1000:
            break

    if not rows:
        return pd.DataFrame()

    buf = io.StringIO()
    for r in rows:
        buf.write(",".join(str(x) for x in r[:12]) + "\n")
    return parse_kline_csv_bytes(buf.getvalue().encode("utf-8"), interval=interval)


def _fetch_rest_funding(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    symbol: str,
    session: requests.Session,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch 8h USD-M funding rates from Binance public REST API."""
    all_items: List[Dict[str, Any]] = []
    cursor_ms = int(start_utc.timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)

    while cursor_ms <= end_ms:
        params = {
            "symbol": symbol,
            "startTime": cursor_ms,
            "endTime": end_ms,
            "limit": 1000,
        }
        resp = session.get(f"{BINANCE_FAPI_REST_BASE}/fapi/v1/fundingRate", params=params, timeout=timeout)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        all_items.extend(batch)
        last_ts = int(batch[-1]["fundingTime"])
        if last_ts + 1 <= cursor_ms:
            break
        cursor_ms = last_ts + 1
        if len(batch) < 1000:
            break

    if not all_items:
        return pd.DataFrame()

    df = pd.DataFrame(
        {
            "available_time_utc": normalize_binance_timestamps([x["fundingTime"] for x in all_items]),
            "funding_interval_hours": 8,
            "last_funding_rate": pd.to_numeric([x["fundingRate"] for x in all_items], errors="coerce").astype("float64"),
        }
    )
    return df


def _download_many(jobs: List[Tuple[str, Path]], max_workers: int = 8) -> Tuple[List[Path], List[Dict[str, str]]]:
    paths: List[Path] = []
    issues: List[Dict[str, str]] = []
    session = _make_session()
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(download_zip_cached, url, dest, session): (url, dest)
                for url, dest in jobs
            }
            for fut in as_completed(future_map):
                url, dest = future_map[fut]
                path, status = fut.result()
                if path is not None:
                    paths.append(path)
                elif status != "missing_404":
                    issues.append({"url": url, "status": status})
    finally:
        session.close()
    paths.sort()
    return paths, issues


def fetch_klines(
    market: str,  # "spot" or "perp"
    interval: str,
    start_date: str,
    now_utc: Optional[datetime] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch complete cached historical klines + incremental REST tail."""
    if market not in {"spot", "perp"}:
        raise ValueError(f"Unsupported market: {market}")

    now = now_utc or datetime.now(timezone.utc)
    now_ts = pd.Timestamp(now).tz_convert("UTC") if now.tzinfo else pd.Timestamp(now, tz="UTC")
    start_ts = pd.Timestamp(start_date, tz="UTC")

    last_full_ym = _prev_month(now)
    months = _month_range((start_ts.year, start_ts.month), last_full_ym)

    if market == "spot":
        monthly_prefix = f"{BINANCE_VISION_BASE}/data/spot/monthly/klines/{SYMBOL}/{interval}"
        daily_prefix = f"{BINANCE_VISION_BASE}/data/spot/daily/klines/{SYMBOL}/{interval}"
        raw_dir = RAW_DIR / "spot" / interval
        rest_base, rest_ep = BINANCE_SPOT_REST_BASE, "/api/v3/klines"
    else:
        monthly_prefix = f"{BINANCE_VISION_BASE}/data/futures/um/monthly/klines/{SYMBOL}/{interval}"
        daily_prefix = f"{BINANCE_VISION_BASE}/data/futures/um/daily/klines/{SYMBOL}/{interval}"
        raw_dir = RAW_DIR / "perp" / interval
        rest_base, rest_ep = BINANCE_FAPI_REST_BASE, "/fapi/v1/klines"

    jobs: List[Tuple[str, Path]] = []
    for y, m in months:
        fname = f"{SYMBOL}-{interval}-{y:04d}-{m:02d}.zip"
        jobs.append((f"{monthly_prefix}/{fname}", raw_dir / "monthly" / fname))

    # Current incomplete month daily archives (up to yesterday UTC).
    for d in range(1, now.day):
        fname = f"{SYMBOL}-{interval}-{now.year:04d}-{now.month:02d}-{d:02d}.zip"
        jobs.append((f"{daily_prefix}/{fname}", raw_dir / "daily" / fname))

    zip_paths, download_issues = _download_many(jobs, max_workers=8)

    frames: List[pd.DataFrame] = []
    parse_errors: List[str] = []
    for zp in zip_paths:
        try:
            raw_csv = _read_first_csv_from_zip(zp)
            parsed = parse_kline_csv_bytes(raw_csv, interval=interval)
            if not parsed.empty:
                frames.append(parsed)
        except Exception as exc:  # noqa: BLE001
            msg = f"Failed parsing {zp.name}: {exc}"
            logger.error(msg)
            parse_errors.append(msg)

    # Incremental REST tail for any missing days after last archived bar up to latest closed bar.
    rest_rows_added = 0
    rest_error: Optional[str] = None
    last_cached_decision = (
        max(f["decision_time_utc"].max() for f in frames) if frames else start_ts
    )
    tail_start = max(start_ts, last_cached_decision - INTERVAL_TO_TIMEDELTA[interval])
    if tail_start < now_ts:
        session = _make_session()
        try:
            tail_df = _fetch_rest_klines(
                rest_base, rest_ep, SYMBOL, interval, tail_start, now_ts, session
            )
            if not tail_df.empty:
                rest_rows_added = len(tail_df)
                frames.append(tail_df)
        except Exception as exc:  # noqa: BLE001
            rest_error = str(exc)
            logger.warning("REST tail sync failed for %s %s: %s", market, interval, exc)
        finally:
            session.close()

    if not frames:
        raise RuntimeError(f"No kline data loaded for {market} {interval}")

    df = pd.concat(frames, ignore_index=True)
    # Keep strictly closed bars inside [start_ts, now_ts].
    df = df[(df["open_time_utc"] >= start_ts) & (df["decision_time_utc"] <= now_ts)].copy()
    df["decision_time_utc"] = df["decision_time_utc"].dt.as_unit("ns")
    df["open_time_utc"] = df["open_time_utc"].dt.as_unit("ns")
    df["close_time_utc"] = df["close_time_utc"].dt.as_unit("ns")
    df = (
        df.sort_values("decision_time_utc")
        .drop_duplicates(subset=["decision_time_utc"], keep="last")
        .reset_index(drop=True)
    )

    meta = {
        "market": market,
        "interval": interval,
        "rows": int(len(df)),
        "zip_files_used": len(zip_paths),
        "rest_rows_fetched": int(rest_rows_added),
        "rest_error": rest_error,
        "download_issues": download_issues,
        "parse_errors": parse_errors,
    }
    return df, meta


def fetch_funding_rates(
    start_date: str = DATASET_B_START,
    now_utc: Optional[datetime] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch 8h USD-M funding rates from Vision monthly ZIPs + REST tail."""
    now = now_utc or datetime.now(timezone.utc)
    now_ts = pd.Timestamp(now).tz_convert("UTC") if now.tzinfo else pd.Timestamp(now, tz="UTC")
    start_ts = pd.Timestamp(start_date, tz="UTC")

    last_full_ym = _prev_month(now)
    months = _month_range((start_ts.year, start_ts.month), last_full_ym)
    raw_dir = RAW_DIR / "funding" / "monthly"
    monthly_prefix = f"{BINANCE_VISION_BASE}/data/futures/um/monthly/fundingRate/{SYMBOL}"

    jobs = []
    for y, m in months:
        fname = f"{SYMBOL}-fundingRate-{y:04d}-{m:02d}.zip"
        jobs.append((f"{monthly_prefix}/{fname}", raw_dir / fname))

    zip_paths, download_issues = _download_many(jobs, max_workers=8)

    frames: List[pd.DataFrame] = []
    parse_errors: List[str] = []
    for zp in zip_paths:
        try:
            parsed = parse_funding_csv_bytes(_read_first_csv_from_zip(zp))
            if not parsed.empty:
                frames.append(parsed)
        except Exception as exc:  # noqa: BLE001
            msg = f"Failed parsing {zp.name}: {exc}"
            logger.error(msg)
            parse_errors.append(msg)

    # Current incomplete month comes from public FAPI REST (Vision has no daily funding ZIPs).
    last_cached = max(f["available_time_utc"].max() for f in frames) if frames else start_ts
    tail_start = max(start_ts, last_cached - pd.Timedelta(hours=16))
    rest_rows_added = 0
    rest_error: Optional[str] = None
    if tail_start <= now_ts:
        session = _make_session()
        try:
            tail_df = _fetch_rest_funding(tail_start, now_ts, SYMBOL, session)
            if not tail_df.empty:
                rest_rows_added = len(tail_df)
                frames.append(tail_df)
        except Exception as exc:  # noqa: BLE001
            rest_error = str(exc)
            logger.warning("REST funding tail sync failed: %s", exc)
        finally:
            session.close()

    if not frames:
        raise RuntimeError("No funding rate data loaded")

    df = pd.concat(frames, ignore_index=True)
    df = df[(df["available_time_utc"] >= start_ts - pd.Timedelta(days=2)) & (df["available_time_utc"] <= now_ts)].copy()
    df["available_time_utc"] = df["available_time_utc"].dt.as_unit("ns")
    # Deduplicate near-identical settlement events differing only by milliseconds (jitter).
    df["funding_slot_utc"] = df["available_time_utc"].dt.round("1h")
    df = (
        df.sort_values("available_time_utc")
        .drop_duplicates(subset=["funding_slot_utc"], keep="last")
        .drop(columns=["funding_slot_utc"])
        .sort_values("available_time_utc")
        .reset_index(drop=True)
    )
    # Causal rolling sum of the last 3 completed 8h funding settlements (= 24h cumulative funding).
    df["funding_24h_sum"] = df["last_funding_rate"].rolling(3, min_periods=3).sum()

    meta = {
        "rows": int(len(df)),
        "zip_files_used": len(zip_paths),
        "rest_rows_fetched": int(rest_rows_added),
        "rest_error": rest_error,
        "download_issues": download_issues,
        "parse_errors": parse_errors,
    }
    return df, meta


def merge_spot_and_derivatives(
    spot_df: pd.DataFrame,
    perp_df: pd.DataFrame,
    funding_df: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly backward causal alignment of Spot, Perpetual Klines, and 8h Funding Rates.

    Uses `pd.merge_asof(..., direction="backward")` on `decision_time_utc` so that
    no derivative or funding event occurring AFTER `decision_time_utc` can ever leak
    into the decision bar (including 1–15 ms settlement jitter).
    """
    spot = spot_df.copy()
    spot["decision_time_utc"] = pd.to_datetime(spot["decision_time_utc"], utc=True).dt.as_unit("ns")
    spot["open_time_utc"] = pd.to_datetime(spot["open_time_utc"], utc=True).dt.as_unit("ns")
    spot = spot.sort_values("decision_time_utc").reset_index(drop=True)

    perp = perp_df[["decision_time_utc", "close", "quote_vol", "taker_buy_quote_vol"]].copy()
    perp = perp.rename(
        columns={
            "decision_time_utc": "perp_decision_time_utc",
            "close": "perp_close",
            "quote_vol": "perp_quote_vol",
            "taker_buy_quote_vol": "perp_taker_buy_quote_vol",
        }
    )
    perp["perp_decision_time_utc"] = pd.to_datetime(perp["perp_decision_time_utc"], utc=True).dt.as_unit("ns")
    perp = perp.sort_values("perp_decision_time_utc").reset_index(drop=True)

    fund = funding_df[["available_time_utc", "last_funding_rate", "funding_24h_sum"]].copy()
    fund = fund.rename(columns={"available_time_utc": "funding_available_time_utc"})
    fund["funding_available_time_utc"] = pd.to_datetime(fund["funding_available_time_utc"], utc=True).dt.as_unit("ns")
    fund = fund.sort_values("funding_available_time_utc").reset_index(drop=True)

    if "funding_24h_sum" not in fund.columns or fund["funding_24h_sum"].isna().all():
        fund["funding_24h_sum"] = fund["last_funding_rate"].rolling(3, min_periods=3).sum()

    merged = pd.merge_asof(
        spot,
        perp,
        left_on="decision_time_utc",
        right_on="perp_decision_time_utc",
        direction="backward",
        tolerance=pd.Timedelta(days=2),
    )
    merged = pd.merge_asof(
        merged,
        fund,
        left_on="decision_time_utc",
        right_on="funding_available_time_utc",
        direction="backward",
        tolerance=pd.Timedelta(days=2),
    )

    # Hard causal assertion: never allow future derivative timestamps on any row.
    perp_ok = merged["perp_decision_time_utc"].isna() | (
        merged["perp_decision_time_utc"] <= merged["decision_time_utc"]
    )
    fund_ok = merged["funding_available_time_utc"].isna() | (
        merged["funding_available_time_utc"] <= merged["decision_time_utc"]
    )
    if not bool(perp_ok.all()):
        raise AssertionError("Causal violation: perp_decision_time_utc > decision_time_utc")
    if not bool(fund_ok.all()):
        raise AssertionError("Causal violation: funding_available_time_utc > decision_time_utc")

    return merged.reset_index(drop=True)


def _find_gaps(decision_times: pd.Series, expected_delta: pd.Timedelta) -> List[Dict[str, str]]:
    diffs = decision_times.diff()
    gap_rows = []
    for idx in diffs[diffs > expected_delta].index:
        prev_t = decision_times.iloc[idx - 1]
        cur_t = decision_times.iloc[idx]
        gap_rows.append(
            {
                "from_utc": prev_t.isoformat(),
                "to_utc": cur_t.isoformat(),
                "gap_hours": round((cur_t - prev_t).total_seconds() / 3600.0, 2),
                "missing_bars": int(round((cur_t - prev_t) / expected_delta)) - 1,
            }
        )
    return gap_rows


def validate_dataset_quality(
    merged_1d: pd.DataFrame,
    spot_4h: Optional[pd.DataFrame],
    funding_8h: pd.DataFrame,
) -> Dict[str, Any]:
    """Run comprehensive data quality, gap/downtime, and causal alignment checks."""
    dt_col = merged_1d["decision_time_utc"]
    dup_count = int(dt_col.duplicated().sum())
    is_monotonic = bool(dt_col.is_monotonic_increasing)
    gaps_1d = _find_gaps(dt_col, pd.Timedelta(days=1))
    gaps_4h = (
        _find_gaps(spot_4h["decision_time_utc"], pd.Timedelta(hours=4))
        if spot_4h is not None and not spot_4h.empty
        else []
    )

    ohlc_high_bad = int((merged_1d["high"] < merged_1d[["open", "close"]].max(axis=1) - 1e-8).sum())
    ohlc_low_bad = int((merged_1d["low"] > merged_1d[["open", "close"]].min(axis=1) + 1e-8).sum())
    non_positive_price = int(
        (merged_1d[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()
    )
    negative_vol = int(
        (merged_1d[["volume_base", "quote_vol", "taker_buy_quote_vol"]] < 0).any(axis=1).sum()
    )

    perp_non_null = merged_1d["perp_close"].notna()
    fund_non_null = merged_1d["funding_24h_sum"].notna()
    causal_perp_violations = int(
        (merged_1d.loc[perp_non_null, "perp_decision_time_utc"] > merged_1d.loc[perp_non_null, "decision_time_utc"]).sum()
    )
    causal_fund_violations = int(
        (merged_1d.loc[fund_non_null, "funding_available_time_utc"] > merged_1d.loc[fund_non_null, "decision_time_utc"]).sum()
    )

    # Check 2025-01 timestamp boundary normalization explicitly.
    year_min = int(dt_col.dt.year.min())
    year_max = int(dt_col.dt.year.max())
    has_2025 = bool((dt_col >= pd.Timestamp("2025-01-01", tz="UTC")).any())

    # Extract concrete 08:00 UTC funding alignment proof sample from real data (strictly in 2024 dev window!).
    sample_day = pd.Timestamp("2024-03-15", tz="UTC")
    f_slice = funding_8h[
        (funding_8h["available_time_utc"] >= sample_day - pd.Timedelta(hours=12))
        & (funding_8h["available_time_utc"] <= sample_day + pd.Timedelta(hours=36))
    ].copy()
    m_slice = merged_1d[
        (merged_1d["decision_time_utc"] >= sample_day)
        & (merged_1d["decision_time_utc"] <= sample_day + pd.Timedelta(days=2))
    ].copy()

    funding_alignment_proof = {
        "description": "Beweist, dass ein 08:00-UTC-Funding-Event erst in der Folge-Daily-Bar (nächstes 00:00 UTC) sichtbar ist.",
        "funding_events": [
            {
                "available_time_utc": row["available_time_utc"].isoformat(),
                "last_funding_rate": round(float(row["last_funding_rate"]), 8),
                "funding_24h_sum": round(float(row["funding_24h_sum"]), 8) if pd.notna(row["funding_24h_sum"]) else None,
            }
            for _, row in f_slice.iterrows()
        ],
        "daily_decision_bars": [
            {
                "decision_time_utc": row["decision_time_utc"].isoformat(),
                "funding_available_time_utc": (
                    row["funding_available_time_utc"].isoformat()
                    if pd.notna(row["funding_available_time_utc"])
                    else None
                ),
                "last_funding_rate": round(float(row["last_funding_rate"]), 8) if pd.notna(row["last_funding_rate"]) else None,
                "funding_24h_sum": round(float(row["funding_24h_sum"]), 8) if pd.notna(row["funding_24h_sum"]) else None,
                "is_causal": bool(
                    pd.isna(row["funding_available_time_utc"])
                    or row["funding_available_time_utc"] <= row["decision_time_utc"]
                ),
            }
            for _, row in m_slice.iterrows()
        ],
    }

    # Check Binance 2022-07..2023-03 promo presence & year coverage
    track_a_coverage = {
        "start_utc": merged_1d["decision_time_utc"].min().isoformat(),
        "end_utc": merged_1d["decision_time_utc"].max().isoformat(),
        "rows": int(len(merged_1d)),
    }
    track_b_rows = merged_1d[merged_1d["perp_close"].notna() & merged_1d["funding_24h_sum"].notna()]
    track_b_coverage = {
        "start_utc": track_b_rows["decision_time_utc"].min().isoformat() if not track_b_rows.empty else None,
        "end_utc": track_b_rows["decision_time_utc"].max().isoformat() if not track_b_rows.empty else None,
        "rows": int(len(track_b_rows)),
        "perp_null_post_2020": int(
            merged_1d.loc[merged_1d["decision_time_utc"] >= pd.Timestamp("2020-01-02", tz="UTC"), "perp_close"].isna().sum()
        ),
        "funding_null_post_2020": int(
            merged_1d.loc[merged_1d["decision_time_utc"] >= pd.Timestamp("2020-01-02", tz="UTC"), "funding_24h_sum"].isna().sum()
        ),
    }

    # Verify the exact 2024-12-31 -> 2025-01-01 ms/us transition is clean.
    transition = merged_1d[
        (merged_1d["decision_time_utc"] >= pd.Timestamp("2024-12-30", tz="UTC"))
        & (merged_1d["decision_time_utc"] <= pd.Timestamp("2025-01-03", tz="UTC"))
    ]
    ms_us_transition_ok = bool(
        len(transition) == 5
        and (transition["decision_time_utc"].diff().dropna() == pd.Timedelta(days=1)).all()
    ) if has_2025 else False

    all_passed = (
        dup_count == 0
        and is_monotonic
        and ohlc_high_bad == 0
        and ohlc_low_bad == 0
        and non_positive_price == 0
        and negative_vol == 0
        and causal_perp_violations == 0
        and causal_fund_violations == 0
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_checks_passed": bool(all_passed),
        "duplicate_decision_times": dup_count,
        "monotonic_increasing": is_monotonic,
        "ohlc_high_violations": ohlc_high_bad,
        "ohlc_low_violations": ohlc_low_bad,
        "non_positive_prices": non_positive_price,
        "negative_volumes": negative_vol,
        "causal_perp_violations": causal_perp_violations,
        "causal_funding_violations": causal_fund_violations,
        "year_range": [year_min, year_max],
        "ms_us_transition_ok": ms_us_transition_ok,
        "gaps_1d_count": len(gaps_1d),
        "gaps_1d": gaps_1d,
        "gaps_4h_count": len(gaps_4h),
        "gaps_4h_sample": gaps_4h[:50],
        "track_a": track_a_coverage,
        "track_b": track_b_coverage,
        "funding_alignment_proof": funding_alignment_proof,
    }


def sync_all_data(include_4h: bool = True, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """Download/update all Track A and Track B datasets and persist Parquet + quality report."""
    ensure_directories()
    now = now_utc or datetime.now(timezone.utc)

    logger.info("Syncing Spot 1D from %s ...", DATASET_A_START)
    spot_1d, meta_spot_1d = fetch_klines("spot", "1d", DATASET_A_START, now_utc=now)
    spot_1d.to_parquet(SPOT_1D_PATH, index=False)

    spot_4h: Optional[pd.DataFrame] = None
    meta_spot_4h: Optional[Dict[str, Any]] = None
    if include_4h:
        logger.info("Syncing Spot 4H from %s ...", DATASET_A_START)
        spot_4h, meta_spot_4h = fetch_klines("spot", "4h", DATASET_A_START, now_utc=now)
        spot_4h.to_parquet(SPOT_4H_PATH, index=False)

    logger.info("Syncing USD-M Perp 1D from %s ...", DATASET_B_START)
    perp_1d, meta_perp_1d = fetch_klines("perp", "1d", DATASET_B_START, now_utc=now)
    perp_1d.to_parquet(PERP_1D_PATH, index=False)

    logger.info("Syncing USD-M Funding 8H from %s ...", DATASET_B_START)
    funding_8h, meta_funding = fetch_funding_rates(DATASET_B_START, now_utc=now)
    funding_8h.to_parquet(FUNDING_8H_PATH, index=False)

    logger.info("Merging datasets with strict backward merge_asof ...")
    merged_1d = merge_spot_and_derivatives(spot_1d, perp_1d, funding_8h)
    merged_1d.to_parquet(MERGED_1D_PATH, index=False)

    quality = validate_dataset_quality(merged_1d, spot_4h, funding_8h)
    quality["sync_meta"] = {
        "spot_1d": meta_spot_1d,
        "spot_4h": meta_spot_4h,
        "perp_1d": meta_perp_1d,
        "funding_8h": meta_funding,
    }

    DATA_QUALITY_PATH.write_text(json.dumps(quality, indent=2), encoding="utf-8")
    logger.info(
        "Data sync complete: merged_1d=%d rows (%s .. %s), quality_ok=%s",
        len(merged_1d),
        merged_1d["decision_time_utc"].min(),
        merged_1d["decision_time_utc"].max(),
        quality["all_checks_passed"],
    )
    return quality


def load_merged_1d(dev_only: bool = False) -> pd.DataFrame:
    """Load persisted merged 1D dataset.

    If `dev_only=True`, strictly filters out Fold 4 (`open_time_utc >= 2025-01-01`).
    """
    from src.config import HOLDOUT_START_UTC

    df = pd.read_parquet(MERGED_1D_PATH)
    for col in ("open_time_utc", "close_time_utc", "decision_time_utc", "perp_decision_time_utc", "funding_available_time_utc"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True).dt.as_unit("ns")
    df = df.sort_values("decision_time_utc").reset_index(drop=True)
    if dev_only:
        df = df[df["open_time_utc"] < HOLDOUT_START_UTC].copy().reset_index(drop=True)
    return df


def load_spot_4h(dev_only: bool = False) -> pd.DataFrame:
    """Load persisted Spot 4h dataset."""
    from src.config import HOLDOUT_START_UTC

    df = pd.read_parquet(SPOT_4H_PATH)
    for col in ("open_time_utc", "close_time_utc", "decision_time_utc"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True).dt.as_unit("ns")
    df = df.sort_values("decision_time_utc").reset_index(drop=True)
    if dev_only:
        df = df[df["open_time_utc"] < HOLDOUT_START_UTC].copy().reset_index(drop=True)
    return df


def load_data_quality() -> Optional[Dict[str, Any]]:
    """Load latest persisted data quality audit JSON, or None if missing."""
    if not DATA_QUALITY_PATH.exists():
        return None
    return json.loads(DATA_QUALITY_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    report = sync_all_data(include_4h=True)
    print(json.dumps({
        "all_checks_passed": report["all_checks_passed"],
        "track_a": report["track_a"],
        "track_b": report["track_b"],
        "ms_us_transition_ok": report["ms_us_transition_ok"],
        "gaps_1d_count": report["gaps_1d_count"],
        "gaps_4h_count": report["gaps_4h_count"],
        "sync_meta": report["sync_meta"],
    }, indent=2))
