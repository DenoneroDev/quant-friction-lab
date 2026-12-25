"""Phase 1 tests: Binance Vision ms/us timestamp normalization, CSV parsing,
strict backward 08:00 UTC funding alignment proof, and real parquet quality checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MERGED_1D_PATH, SPOT_4H_PATH
from src.fetch_data import (
    merge_spot_and_derivatives,
    normalize_binance_timestamps,
    parse_funding_csv_bytes,
    parse_kline_csv_bytes,
)


def test_normalize_mixed_ms_and_us_timestamps() -> None:
    """Binance Spot uses 13-digit ms through 2024-12-31 and 16-digit us from 2025-01-01."""
    ts_2024_ms = int(pd.Timestamp("2024-12-31 00:00:00", tz="UTC").timestamp() * 1_000)
    ts_2025_us = int(pd.Timestamp("2025-01-01 00:00:00", tz="UTC").timestamp() * 1_000_000)
    ts_2025_s = int(pd.Timestamp("2025-01-02 00:00:00", tz="UTC").timestamp())

    assert len(str(ts_2024_ms)) == 13
    assert len(str(ts_2025_us)) == 16

    result = normalize_binance_timestamps([ts_2024_ms, ts_2025_us, ts_2025_s])
    assert str(result.dtype) == "datetime64[ns, UTC]"
    assert result.iloc[0] == pd.Timestamp("2024-12-31 00:00:00", tz="UTC")
    assert result.iloc[1] == pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    assert result.iloc[2] == pd.Timestamp("2025-01-02 00:00:00", tz="UTC")


def test_parse_kline_csv_headerless_and_headered() -> None:
    """Perp 2020 ZIPs have no header while Perp 2025 ZIPs include a header row."""
    headerless = (
        "1577836800000,7189.43,7260.43,7170.15,7197.57,56801.329,"
        "1577923199999,409678760.56957,101871,28834.200,208001969.84595,0\n"
    ).encode("utf-8")
    headered = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
        "taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "1735689600000000,93576.00,95151.15,92888.00,94591.79,10373.32,"
        "1735775999999999,975444194.13,1516556,5347.73,502914035.64,0\n"
    ).encode("utf-8")

    df0 = parse_kline_csv_bytes(headerless, interval="1d")
    df1 = parse_kline_csv_bytes(headered, interval="1d")

    assert len(df0) == 1
    assert df0.loc[0, "open_time_utc"] == pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
    assert df0.loc[0, "decision_time_utc"] == pd.Timestamp("2020-01-02 00:00:00", tz="UTC")
    assert str(df0["decision_time_utc"].dtype) == "datetime64[ns, UTC]"

    assert len(df1) == 1
    assert df1.loc[0, "open_time_utc"] == pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    assert df1.loc[0, "decision_time_utc"] == pd.Timestamp("2025-01-02 00:00:00", tz="UTC")
    assert str(df1["decision_time_utc"].dtype) == "datetime64[ns, UTC]"


def test_parse_funding_csv_preserves_jitter() -> None:
    raw = (
        "calc_time,funding_interval_hours,last_funding_rate\n"
        "1735689600015,8,0.00010000\n"
        "1735718400000,8,0.00020000\n"
    ).encode("utf-8")
    df = parse_funding_csv_bytes(raw)
    assert len(df) == 2
    assert df.loc[0, "available_time_utc"] == pd.Timestamp("2025-01-01 00:00:00.015", tz="UTC")
    assert df.loc[1, "available_time_utc"] == pd.Timestamp("2025-01-01 08:00:00", tz="UTC")


def test_funding_08_utc_and_jitter_do_not_leak_backward() -> None:
    """CRITICAL PROOF: 08:00 UTC funding (and 00:00:00.015Z jitter) must NOT appear
    on the same day's 00:00:00Z decision bar; only on the NEXT day's 00:00:00Z bar.
    """
    spot = pd.DataFrame(
        {
            "open_time_utc": pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True).as_unit("ns"),
            "decision_time_utc": pd.to_datetime(["2024-01-02 00:00:00", "2024-01-03 00:00:00"], utc=True).as_unit("ns"),
            "open": [40000.0, 41000.0],
            "high": [41500.0, 42000.0],
            "low": [39500.0, 40500.0],
            "close": [41000.0, 41500.0],
            "volume_base": [100.0, 120.0],
            "quote_vol": [4_100_000.0, 4_980_000.0],
            "n_trades": [1000, 1100],
            "taker_buy_base_vol": [50.0, 60.0],
            "taker_buy_quote_vol": [2_050_000.0, 2_490_000.0],
        }
    )
    perp = pd.DataFrame(
        {
            "decision_time_utc": pd.to_datetime(["2024-01-02 00:00:00", "2024-01-03 00:00:00"], utc=True).as_unit("ns"),
            "close": [41010.0, 41520.0],
            "quote_vol": [10_000_000.0, 11_000_000.0],
            "taker_buy_quote_vol": [5_000_000.0, 5_500_000.0],
        }
    )
    funding = pd.DataFrame(
        {
            "available_time_utc": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-01 08:00:00",
                    "2024-01-01 16:00:00",
                    # 15ms settlement jitter at 2024-01-02 00:00:00.015Z -> NOT yet known at 00:00:00.000Z!
                    "2024-01-02 00:00:00.015",
                    # Distinctive 08:00 UTC spike -> must NOT appear on 2024-01-02 00:00Z bar!
                    "2024-01-02 08:00:00",
                ],
                format="mixed",
                utc=True,
            ).as_unit("ns"),
            "last_funding_rate": [0.0001, 0.0001, 0.0001, 0.0055, 0.0099],
        }
    )
    funding["funding_24h_sum"] = funding["last_funding_rate"].rolling(3, min_periods=3).sum()

    merged = merge_spot_and_derivatives(spot, perp, funding)

    # Bar 2024-01-02 00:00Z must only see 2024-01-01 16:00Z (sum = 0.0003).
    bar0 = merged.iloc[0]
    assert bar0["funding_available_time_utc"] == pd.Timestamp("2024-01-01 16:00:00", tz="UTC")
    assert np.isclose(bar0["last_funding_rate"], 0.0001, atol=1e-12)
    assert np.isclose(bar0["funding_24h_sum"], 0.0003, atol=1e-12)

    # Bar 2024-01-03 00:00Z now sees 2024-01-02 08:00Z spike (sum = 0.0001 + 0.0055 + 0.0099 = 0.0155).
    bar1 = merged.iloc[1]
    assert bar1["funding_available_time_utc"] == pd.Timestamp("2024-01-02 08:00:00", tz="UTC")
    assert np.isclose(bar1["last_funding_rate"], 0.0099, atol=1e-12)
    assert np.isclose(bar1["funding_24h_sum"], 0.0155, atol=1e-12)


@pytest.mark.skipif(not MERGED_1D_PATH.exists(), reason="Real dataset not downloaded yet")
def test_real_merged_1d_integrity() -> None:
    df = pd.read_parquet(MERGED_1D_PATH)
    assert len(df) > 2500
    assert df["decision_time_utc"].min().year == 2018
    assert df["decision_time_utc"].max().year >= 2025
    assert str(df["decision_time_utc"].dtype) == "datetime64[ns, UTC]"

    # No duplicates, strictly monotonic.
    assert df["decision_time_utc"].duplicated().sum() == 0
    assert df["decision_time_utc"].is_monotonic_increasing

    # Plausibility checks.
    assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-8).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-8).all()
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert (df[["volume_base", "quote_vol", "taker_buy_quote_vol"]] >= 0).all().all()

    # Exact 2024-12-31 -> 2025-01-01 ms->us transition continuity.
    trans = df[
        (df["decision_time_utc"] >= pd.Timestamp("2024-12-30", tz="UTC"))
        & (df["decision_time_utc"] <= pd.Timestamp("2025-01-03", tz="UTC"))
    ]
    assert len(trans) == 5
    assert (trans["decision_time_utc"].diff().dropna() == pd.Timedelta(days=1)).all()

    # Strict causal alignment invariant on every non-null row.
    f_mask = df["funding_available_time_utc"].notna()
    p_mask = df["perp_decision_time_utc"].notna()
    assert (df.loc[f_mask, "funding_available_time_utc"] <= df.loc[f_mask, "decision_time_utc"]).all()
    assert (df.loc[p_mask, "perp_decision_time_utc"] <= df.loc[p_mask, "decision_time_utc"]).all()
    assert p_mask.sum() > 1500
    assert f_mask.sum() > 1500


@pytest.mark.skipif(not SPOT_4H_PATH.exists(), reason="Real 4h dataset not downloaded yet")
def test_real_spot_4h_integrity() -> None:
    df = pd.read_parquet(SPOT_4H_PATH)
    assert len(df) > 10_000
    assert df["decision_time_utc"].duplicated().sum() == 0
    assert df["decision_time_utc"].is_monotonic_increasing
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
