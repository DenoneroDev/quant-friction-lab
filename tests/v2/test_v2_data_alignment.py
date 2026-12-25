"""Phase 1 mandatory tests for Quant Friction Lab v2 data alignment & integrity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.v2.config import (
    HOLDOUT_START_DATE,
    RATES_ESTR_PATH,
    TRACK1_PANEL_PATH,
    TRACK2_PANEL_PATH,
)
from src.v2.fetch_data import (
    detect_large_jumps,
    load_rates_estr,
    load_track1_panel,
    load_track2_panel,
    normalize_binance_timestamp_series,
    sample_btc_at_xetra_times,
    xetra_cutoff_timestamps,
)


def test_normalize_mixed_binance_timestamps() -> None:
    """Mixed s (10d), ms (13d), and µs (16d) epoch values normalize identically to UTC ns."""
    t_ref = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    s_raw = pd.Series([int(t_ref.timestamp()), int(t_ref.timestamp() * 1e3), int(t_ref.timestamp() * 1e6)])
    norm = normalize_binance_timestamp_series(s_raw)
    assert str(norm.dtype) == "datetime64[ns, UTC]"
    assert (norm == t_ref).all()


def test_cet_cest_xetra_cutoff_transitions() -> None:
    """Winter (CET) = 08:00/16:35 UTC; Summer (CEST) = 07:00/15:35 UTC."""
    dates = pd.Series(["2024-03-28", "2024-04-02", "2024-10-25", "2024-10-28"])
    op, cl = xetra_cutoff_timestamps(dates)
    assert op.iloc[0] == pd.Timestamp("2024-03-28 08:00:00", tz="UTC")
    assert cl.iloc[0] == pd.Timestamp("2024-03-28 16:35:00", tz="UTC")
    assert op.iloc[1] == pd.Timestamp("2024-04-02 07:00:00", tz="UTC")
    assert cl.iloc[1] == pd.Timestamp("2024-04-02 15:35:00", tz="UTC")
    assert op.iloc[2] == pd.Timestamp("2024-10-25 07:00:00", tz="UTC")
    assert cl.iloc[2] == pd.Timestamp("2024-10-25 15:35:00", tz="UTC")
    assert op.iloc[3] == pd.Timestamp("2024-10-28 08:00:00", tz="UTC")
    assert cl.iloc[3] == pd.Timestamp("2024-10-28 16:35:00", tz="UTC")


def test_btc_sampling_never_peeks_into_incomplete_hour() -> None:
    """At 16:35 UTC (winter XETRA close), bar 16:00-16:59:59 is NOT complete -> must use 15:59:59."""
    ot = pd.date_range("2024-01-10 00:00:00", periods=24, freq="1h", tz="UTC").as_unit("ns")
    btc_1h = pd.DataFrame(
        {
            "open_time_utc": ot,
            "close_time_utc": (ot + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)).as_unit("ns"),
            "open": 40_000.0 + np.arange(24) * 100.0,
            "close": 40_050.0 + np.arange(24) * 100.0,
        }
    )
    sampled = sample_btc_at_xetra_times(btc_1h, pd.Series(["2024-01-10"]))
    # XETRA open = 08:00 UTC -> open of bar 08:00 = 40800
    assert sampled.loc[0, "btc_usdt_open"] == 40_800.0
    # XETRA close = 16:35 UTC -> last COMPLETED bar is 15:00-15:59:59.999 -> close = 41550 (NOT 16:00 bar 41650!)
    assert sampled.loc[0, "btc_usdt_close"] == 41_550.0


def test_jump_check_catches_injected_split_error() -> None:
    df = pd.DataFrame(
        {
            "trade_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "adj_close_eur": [100.0, 101.0, 10.1],  # unadjusted 10:1 split!
        }
    )
    jumps = detect_large_jumps(df, col="adj_close_eur", threshold=0.25)
    assert len(jumps) == 1
    assert jumps[0]["trade_date"] == "2024-01-03"


@pytest.mark.skipif(not (TRACK1_PANEL_PATH.exists() and TRACK2_PANEL_PATH.exists() and RATES_ESTR_PATH.exists()), reason="v2 datasets not fetched yet")
def test_real_v2_panels_integrity_and_holdout_slice() -> None:
    t1 = load_track1_panel(dev_only=True)
    t2 = load_track2_panel(dev_only=True)
    rates = load_rates_estr(dev_only=True)

    assert (t1["trade_date"] < HOLDOUT_START_DATE).all()
    assert (t2["trade_date"] < HOLDOUT_START_DATE).all()
    assert (rates["trade_date"] < HOLDOUT_START_DATE).all()

    assert set(t1["asset_id"].unique()) == {"EQ_WORLD", "GOLD"}
    assert set(t2["asset_id"].unique()) == {"EQ_WORLD", "GOLD", "BTC"}

    # EONIA -> €STR seamless switch present
    assert "EONIA_MINUS_8.5BP" in set(rates["source"].unique())
    assert "ESTR" in set(rates["source"].unique())
    assert rates.loc[rates["source"] == "ESTR", "trade_date"].min() == "2019-10-02"

    # Zero duplicate (trade_date, asset_id) keys
    assert not t1.duplicated(subset=["trade_date", "asset_id"]).any()
    assert not t2.duplicated(subset=["trade_date", "asset_id"]).any()

    # Check stale rows are strictly marked not tradable
    assert not (t2["is_stale_price"] & t2["is_tradable"]).any()
