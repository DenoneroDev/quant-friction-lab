"""Phase 3 mandatory test: Truncate-and-Compare anti-lookahead verification (Kill #6).

Asserts that every single one of the 10 core features, chart overlays, and Stage 1
rule strategies produces bit-for-bit identical values (atol=1e-12, equal_nan=True)
at timestamp t whether computed on the full development series [0..T] or on a
truncated prefix [0..t].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MERGED_1D_PATH
from src.features import verify_no_lookahead
from src.fetch_data import load_merged_1d
from src.strategies import (
    strategy_meta_hyst_vol,
    strategy_meta_soft_vol,
    strategy_r1_regime_trend,
    strategy_r2_vol_target,
)


@pytest.mark.skipif(not MERGED_1D_PATH.exists(), reason="Real dataset not downloaded yet")
def test_features_truncate_and_compare_real_data() -> None:
    df_dev = load_merged_1d(dev_only=True)
    # Include indices around 2020 perp start, 2022–2023 promo window, and late 2024.
    sample_indices = sorted({150, 365, 730, 760, 800, 1200, 1650, 1750, 2000, 2300, len(df_dev) - 1})
    report = verify_no_lookahead(df_dev, sample_indices=sample_indices, atol=1e-12)
    assert report["passed"], f"Lookahead detected: {report['failures']}"
    assert report["max_abs_diff"] <= 1e-12


@pytest.mark.skipif(not MERGED_1D_PATH.exists(), reason="Real dataset not downloaded yet")
def test_strategies_r1_r2_truncate_and_compare() -> None:
    df_dev = load_merged_1d(dev_only=True)
    r1_full = strategy_r1_regime_trend(df_dev)
    r2_full = strategy_r2_vol_target(df_dev)

    for idx in (120, 500, 1100, 1650, 1950, len(df_dev) - 1):
        trunc = df_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        r1_t = strategy_r1_regime_trend(trunc)
        r2_t = strategy_r2_vol_target(trunc)
        assert np.isclose(r1_full.iloc[idx], r1_t.iloc[idx], atol=1e-12)
        assert np.isclose(r2_full.iloc[idx], r2_t.iloc[idx], atol=1e-12)


@pytest.mark.skipif(not MERGED_1D_PATH.exists(), reason="Real dataset not downloaded yet")
def test_meta_hyst_vol_and_soft_vol_truncate_and_compare() -> None:
    """Truncate-and-compare proof (atol=1e-12) for stateful HystVol & SoftVol mappers."""
    df_dev = load_merged_1d(dev_only=True)
    r1_full = strategy_r1_regime_trend(df_dev)
    # Deterministic strictly causal proxy probability built from causal price momentum.
    close = df_dev["close"].astype("float64")
    ret_10 = np.log(close / close.shift(10))
    p_full = pd.Series(1.0 / (1.0 + np.exp(-ret_10 * 8.0)), index=df_dev.index, dtype="float64")

    hv_full = strategy_meta_hyst_vol(df_dev, r1_full, p_full)
    sv_full = strategy_meta_soft_vol(df_dev, r1_full, p_full)

    for idx in (120, 500, 1100, 1650, 1950, len(df_dev) - 1):
        trunc = df_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        r1_t = strategy_r1_regime_trend(trunc)
        c_t = trunc["close"].astype("float64")
        p_t = pd.Series(1.0 / (1.0 + np.exp(-np.log(c_t / c_t.shift(10)) * 8.0)), index=trunc.index, dtype="float64")
        hv_t = strategy_meta_hyst_vol(trunc, r1_t, p_t)
        sv_t = strategy_meta_soft_vol(trunc, r1_t, p_t)
        assert np.isclose(hv_full.iloc[idx], hv_t.iloc[idx], atol=1e-12)
        assert np.isclose(sv_full.iloc[idx], sv_t.iloc[idx], atol=1e-12)


def test_truncate_and_compare_catches_injected_lookahead() -> None:
    """Verify synthetic future-shift contamination fails comparison."""
    from src import features as feat_mod

    n = 150
    ot = pd.date_range("2022-01-01", periods=n, freq="1D", tz="UTC").as_unit("ns")
    df = pd.DataFrame(
        {
            "open_time_utc": ot,
            "decision_time_utc": (ot + pd.Timedelta(days=1)).as_unit("ns"),
            "open": np.linspace(20000, 30000, n),
            "high": np.linspace(20500, 30500, n),
            "low": np.linspace(19500, 29500, n),
            "close": np.linspace(20100, 30100, n) + np.sin(np.arange(n)) * 300.0,
            "volume_base": np.full(n, 1000.0),
            "quote_vol": np.linspace(2e7, 3e7, n),
            "n_trades": np.full(n, 50000),
            "taker_buy_base_vol": np.full(n, 510.0),
            "taker_buy_quote_vol": np.linspace(1.05e7, 1.55e7, n),
            "perp_close": np.linspace(20110, 30110, n),
            "funding_24h_sum": np.sin(np.arange(n) / 5.0) * 0.0005,
        }
    )
    report_clean = verify_no_lookahead(df, sample_indices=[110, 125, 145], atol=1e-12)
    assert report_clean["passed"]

    orig_fn = feat_mod.compute_features

    def _leaky_features(x: pd.DataFrame) -> pd.DataFrame:
        out = orig_fn(x)
        out["ret_log_20d"] = out["ret_log_20d"].shift(-1)
        return out

    feat_mod.compute_features = _leaky_features
    try:
        report_leaky = verify_no_lookahead(df, sample_indices=[110, 125], atol=1e-12)
        assert not report_leaky["passed"]
        assert any(f["feature"] == "ret_log_20d" for f in report_leaky["failures"])
    finally:
        feat_mod.compute_features = orig_fn
