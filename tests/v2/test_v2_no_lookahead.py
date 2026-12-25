"""Phase 2 mandatory anti-lookahead test (Truncate-and-Compare, atol=1e-12) for v2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.v2.config import (
    DEFAULT_BUCKETS_TRACK2,
    TRACK2_ASSETS,
    TRACK2_PANEL_PATH,
    W_MAX_TRACK2,
)
from src.v2.fetch_data import load_track2_panel
from src.v2.signals import compute_portfolio_target_weights


def _make_synthetic_panel(n_dates: int = 180) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    rng = np.random.default_rng(7)
    rows = []
    for a, base, vol in [("EQ_WORLD", 80.0, 0.012), ("GOLD", 60.0, 0.009), ("BTC", 25.0, 0.035)]:
        px = base * np.exp(np.cumsum(rng.normal(0.0005, vol, size=n_dates)))
        for i, d in enumerate(dates):
            stale = (a == "GOLD" and i in (50, 51, 120))
            val = px[i - 1] if (stale and i > 0) else px[i]
            rows.append(
                {
                    "trade_date": d.strftime("%Y-%m-%d"),
                    "asset_id": a,
                    "adj_open_eur": val * 0.999,
                    "adj_close_eur": val,
                    "is_tradable": not stale,
                    "is_stale_price": stale,
                }
            )
    return pd.DataFrame(rows)


def test_signals_truncate_and_compare_synthetic_all_assets() -> None:
    panel = _make_synthetic_panel(180)
    dates = sorted(panel["trade_date"].unique())
    w_full, s_full, rv_full = compute_portfolio_target_weights(
        panel, TRACK2_ASSETS, buckets=DEFAULT_BUCKETS_TRACK2, w_max=W_MAX_TRACK2
    )
    for idx in (30, 80, 125, 160, len(dates) - 1):
        d = dates[idx]
        trunc = panel[panel["trade_date"] <= d].copy()
        w_t, s_t, rv_t = compute_portfolio_target_weights(
            trunc, TRACK2_ASSETS, buckets=DEFAULT_BUCKETS_TRACK2, w_max=W_MAX_TRACK2
        )
        for a in TRACK2_ASSETS:
            assert np.isclose(w_full.loc[d, a], w_t.loc[d, a], atol=1e-12, equal_nan=True)
            assert np.isclose(s_full.loc[d, a], s_t.loc[d, a], atol=1e-12, equal_nan=True)
            assert np.isclose(rv_full.loc[d, a], rv_t.loc[d, a], atol=1e-12, equal_nan=True)


def test_truncate_and_compare_detects_future_leak() -> None:
    panel = _make_synthetic_panel(160)
    dates = sorted(panel["trade_date"].unique())

    # Inject a shift(-1) lookahead in EQ_WORLD prices and compare unmasked signal/rv output.
    def _leaky_rv(p: pd.DataFrame) -> pd.DataFrame:
        cp = p.copy()
        m = cp["asset_id"] == "EQ_WORLD"
        cp.loc[m, "adj_close_eur"] = cp.loc[m, "adj_close_eur"].shift(-1).ffill()
        _, _, rv = compute_portfolio_target_weights(
            cp, TRACK2_ASSETS, buckets=DEFAULT_BUCKETS_TRACK2, w_max=W_MAX_TRACK2, min_weight=0.0
        )
        return rv

    rv_full = _leaky_rv(panel)
    diffs = 0
    for idx in range(125, 155):
        d = dates[idx]
        rv_t = _leaky_rv(panel[panel["trade_date"] <= d].copy())
        if not np.isclose(rv_full.loc[d, "EQ_WORLD"], rv_t.loc[d, "EQ_WORLD"], atol=1e-12, equal_nan=True):
            diffs += 1
    assert diffs >= 1, "Leak check failed to detect injected shift(-1)"


@pytest.mark.skipif(not TRACK2_PANEL_PATH.exists(), reason="Track 2 panel not fetched yet")
def test_signals_truncate_and_compare_real_track2() -> None:
    panel = load_track2_panel(dev_only=True)
    dates = sorted(panel["trade_date"].unique())
    w_full, s_full, rv_full = compute_portfolio_target_weights(
        panel, TRACK2_ASSETS, buckets=DEFAULT_BUCKETS_TRACK2, w_max=W_MAX_TRACK2
    )
    sample_idx = [150, 400, 750, 1050, 1400, len(dates) - 1]
    for idx in sample_idx:
        d = dates[idx]
        trunc = panel[panel["trade_date"] <= d].copy()
        w_t, s_t, rv_t = compute_portfolio_target_weights(
            trunc, TRACK2_ASSETS, buckets=DEFAULT_BUCKETS_TRACK2, w_max=W_MAX_TRACK2
        )
        for a in TRACK2_ASSETS:
            assert np.isclose(w_full.loc[d, a], w_t.loc[d, a], atol=1e-12, equal_nan=True)
            assert np.isclose(s_full.loc[d, a], s_t.loc[d, a], atol=1e-12, equal_nan=True)
            assert np.isclose(rv_full.loc[d, a], rv_t.loc[d, a], atol=1e-12, equal_nan=True)
