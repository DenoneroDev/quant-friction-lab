"""Causal Multi-Horizon Trend Signal & Single-Layer Vol-Scaling (Quant Friction Lab v2).

Strictly conforms to docs/v2/03_portfolio_and_signal_architecture.md:
- Fixed horizons H = {20, 60, 120} (or {60} for M1) with symmetric hysteresis h = 1.0%.
- Strict equal weighting 1/K across horizons (no fitted weights, no ML).
- Exactly ONE volatility scaling layer (fixed risk buckets b_i * clip(sigma_target / rv_i)).
  Never combines per-asset vol targeting with inverse-vol parity (no 1/rv^2).
- CASH_EUR is strictly the unallocated residual: 1 - sum(w_risky).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.v2.config import (
    ANN_FACTOR_XETRA,
    DEFAULT_BUCKETS_TRACK2,
    DEFAULT_HORIZONS,
    DEFAULT_HYSTERESIS,
    DEFAULT_MIN_WEIGHT,
    DEFAULT_RV_WINDOW,
    DEFAULT_SIGMA_TARGET,
    V1_R2_HYSTERESIS,
    V1_R2_RV_WINDOW,
    V1_R2_SIGMA_TARGET,
    V1_R2_SMA_WINDOW,
    W_MAX_TRACK2,
)


def compute_horizon_signal(
    prices: pd.Series,
    window: int,
    hysteresis: float = DEFAULT_HYSTERESIS,
) -> pd.Series:
    """Causal SMA trend state machine with symmetric hysteresis band.

    - Warmup (SMA is NaN): s_t = 0.0.
    - Enter Long (1.0) when P_t > (1 + h) * SMA_t.
    - Exit Flat (0.0) when P_t < (1 - h) * SMA_t.
    - Otherwise hold prior state s_{t-1}.
    """
    p = prices.astype("float64")
    sma = p.rolling(window=window, min_periods=window).mean()
    p_arr = p.to_numpy(dtype=np.float64)
    sma_arr = sma.to_numpy(dtype=np.float64)
    out = np.zeros(len(p_arr), dtype=np.float64)

    state = 0.0
    upper = 1.0 + hysteresis
    lower = 1.0 - hysteresis
    for i in range(len(p_arr)):
        s_val = sma_arr[i]
        p_val = p_arr[i]
        if (not np.isfinite(s_val)) or (not np.isfinite(p_val)):
            state = 0.0
        elif state == 0.0 and p_val > upper * s_val:
            state = 1.0
        elif state == 1.0 and p_val < lower * s_val:
            state = 0.0
        out[i] = state

    return pd.Series(out, index=prices.index, dtype="float64")


def compute_realized_vol(
    prices: pd.Series,
    is_stale: Optional[pd.Series] = None,
    rv_window: int = DEFAULT_RV_WINDOW,
    ann_factor: float = ANN_FACTOR_XETRA,
) -> pd.Series:
    """Causal annualized realized volatility excluding stale-price observations.

    When `is_stale` is True on bar t, the implied 0% return is replaced with NaN
    so closed-exchange days never artificially depress volatility estimates.
    """
    p = prices.astype("float64")
    log_ret = np.log(p / p.shift(1))
    if is_stale is not None:
        stale_mask = is_stale.astype(bool).reindex(p.index).fillna(False)
        log_ret = log_ret.mask(stale_mask, np.nan)
    rv = log_ret.rolling(window=rv_window, min_periods=rv_window).std(ddof=1) * np.sqrt(ann_factor)
    # Forward-fill strictly backward-looking only after rv has a valid value on stale bars
    if is_stale is not None:
        rv = rv.ffill()
    return rv.astype("float64")


def pivot_panel_wide(panel_df: pd.DataFrame, assets: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pivot long panel into aligned (adj_close, adj_open, is_tradable, is_stale) wide DataFrames."""
    df = panel_df[panel_df["asset_id"].isin(assets)].copy()
    close_w = df.pivot(index="trade_date", columns="asset_id", values="adj_close_eur").reindex(columns=assets).sort_index()
    open_w = df.pivot(index="trade_date", columns="asset_id", values="adj_open_eur").reindex(columns=assets).sort_index()
    trad_w = df.pivot(index="trade_date", columns="asset_id", values="is_tradable").reindex(columns=assets).sort_index().fillna(False).astype(bool)
    stale_w = df.pivot(index="trade_date", columns="asset_id", values="is_stale_price").reindex(columns=assets).sort_index().fillna(True).astype(bool)
    return close_w, open_w, trad_w, stale_w


def compute_portfolio_target_weights(
    panel_df: pd.DataFrame,
    assets: List[str],
    horizons: Tuple[int, ...] = DEFAULT_HORIZONS,
    hysteresis: float = DEFAULT_HYSTERESIS,
    buckets: Optional[Dict[str, float]] = None,
    sigma_target: float = DEFAULT_SIGMA_TARGET,
    w_max: Optional[Dict[str, float]] = None,
    rv_window: int = DEFAULT_RV_WINDOW,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    ann_factor: float = ANN_FACTOR_XETRA,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute causal target weights, ensemble signals S_{i,t}, and realized vols.

    Exact equation (docs/v2/03):
        S_{i,t} = (1 / K) * sum_{k in H} s_{i,k,t}
        w_raw_{i,t} = S_{i,t} * min(b_i * (sigma_target / rv_{i,t}), w_{i,max})
        Micro-position guard: w_raw_{i,t} = 0 if w_raw_{i,t} < min_weight - 1e-12
        No-leverage cap: if sum_i w_raw_{i,t} > 1.0 -> normalize proportionally to 1.0.
    """
    if buckets is None:
        buckets = {a: DEFAULT_BUCKETS_TRACK2[a] for a in assets}
    if w_max is None:
        w_max = {a: W_MAX_TRACK2[a] for a in assets}
    if not horizons:
        raise ValueError("horizons must be non-empty")

    close_w, _open_w, _trad_w, stale_w = pivot_panel_wide(panel_df, assets)
    idx = close_w.index

    ens_w = pd.DataFrame(0.0, index=idx, columns=assets, dtype="float64")
    rv_w = pd.DataFrame(np.nan, index=idx, columns=assets, dtype="float64")
    raw_w = pd.DataFrame(0.0, index=idx, columns=assets, dtype="float64")

    for a in assets:
        p_s = close_w[a]
        st_s = stale_w[a]
        # Equal-weighted 1/K across horizons (each NaN-warmup horizon contributes 0.0).
        sig_sum = np.zeros(len(idx), dtype=np.float64)
        for h_len in horizons:
            sig_sum += compute_horizon_signal(p_s, window=h_len, hysteresis=hysteresis).to_numpy(dtype=np.float64)
        s_ens = sig_sum / float(len(horizons))
        ens_w[a] = s_ens

        rv = compute_realized_vol(p_s, is_stale=st_s, rv_window=rv_window, ann_factor=ann_factor)
        rv_w[a] = rv
        rv_arr = rv.to_numpy(dtype=np.float64)

        b_i = float(buckets[a])
        cap_i = float(w_max[a])
        scaled = np.zeros(len(idx), dtype=np.float64)
        valid = np.isfinite(rv_arr) & (rv_arr > 1e-12)
        scaled[valid] = np.minimum(b_i * (sigma_target / rv_arr[valid]), cap_i)
        scaled = np.clip(scaled, 0.0, cap_i)

        w_a = s_ens * scaled
        if min_weight > 0.0:
            w_a = np.where(w_a >= min_weight - 1e-12, w_a, 0.0)
        raw_w[a] = w_a

    # Portfolio no-leverage cap (proportional scale-down only when sum > 1.0).
    row_sum = raw_w.sum(axis=1)
    scale_down = np.where(row_sum > 1.0, 1.0 / np.maximum(row_sum, 1e-12), 1.0)
    target_w = raw_w.mul(scale_down, axis=0)
    return target_w, ens_w, rv_w


def compute_v1_r2_btc_weights(panel_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Legacy v1-R2 baseline on BTC only (SMA 50 ±1%, sigma_target=30%, cap 1.0)."""
    assets = ["EQ_WORLD", "GOLD", "BTC"]
    close_w, _open_w, _trad_w, stale_w = pivot_panel_wide(panel_df, assets)
    idx = close_w.index

    ens_w = pd.DataFrame(0.0, index=idx, columns=assets, dtype="float64")
    rv_w = pd.DataFrame(np.nan, index=idx, columns=assets, dtype="float64")
    target_w = pd.DataFrame(0.0, index=idx, columns=assets, dtype="float64")

    s_btc = compute_horizon_signal(close_w["BTC"], window=V1_R2_SMA_WINDOW, hysteresis=V1_R2_HYSTERESIS)
    rv_btc = compute_realized_vol(close_w["BTC"], is_stale=stale_w["BTC"], rv_window=V1_R2_RV_WINDOW, ann_factor=ANN_FACTOR_XETRA)
    ens_w["BTC"] = s_btc
    rv_w["BTC"] = rv_btc

    rv_arr = rv_btc.to_numpy(dtype=np.float64)
    scaled = np.zeros(len(idx), dtype=np.float64)
    valid = np.isfinite(rv_arr) & (rv_arr > 1e-12)
    scaled[valid] = np.clip(V1_R2_SIGMA_TARGET / rv_arr[valid], 0.0, 1.0)
    target_w["BTC"] = s_btc.to_numpy(dtype=np.float64) * scaled
    return target_w, ens_w, rv_w
