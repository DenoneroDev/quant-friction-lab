"""Strictly causal feature engineering for Quant Friction Lab (10 core features + overlays).

Hard anti-lookahead rules (docs/02_data_and_features.md):
- Zero `bfill()`, zero `interpolate()`, zero `center=True`, zero `shift(-k)`.
- Zero global dataset normalizations (`df.mean()`, global `StandardScaler`).
- Every row at `decision_time_utc[t]` depends strictly on bars [0..t].
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    FEATURES_DATASET_B,
    PROMO_END_UTC,
    PROMO_START_UTC,
)

OVERLAY_COLUMNS: List[str] = [
    "sma_50",
    "sma_100",
    "ema_20",
    "ema_50",
    "ema_100",
    "atr_20",
]


def _causal_atr(df: pd.DataFrame, window: int = 20) -> pd.Series:
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    prev_close = df["close"].astype("float64").shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all 10 core causal features plus chart overlays aligned to df.

    Returns a new DataFrame with the same index as `df` containing:
    - All 10 features from FEATURES_DATASET_B (NaN where source history is insufficient)
    - Overlays: sma_50, sma_100, ema_20, ema_50, ema_100, atr_20
    """
    close = df["close"].astype("float64")
    quote_vol = df["quote_vol"].astype("float64")
    taker_buy_qvol = df["taker_buy_quote_vol"].astype("float64")

    # Overlays (strictly causal rolling / adjust=False recursive EWM).
    sma_50 = close.rolling(window=50, min_periods=50).mean()
    sma_100 = close.rolling(window=100, min_periods=100).mean()
    ema_20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    ema_50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
    ema_100 = close.ewm(span=100, adjust=False, min_periods=100).mean()
    atr_20 = _causal_atr(df, window=20)

    # Group 1 — Trend & Momentum (Dataset A)
    ret_log_1d = np.log(close / close.shift(1))
    ret_log_20d = np.log(close / close.shift(20))
    dist_ema50_atr = (close - ema_50) / atr_20.replace(0.0, np.nan)
    trend_ratio_20_100 = (ema_20 - ema_100) / close.replace(0.0, np.nan)

    # Group 2 — Volatility & Risk (Dataset A)
    rv_10 = ret_log_1d.rolling(window=10, min_periods=10).std(ddof=1) * np.sqrt(365.0)
    rv_20 = ret_log_1d.rolling(window=20, min_periods=20).std(ddof=1) * np.sqrt(365.0)
    rv_60 = ret_log_1d.rolling(window=60, min_periods=60).std(ddof=1) * np.sqrt(365.0)
    vol_ratio_10_60 = rv_10 / rv_60.replace(0.0, np.nan)
    rolling_max_90 = close.rolling(window=90, min_periods=90).max()
    drawdown_90d = (close / rolling_max_90.replace(0.0, np.nan)) - 1.0

    # Group 3 — Spot Volume & Aggression (Dataset A)
    taker_share = (taker_buy_qvol / quote_vol.replace(0.0, np.nan)) - 0.5
    taker_buy_imbalance_5d = taker_share.rolling(window=5, min_periods=5).mean()

    log_qvol = np.log(quote_vol.where(quote_vol > 0.0, np.nan))
    qvol_mean_20 = log_qvol.rolling(window=20, min_periods=20).mean()
    qvol_std_20 = log_qvol.rolling(window=20, min_periods=20).std(ddof=1)
    vol_zscore_20d = (log_qvol - qvol_mean_20) / qvol_std_20.replace(0.0, np.nan)

    # Group 4 — Derivatives Context (Dataset B)
    if "funding_24h_sum" in df.columns:
        f24 = df["funding_24h_sum"].astype("float64")
        f_mean_30 = f24.rolling(window=30, min_periods=30).mean()
        f_std_30 = f24.rolling(window=30, min_periods=30).std(ddof=1)
        funding_zscore_30d = (f24 - f_mean_30) / f_std_30.replace(0.0, np.nan)
    else:
        funding_zscore_30d = pd.Series(np.nan, index=df.index, dtype="float64")

    if "perp_close" in df.columns:
        perp_close = df["perp_close"].astype("float64")
        basis_raw = (perp_close - close) / close.replace(0.0, np.nan)
        perp_spot_basis_7d = basis_raw.rolling(window=7, min_periods=7).mean()
    else:
        perp_spot_basis_7d = pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.DataFrame(
        {
            "ret_log_20d": ret_log_20d,
            "dist_ema50_atr": dist_ema50_atr,
            "trend_ratio_20_100": trend_ratio_20_100,
            "rv_20": rv_20,
            "vol_ratio_10_60": vol_ratio_10_60,
            "drawdown_90d": drawdown_90d,
            "taker_buy_imbalance_5d": taker_buy_imbalance_5d,
            "vol_zscore_20d": vol_zscore_20d,
            "funding_zscore_30d": funding_zscore_30d,
            "perp_spot_basis_7d": perp_spot_basis_7d,
            "sma_50": sma_50,
            "sma_100": sma_100,
            "ema_20": ema_20,
            "ema_50": ema_50,
            "ema_100": ema_100,
            "atr_20": atr_20,
        },
        index=df.index,
    )


def run_promo_check(df_with_features: pd.DataFrame) -> Dict[str, Any]:
    """Compare volume & taker-buy features during Binance 0%-Fee Promo (2022-07..2023-03)
    against non-promo development periods.
    """
    dt = pd.to_datetime(df_with_features["decision_time_utc"], utc=True)
    promo_mask = (dt >= PROMO_START_UTC) & (dt <= PROMO_END_UTC)
    non_promo_mask = ~promo_mask

    def _stats(series: pd.Series) -> Dict[str, Optional[float]]:
        s = series.dropna()
        if s.empty:
            return {"mean": None, "median": None, "std": None, "n": 0}
        return {
            "mean": round(float(s.mean()), 6),
            "median": round(float(s.median()), 6),
            "std": round(float(s.std(ddof=1)), 6) if len(s) > 1 else 0.0,
            "n": int(len(s)),
        }

    metrics = {}
    for col in ("quote_vol", "taker_buy_imbalance_5d", "vol_zscore_20d"):
        if col not in df_with_features.columns:
            continue
        metrics[col] = {
            "promo_2022_2023": _stats(df_with_features.loc[promo_mask, col]),
            "non_promo": _stats(df_with_features.loc[non_promo_mask, col]),
        }

    q_promo = metrics.get("quote_vol", {}).get("promo_2022_2023", {}).get("median") or 0.0
    q_other = metrics.get("quote_vol", {}).get("non_promo", {}).get("median") or 1.0
    vol_ratio = round(q_promo / q_other, 2) if q_other > 0 else None

    return {
        "promo_start_utc": PROMO_START_UTC.isoformat(),
        "promo_end_utc": PROMO_END_UTC.isoformat(),
        "promo_days": int(promo_mask.sum()),
        "non_promo_days": int(non_promo_mask.sum()),
        "quote_vol_median_ratio_promo_vs_other": vol_ratio,
        "metrics": metrics,
        "warning": (
            f"Binance 0-%-Fee-Promo (Jul 2022 – Mär 2023): Median Spot-Volumen war "
            f"{vol_ratio}x gegenüber Nicht-Promo-Zeiträumen. Features #7 & #8 zeigen in diesem Zeitraum Strukturbrüche!"
        ),
    }


def verify_no_lookahead(
    df: pd.DataFrame,
    sample_indices: Optional[List[int]] = None,
    atol: float = 1e-12,
) -> Dict[str, Any]:
    """Truncate-and-Compare anti-lookahead verification (Kill-Criterion #6).

    Computes features once on full `df`, then re-computes on truncated slices
    `df.iloc[: idx + 1]` and asserts exact identity at row `idx`.
    """
    n = len(df)
    if n < 120:
        raise ValueError(f"Need at least 120 bars for lookahead test, got {n}")

    cols_to_check = FEATURES_DATASET_B + OVERLAY_COLUMNS
    full_feats = compute_features(df)

    if sample_indices is None:
        # Spread checks across history including warmup boundaries and end.
        fractions = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.98]
        sample_indices = sorted({max(105, min(n - 1, int(f * n))) for f in fractions})

    failures: List[Dict[str, Any]] = []
    max_abs_diff = 0.0
    for idx in sample_indices:
        trunc = df.iloc[: idx + 1].copy().reset_index(drop=True)
        trunc_feats = compute_features(trunc)

        row_full = full_feats.iloc[idx][cols_to_check].to_numpy(dtype=np.float64)
        row_trunc = trunc_feats.iloc[idx][cols_to_check].to_numpy(dtype=np.float64)

        if not np.allclose(row_full, row_trunc, atol=atol, rtol=0.0, equal_nan=True):
            for c_idx, col in enumerate(cols_to_check):
                a, b = row_full[c_idx], row_trunc[c_idx]
                both_nan = np.isnan(a) and np.isnan(b)
                if not both_nan and (np.isnan(a) != np.isnan(b) or abs(a - b) > atol):
                    failures.append(
                        {
                            "row_index": int(idx),
                            "decision_time_utc": str(df["decision_time_utc"].iloc[idx]),
                            "feature": col,
                            "full_value": None if np.isnan(a) else float(a),
                            "truncated_value": None if np.isnan(b) else float(b),
                            "abs_diff": None if (np.isnan(a) or np.isnan(b)) else float(abs(a - b)),
                        }
                    )
        else:
            valid = np.isfinite(row_full) & np.isfinite(row_trunc)
            if valid.any():
                max_abs_diff = max(max_abs_diff, float(np.max(np.abs(row_full[valid] - row_trunc[valid]))))

    return {
        "passed": len(failures) == 0,
        "atol": atol,
        "checked_indices": [int(i) for i in sample_indices],
        "checked_features": cols_to_check,
        "max_abs_diff": max_abs_diff,
        "failures": failures,
    }
