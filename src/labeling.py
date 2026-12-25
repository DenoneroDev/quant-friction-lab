"""Label generation for meta-labeling (H-day forward return & optional Triple-Barrier).

NOTE: Negative shifts (`shift(-k)`) are strictly isolated in this module for
TARGET LABELS only — never in features.py. Every row also carries an explicit
`label_end_time_utc` so purged walk-forward splits guarantee zero overlap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LABEL_HORIZON_DAYS, LABEL_RETURN_THRESHOLD


def build_forward_label(
    df: pd.DataFrame,
    horizon_days: int = LABEL_HORIZON_DAYS,
    threshold: float = LABEL_RETURN_THRESHOLD,
) -> pd.DataFrame:
    """Cost-adjusted H-day forward return label aligned to backtest execution.

    Entry at Open_{t+1}, Exit at Open_{t+1+H}:
        fwd_return_H = Open_{t+1+H} / Open_{t+1} - 1
        y = 1 if fwd_return_H > threshold else 0  (NaN when future opens unavailable)
        label_end_time_utc = open_time_utc[t+1+H]
    """
    entry_open = df["open"].astype("float64").shift(-1)
    exit_open = df["open"].astype("float64").shift(-(1 + horizon_days))
    fwd_ret = (exit_open / entry_open) - 1.0

    y = pd.Series(np.nan, index=df.index, dtype="float64")
    valid = fwd_ret.notna()
    y.loc[valid] = (fwd_ret.loc[valid] > threshold).astype("float64")

    open_times = pd.to_datetime(df["open_time_utc"], utc=True).dt.as_unit("ns")
    label_end_time = open_times.shift(-(1 + horizon_days)).dt.as_unit("ns")

    return pd.DataFrame(
        {
            "fwd_return": fwd_ret,
            "y": y,
            "label_end_time_utc": label_end_time,
        },
        index=df.index,
    )


def build_triple_barrier_label(
    df: pd.DataFrame,
    atr_20: pd.Series,
    horizon_days: int = LABEL_HORIZON_DAYS,
    tp_mult: float = 2.5,
    sl_mult: float = 1.5,
    cost_rt: float = 0.003,
) -> pd.DataFrame:
    """Optional Triple-Barrier labeler with worst-case SL-first tie-breaking.

    Relative to entry Open_{t+1}:
    - Take-Profit barrier: entry + tp_mult * ATR_20[t] -> y = 1
    - Stop-Loss barrier:   entry - sl_mult * ATR_20[t] -> y = 0
    - If both TP and SL are touched within the same bar -> WORST-CASE: SL first (y = 0).
    - Vertical barrier at bar t+1+H -> y = 1 if (close/entry - 1 - cost_rt) > 0 else 0.
    """
    n = len(df)
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atrs = atr_20.to_numpy(dtype=np.float64)
    open_times = pd.to_datetime(df["open_time_utc"], utc=True).dt.as_unit("ns")
    decision_times = pd.to_datetime(df["decision_time_utc"], utc=True).dt.as_unit("ns")

    y_arr = np.full(n, np.nan, dtype=np.float64)
    barrier_hit = np.full(n, "", dtype=object)
    end_times = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")

    for t in range(n):
        entry_idx = t + 1
        end_idx = t + horizon_days
        if end_idx >= n or not np.isfinite(atrs[t]) or atrs[t] <= 0.0:
            continue
        entry_price = opens[entry_idx]
        if not np.isfinite(entry_price) or entry_price <= 0.0:
            continue

        tp_level = entry_price + tp_mult * atrs[t]
        sl_level = entry_price - sl_mult * atrs[t]

        hit = False
        for k in range(entry_idx, end_idx + 1):
            sl_touched = lows[k] <= sl_level
            tp_touched = highs[k] >= tp_level
            if sl_touched:
                # Worst-case: SL wins even if TP was also touched in the same bar.
                y_arr[t] = 0.0
                barrier_hit[t] = "SL_AND_TP_WORST_CASE" if tp_touched else "SL"
                end_times.iloc[t] = decision_times.iloc[k]
                hit = True
                break
            if tp_touched:
                y_arr[t] = 1.0
                barrier_hit[t] = "TP"
                end_times.iloc[t] = decision_times.iloc[k]
                hit = True
                break

        if not hit:
            net_ret = (closes[end_idx] / entry_price) - 1.0 - cost_rt
            y_arr[t] = 1.0 if net_ret > 0.0 else 0.0
            barrier_hit[t] = "TIME"
            end_times.iloc[t] = open_times.iloc[end_idx] + pd.Timedelta(days=1)

    return pd.DataFrame(
        {
            "y_tb": y_arr,
            "barrier_hit": barrier_hit,
            "label_end_time_utc": end_times.dt.as_unit("ns"),
        },
        index=df.index,
    )
