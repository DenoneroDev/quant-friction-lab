"""Stage 0 benchmarks and Stage 1 rule-based baseline strategies + ±20% sensitivity checks.

All signals are strictly causal (row t depends solely on data <= decision_time_utc[t]).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.config import (
    COST_SCENARIOS,
    META_HYST_ENTER,
    META_HYST_EXIT,
    META_SOFT_HIGH,
    META_SOFT_LOW,
    META_SOFT_MIN_WEIGHT,
    R1_ALT_SMA_WINDOW,
    R1_HYSTERESIS,
    R1_SMA_WINDOW,
    R2_REBALANCE_BAND,
    R2_RV_WINDOW,
    R2_SIGMA_TARGET,
)


def strategy_b0_buy_and_hold(df: pd.DataFrame) -> pd.Series:
    """B0: Always 100% invested in BTC Spot (single taker entry)."""
    return pd.Series(1.0, index=df.index, dtype="float64", name="w_b0")


def strategy_b1_cash(df: pd.DataFrame) -> pd.Series:
    """B1: Always 100% Cash (0% return, 0% drawdown, 0 fees)."""
    return pd.Series(0.0, index=df.index, dtype="float64", name="w_b1")


def strategy_r1_regime_trend(
    df: pd.DataFrame,
    sma_window: int = R1_SMA_WINDOW,
    hysteresis: float = R1_HYSTERESIS,
) -> pd.Series:
    """R1: Causal Regime Trend Filter with symmetric hysteresis band.

    - Flat (0.0) while SMA is NaN.
    - Enter Long (1.0) when close_t > (1 + hysteresis) * SMA_t.
    - Exit Flat (0.0) when close_t < (1 - hysteresis) * SMA_t.
    - Otherwise hold prior weight (prevents choppy whipsaws).
    """
    close = df["close"].astype("float64")
    sma = close.rolling(window=sma_window, min_periods=sma_window).mean()

    close_arr = close.to_numpy(dtype=np.float64)
    sma_arr = sma.to_numpy(dtype=np.float64)
    w = np.zeros(len(df), dtype=np.float64)

    state = 0.0
    upper_mult = 1.0 + hysteresis
    lower_mult = 1.0 - hysteresis
    for i in range(len(df)):
        s = sma_arr[i]
        c = close_arr[i]
        if np.isnan(s) or np.isnan(c):
            state = 0.0
        elif state == 0.0 and c > upper_mult * s:
            state = 1.0
        elif state == 1.0 and c < lower_mult * s:
            state = 0.0
        w[i] = state

    return pd.Series(w, index=df.index, dtype="float64", name=f"w_r1_{sma_window}")


def _compute_vol_scale(
    df: pd.DataFrame,
    sigma_target: float = R2_SIGMA_TARGET,
    rv_window: int = R2_RV_WINDOW,
) -> np.ndarray:
    """Compute causal annualized vol-target scale clip(sigma_target / rv, 0, 1)."""
    close = df["close"].astype("float64")
    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(window=rv_window, min_periods=rv_window).std(ddof=1) * np.sqrt(365.0)
    rv_arr = rv.to_numpy(dtype=np.float64)
    raw_scale = np.zeros(len(rv_arr), dtype=np.float64)
    valid = np.isfinite(rv_arr) & (rv_arr > 1e-12)
    raw_scale[valid] = sigma_target / rv_arr[valid]
    return np.clip(raw_scale, 0.0, 1.0)


def strategy_r2_vol_target(
    df: pd.DataFrame,
    sma_window: int = R1_SMA_WINDOW,
    hysteresis: float = R1_HYSTERESIS,
    sigma_target: float = R2_SIGMA_TARGET,
    rv_window: int = R2_RV_WINDOW,
) -> pd.Series:
    """R2: Volatility-Targeted Trend.

    w_t = clip(sigma_target / rv_20_t, 0, 1) if R1_t == 1 else 0.
    Must be evaluated in backtest with rebalance_band = R2_REBALANCE_BAND (0.10).
    """
    r1 = strategy_r1_regime_trend(df, sma_window=sma_window, hysteresis=hysteresis)
    clipped = _compute_vol_scale(df, sigma_target=sigma_target, rv_window=rv_window)
    w = np.where(r1.to_numpy() > 0.5, clipped, 0.0)
    return pd.Series(w, index=df.index, dtype="float64", name="w_r2")


def strategy_meta_hyst_vol(
    df: pd.DataFrame,
    r1_signal: pd.Series,
    p_pred: pd.Series,
    enter_tau: float = META_HYST_ENTER,
    exit_tau: float = META_HYST_EXIT,
    sigma_target: float = R2_SIGMA_TARGET,
    rv_window: int = R2_RV_WINDOW,
) -> pd.Series:
    """Causal hysteresis meta-gate × R2 volatility-targeted sizing.

    State machine g_t in {0, 1}, carried forward continuously (no artificial reset):
    - If R1_t <= 0.5 or R1_t / p_t non-finite -> g_t = 0.0 (immediate flat).
    - If g_{t-1} == 0.0 and p_t >= enter_tau -> g_t = 1.0.
    - If g_{t-1} == 1.0 and p_t < exit_tau -> g_t = 0.0.
    - Otherwise hold prior g_{t-1}.
    Output weight: w_t = g_t * clip(sigma_target / rv_window_t, 0.0, 1.0).
    """
    if exit_tau > enter_tau:
        raise ValueError(f"exit_tau ({exit_tau}) must be <= enter_tau ({enter_tau})")
    if len(r1_signal) != len(df) or len(p_pred) != len(df):
        raise ValueError("r1_signal and p_pred must match df length")

    r1_arr = pd.Series(r1_signal).reset_index(drop=True).to_numpy(dtype=np.float64)
    p_arr = pd.Series(p_pred).reset_index(drop=True).to_numpy(dtype=np.float64)
    vol_scale = _compute_vol_scale(df, sigma_target=sigma_target, rv_window=rv_window)

    n = len(df)
    w = np.zeros(n, dtype=np.float64)
    g = 0.0
    for i in range(n):
        r = r1_arr[i]
        p = p_arr[i]
        if (not np.isfinite(r)) or r <= 0.5 or (not np.isfinite(p)):
            g = 0.0
        elif g == 0.0 and p >= enter_tau:
            g = 1.0
        elif g == 1.0 and p < exit_tau:
            g = 0.0
        w[i] = g * vol_scale[i]

    return pd.Series(w, index=df.index, dtype="float64", name="w_meta_hyst_vol")


def strategy_meta_soft_vol(
    df: pd.DataFrame,
    r1_signal: pd.Series,
    p_pred: pd.Series,
    low_tau: float = META_SOFT_LOW,
    high_tau: float = META_SOFT_HIGH,
    sigma_target: float = R2_SIGMA_TARGET,
    rv_window: int = R2_RV_WINDOW,
    min_weight: float = META_SOFT_MIN_WEIGHT,
) -> pd.Series:
    """Causal linear confidence ramp × R2 volatility-targeted sizing.

    conf_t = clip((p_t - low_tau) / (high_tau - low_tau), 0.0, 1.0)
    raw_w  = conf_t * vol_scale_t if R1_t > 0.5 else 0.0
    Micro-position guard: w_t = raw_w if raw_w >= min_weight else 0.0
    """
    if high_tau <= low_tau:
        raise ValueError(f"high_tau ({high_tau}) must be > low_tau ({low_tau})")
    if len(r1_signal) != len(df) or len(p_pred) != len(df):
        raise ValueError("r1_signal and p_pred must match df length")

    r1_arr = pd.Series(r1_signal).reset_index(drop=True).to_numpy(dtype=np.float64)
    p_arr = pd.Series(p_pred).reset_index(drop=True).to_numpy(dtype=np.float64)
    vol_scale = _compute_vol_scale(df, sigma_target=sigma_target, rv_window=rv_window)

    conf = np.zeros(len(df), dtype=np.float64)
    finite_p = np.isfinite(p_arr)
    conf[finite_p] = np.clip((p_arr[finite_p] - low_tau) / (high_tau - low_tau), 0.0, 1.0)

    r1_on = np.isfinite(r1_arr) & (r1_arr > 0.5)
    raw_w = np.where(r1_on, conf * vol_scale, 0.0)
    w = np.where(raw_w >= min_weight - 1e-12, raw_w, 0.0)
    return pd.Series(w, index=df.index, dtype="float64", name="w_meta_soft_vol")


def _summarize_plateau(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    def_row = next((r for r in rows if r.get("is_default")), rows[len(rows) // 2])
    sh30 = [float(r["sharpe_30"]) for r in rows]
    sh60 = [float(r["sharpe_60"]) for r in rows]
    d30 = float(def_row["sharpe_30"])
    d60 = float(def_row["sharpe_60"])
    min60 = min(sh60)
    return {
        "default_sharpe_30": round(d30, 4),
        "min_sharpe_30": round(min(sh30), 4),
        "max_sharpe_30": round(max(sh30), 4),
        "default_sharpe_60": round(d60, 4),
        "min_sharpe_60": round(min60, 4),
        "max_sharpe_60": round(max(sh60), 4),
        "min_to_default_ratio_60": round(min60 / d60, 4) if d60 > 1e-12 else 0.0,
    }


def run_sensitivity_suite(
    df_dev: pd.DataFrame,
    eval_start: str,
    eval_end: str,
    meta_predictions: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Run controlled ±20% parameter plateau checks (no blind grid search!)."""
    out: Dict[str, Any] = {}

    # 1. R1 SMA length ±20% around 50 -> [40, 45, 50, 55, 60]
    r1_sma_grid = [40, 45, 50, 55, 60]
    r1_sma_rows: List[Dict[str, Any]] = []
    for n in r1_sma_grid:
        w = strategy_r1_regime_trend(df_dev, sma_window=n, hysteresis=R1_HYSTERESIS)
        res30 = run_backtest(df_dev, w, COST_SCENARIOS["A_30"], f"R1_SMA{n}", eval_start=eval_start, eval_end=eval_end)
        res60 = run_backtest(df_dev, w, COST_SCENARIOS["B_60"], f"R1_SMA{n}", eval_start=eval_start, eval_end=eval_end)
        r1_sma_rows.append(
            {
                "param_value": n,
                "is_default": n == R1_SMA_WINDOW,
                "sharpe_30": res30.metrics["sharpe"],
                "cagr_30": res30.metrics["cagr_pct"],
                "max_dd_30": res30.metrics["max_drawdown_pct"],
                "sharpe_60": res60.metrics["sharpe"],
                "cagr_60": res60.metrics["cagr_pct"],
                "trades": res30.metrics["n_completed_trades"],
            }
        )
    out["r1_sma_window"] = {
        "label": "R1: SMA-Länge (±20 % um 50)",
        "param_name": "sma_window",
        "rows": r1_sma_rows,
        "plateau": _summarize_plateau(r1_sma_rows),
    }

    # 2. R1 Hysteresis ±20% + 0% reference -> [0.0, 0.008, 0.010, 0.012]
    hyst_grid = [0.0, 0.008, 0.010, 0.012]
    r1_hyst_rows: List[Dict[str, Any]] = []
    for h in hyst_grid:
        w = strategy_r1_regime_trend(df_dev, sma_window=R1_SMA_WINDOW, hysteresis=h)
        res30 = run_backtest(df_dev, w, COST_SCENARIOS["A_30"], f"R1_H{h}", eval_start=eval_start, eval_end=eval_end)
        res60 = run_backtest(df_dev, w, COST_SCENARIOS["B_60"], f"R1_H{h}", eval_start=eval_start, eval_end=eval_end)
        r1_hyst_rows.append(
            {
                "param_value": round(h * 100.0, 2),
                "is_default": abs(h - R1_HYSTERESIS) < 1e-9,
                "sharpe_30": res30.metrics["sharpe"],
                "cagr_30": res30.metrics["cagr_pct"],
                "max_dd_30": res30.metrics["max_drawdown_pct"],
                "sharpe_60": res60.metrics["sharpe"],
                "cagr_60": res60.metrics["cagr_pct"],
                "trades": res30.metrics["n_completed_trades"],
            }
        )
    out["r1_hysteresis_pct"] = {
        "label": "R1: Hysterese-Band in % (0 % Vergleich + ±20 % um 1.0 %)",
        "param_name": "hysteresis_pct",
        "rows": r1_hyst_rows,
        "plateau": _summarize_plateau(r1_hyst_rows),
    }

    # 3. R2 sigma_target ±20% around 0.30 -> [0.24, 0.27, 0.30, 0.33, 0.36]
    sigma_grid = [0.24, 0.27, 0.30, 0.33, 0.36]
    r2_rows: List[Dict[str, Any]] = []
    for s in sigma_grid:
        w = strategy_r2_vol_target(df_dev, sma_window=R1_SMA_WINDOW, hysteresis=R1_HYSTERESIS, sigma_target=s)
        res30 = run_backtest(
            df_dev, w, COST_SCENARIOS["A_30"], f"R2_S{s}", rebalance_band=R2_REBALANCE_BAND,
            eval_start=eval_start, eval_end=eval_end,
        )
        res60 = run_backtest(
            df_dev, w, COST_SCENARIOS["B_60"], f"R2_S{s}", rebalance_band=R2_REBALANCE_BAND,
            eval_start=eval_start, eval_end=eval_end,
        )
        r2_rows.append(
            {
                "param_value": round(s * 100.0, 1),
                "is_default": abs(s - R2_SIGMA_TARGET) < 1e-9,
                "sharpe_30": res30.metrics["sharpe"],
                "cagr_30": res30.metrics["cagr_pct"],
                "max_dd_30": res30.metrics["max_drawdown_pct"],
                "sharpe_60": res60.metrics["sharpe"],
                "cagr_60": res60.metrics["cagr_pct"],
                "trades": res30.metrics["n_completed_trades"],
            }
        )
    out["r2_sigma_target_pct"] = {
        "label": "R2: Ziel-Volatilität σ_target in % (±20 % um 30 %)",
        "param_name": "sigma_target_pct",
        "rows": r2_rows,
        "plateau": _summarize_plateau(r2_rows),
    }

    # 4. Fair common threshold grid (±0.10 around 0.55) for Meta-Labeling & structured variants.
    if meta_predictions:
        tau_grid = [0.45, 0.50, 0.55, 0.60, 0.65]
        for model_key, pred_df in meta_predictions.items():
            if pred_df is None or pred_df.empty:
                continue
            merged = df_dev[["open_time_utc", "decision_time_utc", "open", "close"]].merge(
                pred_df[["decision_time_utc", "r1_signal", "p_pred"]],
                on="decision_time_utc",
                how="left",
            )
            tau_rows: List[Dict[str, Any]] = []
            for tau in tau_grid:
                w = np.where(
                    (merged["r1_signal"].fillna(0.0) > 0.5) & (merged["p_pred"].fillna(-1.0) >= tau),
                    1.0,
                    0.0,
                )
                w_s = pd.Series(w, index=merged.index, dtype="float64")
                res30 = run_backtest(merged, w_s, COST_SCENARIOS["A_30"], f"{model_key}_tau{tau}", eval_start=eval_start, eval_end=eval_end)
                res60 = run_backtest(merged, w_s, COST_SCENARIOS["B_60"], f"{model_key}_tau{tau}", eval_start=eval_start, eval_end=eval_end)
                tau_rows.append(
                    {
                        "param_value": tau,
                        "is_default": abs(tau - 0.55) < 1e-9,
                        "sharpe_30": res30.metrics["sharpe"],
                        "cagr_30": res30.metrics["cagr_pct"],
                        "max_dd_30": res30.metrics["max_drawdown_pct"],
                        "sharpe_60": res60.metrics["sharpe"],
                        "cagr_60": res60.metrics["cagr_pct"],
                        "trades": res30.metrics["n_completed_trades"],
                    }
                )
            out[f"tau_{model_key}"] = {
                "label": f"{model_key}: Schwelle τ (±0.10 um 0.55)",
                "param_name": "tau",
                "rows": tau_rows,
                "plateau": _summarize_plateau(tau_rows),
            }

            if model_key == "ML-LogReg-A":
                r1_m = merged["r1_signal"].fillna(0.0)
                p_m = merged["p_pred"]

                # 4a. HystVol threshold shift (fixed width Δ=0.10, same ±0.10 center shift)
                hyst_pairs = [(0.45, 0.35), (0.50, 0.40), (0.55, 0.45), (0.60, 0.50), (0.65, 0.55)]
                hv_rows: List[Dict[str, Any]] = []
                for ent, ext in hyst_pairs:
                    w_hv = strategy_meta_hyst_vol(merged, r1_m, p_m, enter_tau=ent, exit_tau=ext, sigma_target=R2_SIGMA_TARGET)
                    r30 = run_backtest(merged, w_hv, COST_SCENARIOS["A_30"], f"HV_{ent}_{ext}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    r60 = run_backtest(merged, w_hv, COST_SCENARIOS["B_60"], f"HV_{ent}_{ext}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    hv_rows.append(
                        {
                            "param_value": f"{ent:.2f}/{ext:.2f}",
                            "is_default": abs(ent - META_HYST_ENTER) < 1e-9,
                            "sharpe_30": r30.metrics["sharpe"],
                            "cagr_30": r30.metrics["cagr_pct"],
                            "max_dd_30": r30.metrics["max_drawdown_pct"],
                            "sharpe_60": r60.metrics["sharpe"],
                            "cagr_60": r60.metrics["cagr_pct"],
                            "trades": r30.metrics["n_completed_trades"],
                        }
                    )
                out["hystvol_threshold"] = {
                    "label": "ML-LogReg-A-HystVol: Enter/Exit (±0.10, Breite Δ=0.10)",
                    "param_name": "enter/exit",
                    "rows": hv_rows,
                    "plateau": _summarize_plateau(hv_rows),
                }

                # 4b. HystVol sigma_target ±20%
                hv_sig_rows: List[Dict[str, Any]] = []
                for s in sigma_grid:
                    w_hv = strategy_meta_hyst_vol(merged, r1_m, p_m, enter_tau=META_HYST_ENTER, exit_tau=META_HYST_EXIT, sigma_target=s)
                    r30 = run_backtest(merged, w_hv, COST_SCENARIOS["A_30"], f"HV_S{s}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    r60 = run_backtest(merged, w_hv, COST_SCENARIOS["B_60"], f"HV_S{s}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    hv_sig_rows.append(
                        {
                            "param_value": round(s * 100.0, 1),
                            "is_default": abs(s - R2_SIGMA_TARGET) < 1e-9,
                            "sharpe_30": r30.metrics["sharpe"],
                            "cagr_30": r30.metrics["cagr_pct"],
                            "max_dd_30": r30.metrics["max_drawdown_pct"],
                            "sharpe_60": r60.metrics["sharpe"],
                            "cagr_60": r60.metrics["cagr_pct"],
                            "trades": r30.metrics["n_completed_trades"],
                        }
                    )
                out["hystvol_sigma_target_pct"] = {
                    "label": "ML-LogReg-A-HystVol: σ_target in % (±20 % um 30 %)",
                    "param_name": "sigma_target_pct",
                    "rows": hv_sig_rows,
                    "plateau": _summarize_plateau(hv_sig_rows),
                }

                # 4c. SoftVol ramp center shift (fixed width 0.20, same ±0.10 center shift)
                sv_rows: List[Dict[str, Any]] = []
                for center in tau_grid:
                    lo = round(center - 0.10, 4)
                    hi = round(center + 0.10, 4)
                    w_sv = strategy_meta_soft_vol(merged, r1_m, p_m, low_tau=lo, high_tau=hi, sigma_target=R2_SIGMA_TARGET)
                    r30 = run_backtest(merged, w_sv, COST_SCENARIOS["A_30"], f"SV_{lo}_{hi}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    r60 = run_backtest(merged, w_sv, COST_SCENARIOS["B_60"], f"SV_{lo}_{hi}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    sv_rows.append(
                        {
                            "param_value": f"{center:.2f} ({lo:.2f}–{hi:.2f})",
                            "is_default": abs(center - 0.55) < 1e-9,
                            "sharpe_30": r30.metrics["sharpe"],
                            "cagr_30": r30.metrics["cagr_pct"],
                            "max_dd_30": r30.metrics["max_drawdown_pct"],
                            "sharpe_60": r60.metrics["sharpe"],
                            "cagr_60": r60.metrics["cagr_pct"],
                            "trades": r30.metrics["n_completed_trades"],
                        }
                    )
                out["softvol_center"] = {
                    "label": "ML-LogReg-A-SoftVol: Rampe-Zentrum (±0.10, Breite 0.20)",
                    "param_name": "ramp_center",
                    "rows": sv_rows,
                    "plateau": _summarize_plateau(sv_rows),
                }

                # 4d. SoftVol sigma_target ±20%
                sv_sig_rows: List[Dict[str, Any]] = []
                for s in sigma_grid:
                    w_sv = strategy_meta_soft_vol(merged, r1_m, p_m, low_tau=META_SOFT_LOW, high_tau=META_SOFT_HIGH, sigma_target=s)
                    r30 = run_backtest(merged, w_sv, COST_SCENARIOS["A_30"], f"SV_S{s}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    r60 = run_backtest(merged, w_sv, COST_SCENARIOS["B_60"], f"SV_S{s}", rebalance_band=R2_REBALANCE_BAND, eval_start=eval_start, eval_end=eval_end)
                    sv_sig_rows.append(
                        {
                            "param_value": round(s * 100.0, 1),
                            "is_default": abs(s - R2_SIGMA_TARGET) < 1e-9,
                            "sharpe_30": r30.metrics["sharpe"],
                            "cagr_30": r30.metrics["cagr_pct"],
                            "max_dd_30": r30.metrics["max_drawdown_pct"],
                            "sharpe_60": r60.metrics["sharpe"],
                            "cagr_60": r60.metrics["cagr_pct"],
                            "trades": r30.metrics["n_completed_trades"],
                        }
                    )
                out["softvol_sigma_target_pct"] = {
                    "label": "ML-LogReg-A-SoftVol: σ_target in % (±20 % um 30 %)",
                    "param_name": "sigma_target_pct",
                    "rows": sv_sig_rows,
                    "plateau": _summarize_plateau(sv_sig_rows),
                }

    return out


def compute_strategy_weights_map(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Return Stage 0 & Stage 1 rule weights aligned with df."""
    return {
        "B0": strategy_b0_buy_and_hold(df),
        "B1": strategy_b1_cash(df),
        "R1": strategy_r1_regime_trend(df, sma_window=R1_SMA_WINDOW, hysteresis=R1_HYSTERESIS),
        "R1_SMA100": strategy_r1_regime_trend(df, sma_window=R1_ALT_SMA_WINDOW, hysteresis=R1_HYSTERESIS),
        "R2": strategy_r2_vol_target(
            df,
            sma_window=R1_SMA_WINDOW,
            hysteresis=R1_HYSTERESIS,
            sigma_target=R2_SIGMA_TARGET,
            rv_window=R2_RV_WINDOW,
        ),
    }
