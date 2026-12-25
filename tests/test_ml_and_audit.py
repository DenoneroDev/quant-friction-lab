"""Additional tests for Triple-Barrier worst-case SL-first rule & all 7 Kill-Criteria."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit import evaluate_kill_criteria
from src.backtest import run_backtest
from src.config import COST_SCENARIOS, R2_REBALANCE_BAND
from src.labeling import build_triple_barrier_label
from src.strategies import strategy_meta_hyst_vol, strategy_meta_soft_vol


def test_triple_barrier_worst_case_sl_first() -> None:
    """When both TP and SL are touched in the same bar, worst-case SL MUST win (y=0)."""
    ot = pd.date_range("2024-01-01", periods=15, freq="1D", tz="UTC").as_unit("ns")
    df = pd.DataFrame(
        {
            "open_time_utc": ot,
            "decision_time_utc": (ot + pd.Timedelta(days=1)).as_unit("ns"),
            "open": [100.0] * 15,
            "high": [100.0, 120.0] + [101.0] * 13,  # Bar 1 touches TP (100 + 2.5*4 = 110)
            "low": [100.0, 90.0] + [99.0] * 13,     # Bar 1 ALSO touches SL (100 - 1.5*4 = 94)
            "close": [100.0] * 15,
        }
    )
    atr = pd.Series([4.0] * 15)
    tb = build_triple_barrier_label(df, atr, horizon_days=10, tp_mult=2.5, sl_mult=1.5)
    assert tb.loc[0, "y_tb"] == 0.0
    assert tb.loc[0, "barrier_hit"] == "SL_AND_TP_WORST_CASE"


def test_kill_criteria_pass_and_kill_paths() -> None:
    b0 = {"sharpe": 0.6, "max_drawdown_pct": -60.0, "calmar": 0.5}
    rule_30 = {"sharpe": 0.9, "cagr_pct": 25.0}
    rule_60 = {"sharpe": 0.75, "cagr_pct": 20.0}

    strong_30 = {
        "net_expectancy_eur": 250.0,
        "cagr_pct": 32.0,
        "sharpe": 1.15,
        "max_drawdown_pct": -28.0,
        "calmar": 1.14,
        "n_completed_trades": 28,
        "max_single_trade_profit_share_pct": 28.0,
    }
    strong_60 = {
        "sharpe": 0.95,
        "cagr_pct": 27.0,
    }
    res_pass = evaluate_kill_criteria(
        "ML-Test",
        strong_30,
        strong_60,
        b0,
        rule_metrics_30=rule_30,
        rule_metrics_60=rule_60,
        is_ml=True,
        fold_sharpe_wins_vs_best_rule=2,
        lookahead_passed=True,
        paper_spread_audit={"n_observations": 5, "avg_live_one_way_bps": 12.0, "assumed_one_way_bps": 15.0, "avg_cost_ratio_vs_assumption": 0.8},
    )
    assert res_pass["overall_status"] == "PASS"
    assert res_pass["failed_criteria_ids"] == []

    # Trigger kills on #1, #2, #3, #4, #5, #6, #7.
    weak_30 = {
        "net_expectancy_eur": -50.0,
        "cagr_pct": -5.0,
        "sharpe": 0.2,
        "max_drawdown_pct": -55.0,
        "calmar": -0.09,
        "n_completed_trades": 12,
        "max_single_trade_profit_share_pct": 75.0,
    }
    weak_60 = {"sharpe": -0.1}
    res_kill = evaluate_kill_criteria(
        "ML-Weak",
        weak_30,
        weak_60,
        b0,
        rule_metrics_30=rule_30,
        rule_metrics_60=rule_60,
        is_ml=True,
        fold_sharpe_wins_vs_best_rule=0,
        lookahead_passed=False,
        paper_spread_audit={"n_observations": 5, "avg_live_one_way_bps": 40.0, "assumed_one_way_bps": 15.0, "avg_cost_ratio_vs_assumption": 2.67},
    )
    assert res_kill["overall_status"] == "KILL"
    assert res_kill["failed_criteria_ids"] == [1, 2, 3, 4, 5, 6, 7]


def _make_calm_df(n: int = 40) -> pd.DataFrame:
    """Synthetic low-volatility series so clip(0.30 / rv_20, 0, 1) == 1.0 after warmup."""
    ot = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC").as_unit("ns")
    # Alternating tiny ±0.2% returns -> annualized vol ~ 3.8% << 30% -> vol_scale = 1.0.
    close = np.array([100.0 * (1.002 if i % 2 == 0 else 1.0) for i in range(n)], dtype=np.float64)
    return pd.DataFrame(
        {
            "open_time_utc": ot,
            "decision_time_utc": (ot + pd.Timedelta(days=1)).as_unit("ns"),
            "open": close,
            "close": close,
        }
    )


def test_hyst_vol_state_machine_behavior() -> None:
    """HystVol stays flat below 0.55, holds at 0.50 & 0.45, exits at 0.449 or R1==0."""
    df = _make_calm_df(35)
    r1 = pd.Series([1.0] * 35)
    p = pd.Series([0.50] * 35)
    # Warmup ends at index 20 (rv_20 requires 20 returns -> 21 closes).
    p.iloc[22] = 0.54   # below enter 0.55 -> stay flat
    p.iloc[23] = 0.55   # enter -> long (1.0)
    p.iloc[24] = 0.50   # hold inside band
    p.iloc[25] = 0.45   # hold on lower boundary (>= exit 0.45)
    p.iloc[26] = 0.449  # exit (< 0.45) -> flat
    p.iloc[27] = 0.50   # stay flat inside band
    p.iloc[28] = 0.60   # re-enter -> long
    r1.iloc[29] = 0.0   # R1 drops -> immediate flat even with p=0.95
    p.iloc[29] = 0.95
    p.iloc[30] = 0.95   # R1 back on -> re-enter

    w = strategy_meta_hyst_vol(df, r1, p)
    assert w.iloc[22] == 0.0
    assert w.iloc[23] == 1.0
    assert w.iloc[24] == 1.0
    assert w.iloc[25] == 1.0
    assert w.iloc[26] == 0.0
    assert w.iloc[27] == 0.0
    assert w.iloc[28] == 1.0
    assert w.iloc[29] == 0.0
    assert w.iloc[30] == 1.0


def test_soft_vol_scaling_min_weight_and_band() -> None:
    """SoftVol clips to [0, 1], forces R1==0 -> 0, drops <0.10 micro-weights, respects 0.10 band."""
    df = _make_calm_df(35)
    r1 = pd.Series([1.0] * 35)
    p = pd.Series([0.0] * 35)
    p.iloc[22] = 0.451  # conf = 0.005 -> < 0.10 guard -> 0.0!
    p.iloc[23] = 0.469  # conf = 0.095 -> < 0.10 guard -> 0.0!
    p.iloc[24] = 0.470  # conf = 0.100 -> allowed
    p.iloc[25] = 0.55   # conf = 0.500
    p.iloc[26] = 0.56   # conf = 0.550 (delta +0.05 <= 0.10 band -> held by backtester)
    p.iloc[27] = 0.65   # conf = 1.000
    p.iloc[28] = 0.90   # clipped to 1.0
    r1.iloc[29] = 0.0   # R1 off -> forced 0.0
    p.iloc[29] = 0.90

    w = strategy_meta_soft_vol(df, r1, p)
    assert ((w >= 0.0) & (w <= 1.0)).all()
    assert w.iloc[22] == 0.0
    assert w.iloc[23] == 0.0
    assert np.isclose(w.iloc[24], 0.10, atol=1e-12)
    assert np.isclose(w.iloc[25], 0.50, atol=1e-12)
    assert np.isclose(w.iloc[26], 0.55, atol=1e-12)
    assert np.isclose(w.iloc[27], 1.0, atol=1e-12)
    assert np.isclose(w.iloc[28], 1.0, atol=1e-12)
    assert w.iloc[29] == 0.0

    res = run_backtest(df, w, COST_SCENARIOS["A_30"], "SV_TEST", rebalance_band=R2_REBALANCE_BAND, force_zero_exit=True)
    ec = res.equity_curve.set_index("decision_time_utc")
    dt25 = df.loc[25, "decision_time_utc"]
    dt26 = df.loc[26, "decision_time_utc"]
    dt29 = df.loc[29, "decision_time_utc"]
    # Band suppresses small adjustment at bar 26, force_zero_exit closes immediately at bar 29.
    assert np.isclose(ec.loc[dt26, "executed_weight"], ec.loc[dt26, "drifted_weight_before"], atol=1e-12)
    assert ec.loc[dt29, "executed_weight"] == 0.0


def test_kill5_surfaces_whipsaw_counts_strictly() -> None:
    """Kill #5 threshold stays strictly >=20 trades while surfacing 1d / <=3d / median holding days."""
    b0 = {"sharpe": 0.7, "max_drawdown_pct": -65.0, "calmar": 0.4}
    m30 = {
        "net_expectancy_eur": 400.0,
        "cagr_pct": 28.0,
        "sharpe": 1.1,
        "max_drawdown_pct": -30.0,
        "calmar": 0.9,
        "n_completed_trades": 17,
        "n_1d_trades": 2,
        "n_le_3d_trades": 4,
        "median_holding_days": 9.5,
        "max_single_trade_profit_share_pct": 40.0,
    }
    m60 = {"sharpe": 1.0, "cagr_pct": 25.0}
    res = evaluate_kill_criteria("R2", m30, m60, b0, is_ml=False, lookahead_passed=True)
    c5 = next(c for c in res["criteria"] if c["id"] == 5)
    assert c5["status"] == "KILL"
    assert res["overall_status"] == "KILL"
    assert c5["n_1d_trades"] == 2
    assert c5["n_le_3d_trades"] == 4
    assert c5["median_holding_days"] == 9.5
    assert "1T=2" in c5["actual"] and "≤3T=4" in c5["actual"] and "Med=9.5T" in c5["actual"]
