"""Phase 3 headless development research pipeline for Quant Friction Lab v2.

Strictly excludes Holdout (>= 2025-01-01). Executes all 7 pre-registered strategies
across Track 1 (2005–2024 US proxies) and Track 2 (2018–2024 EUR products + BTC),
Option 1 (Flatex AT) & Option 2 (IBKR + Kraken Pro) across 10k / 25k / 50k EUR,
zero-cash-interest stress, 1D-OAT sensitivity, stationary block bootstrap,
AT-KESt after-tax compounding, and all 8 Kill-Criteria.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

from src.v2.audit import evaluate_v2_kill_criteria, select_holdout_candidate
from src.v2.backtest import (
    V2BacktestResult,
    run_cash_benchmark,
    run_static_buy_and_hold,
    run_v2_backtest,
    run_vol_matched_buy_and_hold,
)
from src.v2.config import (
    CAPITAL_LEVELS_EUR,
    COST_CONFIGS,
    DEFAULT_BUCKETS_TRACK1,
    DEFAULT_BUCKETS_TRACK2,
    DEFAULT_CAPITAL_EUR,
    DEFAULT_DELTA_BAND,
    DEFAULT_HORIZONS,
    DEFAULT_HYSTERESIS,
    DEFAULT_SIGMA_TARGET,
    EQUAL_BUCKETS_TRACK2,
    SINGLE_HORIZON_M1,
    STRATEGY_LABELS_V2,
    TRACK1_ASSETS,
    TRACK1_DEV_END,
    TRACK1_DEV_START,
    TRACK2_ASSETS,
    TRACK2_DEV_END,
    TRACK2_DEV_START,
    V1_R2_REBALANCE_BAND,
    V2_DEV_SUMMARY_PATH,
    V2_TRACK1_CURVES_PATH,
    V2_TRACK2_CURVES_PATH,
    W_MAX_EQUAL_TRACK2,
    W_MAX_TRACK1,
    W_MAX_TRACK2,
    ensure_v2_directories,
)
from src.v2.fetch_data import load_rates_estr, load_track1_panel, load_track2_panel
from src.v2.signals import compute_portfolio_target_weights, compute_v1_r2_btc_weights
from src.v2.validation import (
    REGIMES_TRACK1,
    REGIMES_TRACK2,
    compute_regime_breakdown,
    run_oat_sensitivity,
    stationary_block_bootstrap,
)

logger = logging.getLogger(__name__)


def _res_to_summary(res: V2BacktestResult, regimes: List[tuple[str, str, str, str]]) -> Dict[str, Any]:
    return {
        "metrics": res.metrics,
        "asset_pnl_eur": res.asset_pnl_eur,
        "stress_tail_corr": res.stress_tail_corr,
        "regimes": compute_regime_breakdown(res.daily_curve, regimes),
    }


def run_v2_development_research() -> Dict[str, Any]:
    """Run complete pre-registered Phase 3 evaluation strictly on < 2025-01-01."""
    ensure_v2_directories()
    rates = load_rates_estr(dev_only=True)
    t1_panel = load_track1_panel(dev_only=True)
    t2_panel = load_track2_panel(dev_only=True)

    # Safety assertions: ZERO Holdout rows permitted in Phase 3.
    assert (t1_panel["trade_date"] < "2025-01-01").all()
    assert (t2_panel["trade_date"] < "2025-01-01").all()

    logger.info("Running Track 1 (US proxies, %s..%s, Option 1 @ 10k EUR) ...", TRACK1_DEV_START, TRACK1_DEV_END)
    t1_results: Dict[str, Dict[str, V2BacktestResult]] = {}
    t1_oat: Dict[str, Dict[str, Any]] = {}

    w_t1_m1, s_t1_m1, _ = compute_portfolio_target_weights(
        t1_panel, TRACK1_ASSETS, horizons=SINGLE_HORIZON_M1, hysteresis=DEFAULT_HYSTERESIS,
        buckets=DEFAULT_BUCKETS_TRACK1, sigma_target=DEFAULT_SIGMA_TARGET, w_max=W_MAX_TRACK1,
    )
    w_t1_m2, s_t1_m2, _ = compute_portfolio_target_weights(
        t1_panel, TRACK1_ASSETS, horizons=DEFAULT_HORIZONS, hysteresis=DEFAULT_HYSTERESIS,
        buckets=DEFAULT_BUCKETS_TRACK1, sigma_target=DEFAULT_SIGMA_TARGET, w_max=W_MAX_TRACK1,
    )

    for scen in ("A", "B"):
        cc = COST_CONFIGS[("option1_flatex", scen)]
        m1_r = run_v2_backtest(t1_panel, rates, TRACK1_ASSETS, w_t1_m1, s_t1_m1, cc, "M1", TRACK1_DEV_START, TRACK1_DEV_END, DEFAULT_CAPITAL_EUR, DEFAULT_DELTA_BAND)
        m2_r = run_v2_backtest(t1_panel, rates, TRACK1_ASSETS, w_t1_m2, s_t1_m2, cc, "M2", TRACK1_DEV_START, TRACK1_DEV_END, DEFAULT_CAPITAL_EUR, DEFAULT_DELTA_BAND)
        b0a_r = run_static_buy_and_hold(t1_panel, rates, TRACK1_ASSETS, DEFAULT_BUCKETS_TRACK1, cc, TRACK1_DEV_START, TRACK1_DEV_END, DEFAULT_CAPITAL_EUR)
        b0b_r = run_vol_matched_buy_and_hold(t1_panel, rates, TRACK1_ASSETS, DEFAULT_BUCKETS_TRACK1, m2_r.metrics["ann_vol_pct"], cc, TRACK1_DEV_START, TRACK1_DEV_END, DEFAULT_CAPITAL_EUR)
        b1_r = run_cash_benchmark(t1_panel, rates, TRACK1_ASSETS, TRACK1_DEV_START, TRACK1_DEV_END, DEFAULT_CAPITAL_EUR)
        t1_results[scen] = {"B0a": b0a_r, "B0b": b0b_r, "B1": b1_r, "M1": m1_r, "M2": m2_r}

    # Zero-cash-rate stress on Track 1 M2 (Option 1 A)
    t1_m2_zero_cash = run_v2_backtest(
        t1_panel, rates, TRACK1_ASSETS, w_t1_m2, s_t1_m2,
        COST_CONFIGS[("option1_flatex", "A")], "M2_zero_cash",
        TRACK1_DEV_START, TRACK1_DEV_END, DEFAULT_CAPITAL_EUR, DEFAULT_DELTA_BAND, cash_rate_mode="zero",
    )

    for cid, hs in (("M1", SINGLE_HORIZON_M1), ("M2", DEFAULT_HORIZONS)):
        t1_oat[cid] = run_oat_sensitivity(
            t1_panel, rates, TRACK1_ASSETS, hs, DEFAULT_BUCKETS_TRACK1, W_MAX_TRACK1,
            TRACK1_DEV_START, TRACK1_DEV_END, venue_mode="option1_flatex", initial_capital=DEFAULT_CAPITAL_EUR, strategy_id=cid,
        )

    logger.info("Running Track 2 (EUR products + BTC, %s..%s, Option 1 @ 10k EUR) ...", TRACK2_DEV_START, TRACK2_DEV_END)
    t2_results: Dict[str, Dict[str, V2BacktestResult]] = {}
    t2_oat: Dict[str, Dict[str, Any]] = {}

    w_t2_r2, s_t2_r2, _ = compute_v1_r2_btc_weights(t2_panel)
    w_t2_m1, s_t2_m1, _ = compute_portfolio_target_weights(
        t2_panel, TRACK2_ASSETS, horizons=SINGLE_HORIZON_M1, hysteresis=DEFAULT_HYSTERESIS,
        buckets=DEFAULT_BUCKETS_TRACK2, sigma_target=DEFAULT_SIGMA_TARGET, w_max=W_MAX_TRACK2,
    )
    w_t2_m2, s_t2_m2, _ = compute_portfolio_target_weights(
        t2_panel, TRACK2_ASSETS, horizons=DEFAULT_HORIZONS, hysteresis=DEFAULT_HYSTERESIS,
        buckets=DEFAULT_BUCKETS_TRACK2, sigma_target=DEFAULT_SIGMA_TARGET, w_max=W_MAX_TRACK2,
    )
    w_t2_m3, s_t2_m3, _ = compute_portfolio_target_weights(
        t2_panel, TRACK2_ASSETS, horizons=DEFAULT_HORIZONS, hysteresis=DEFAULT_HYSTERESIS,
        buckets=EQUAL_BUCKETS_TRACK2, sigma_target=DEFAULT_SIGMA_TARGET, w_max=W_MAX_EQUAL_TRACK2,
    )

    for scen in ("A", "B"):
        cc = COST_CONFIGS[("option1_flatex", scen)]
        r2_r = run_v2_backtest(t2_panel, rates, TRACK2_ASSETS, w_t2_r2, s_t2_r2, cc, "v1-R2", TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR, V1_R2_REBALANCE_BAND)
        m1_r = run_v2_backtest(t2_panel, rates, TRACK2_ASSETS, w_t2_m1, s_t2_m1, cc, "M1", TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR, DEFAULT_DELTA_BAND)
        m2_r = run_v2_backtest(t2_panel, rates, TRACK2_ASSETS, w_t2_m2, s_t2_m2, cc, "M2", TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR, DEFAULT_DELTA_BAND)
        m3_r = run_v2_backtest(t2_panel, rates, TRACK2_ASSETS, w_t2_m3, s_t2_m3, cc, "M3", TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR, DEFAULT_DELTA_BAND)
        b0a_r = run_static_buy_and_hold(t2_panel, rates, TRACK2_ASSETS, DEFAULT_BUCKETS_TRACK2, cc, TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR)
        b0b_r = run_vol_matched_buy_and_hold(t2_panel, rates, TRACK2_ASSETS, DEFAULT_BUCKETS_TRACK2, m2_r.metrics["ann_vol_pct"], cc, TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR)
        b1_r = run_cash_benchmark(t2_panel, rates, TRACK2_ASSETS, TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR)
        t2_results[scen] = {"B0a": b0a_r, "B0b": b0b_r, "B1": b1_r, "v1-R2": r2_r, "M1": m1_r, "M2": m2_r, "M3": m3_r}

    # Zero-cash-rate stress on Track 2 M2 (Option 1 A)
    t2_m2_zero_cash = run_v2_backtest(
        t2_panel, rates, TRACK2_ASSETS, w_t2_m2, s_t2_m2,
        COST_CONFIGS[("option1_flatex", "A")], "M2_zero_cash",
        TRACK2_DEV_START, TRACK2_DEV_END, DEFAULT_CAPITAL_EUR, DEFAULT_DELTA_BAND, cash_rate_mode="zero",
    )

    for cid, hs, bkts, wmx in (
        ("M1", SINGLE_HORIZON_M1, DEFAULT_BUCKETS_TRACK2, W_MAX_TRACK2),
        ("M2", DEFAULT_HORIZONS, DEFAULT_BUCKETS_TRACK2, W_MAX_TRACK2),
        ("M3", DEFAULT_HORIZONS, EQUAL_BUCKETS_TRACK2, W_MAX_EQUAL_TRACK2),
    ):
        t2_oat[cid] = run_oat_sensitivity(
            t2_panel, rates, TRACK2_ASSETS, hs, bkts, wmx,
            TRACK2_DEV_START, TRACK2_DEV_END, venue_mode="option1_flatex", initial_capital=DEFAULT_CAPITAL_EUR, strategy_id=cid,
        )

    # Capital scaling & Venue comparison (Option 1 vs Option 2 across 10k / 25k / 50k EUR on M2 & M3)
    logger.info("Running capital scaling (10k / 25k / 50k EUR) & Option 1 vs Option 2 comparison ...")
    scaling_matrix: Dict[str, Any] = {}
    for vmode in ("option1_flatex", "option2_ibkr_kraken"):
        scaling_matrix[vmode] = {}
        for cap in CAPITAL_LEVELS_EUR:
            cap_key = f"{int(cap)}"
            scaling_matrix[vmode][cap_key] = {}
            for cid, wm, sm in (("M2", w_t2_m2, s_t2_m2), ("M3", w_t2_m3, s_t2_m3)):
                ra = run_v2_backtest(t2_panel, rates, TRACK2_ASSETS, wm, sm, COST_CONFIGS[(vmode, "A")], cid, TRACK2_DEV_START, TRACK2_DEV_END, cap, DEFAULT_DELTA_BAND)
                rb = run_v2_backtest(t2_panel, rates, TRACK2_ASSETS, wm, sm, COST_CONFIGS[(vmode, "B")], cid, TRACK2_DEV_START, TRACK2_DEV_END, cap, DEFAULT_DELTA_BAND)
                scaling_matrix[vmode][cap_key][cid] = {
                    "A": ra.metrics,
                    "B": rb.metrics,
                }

    # Block-bootstrap 95% CIs for M2 (Track 1 & Track 2)
    logger.info("Running stationary block bootstrap (block=20, n=5000) ...")
    bs_t1_m2 = stationary_block_bootstrap(t1_results["A"]["M2"].daily_curve, t1_results["A"]["B0b"].daily_curve)
    bs_t2_m2 = stationary_block_bootstrap(t2_results["A"]["M2"].daily_curve, t2_results["A"]["B0b"].daily_curve)
    bs_t2_m3 = stationary_block_bootstrap(t2_results["A"]["M3"].daily_curve, t2_results["A"]["B0b"].daily_curve)

    # Evaluate all 8 Kill-Criteria
    # (M3 uses Track 1 M2 as proxy? No — M3 is equal-buckets Track 2 ablation; run Track 1 with equal 50/50 = same as M2 on Track 1!)
    kill_audits: Dict[str, Any] = {}
    for cid in ("M1", "M2", "M3", "v1-R2"):
        if cid == "v1-R2":
            kill_audits[cid] = evaluate_v2_kill_criteria(
                candidate_id=cid,
                t1_a=None, t1_b=None, t1_b0a_a=None, t1_b0b_a=None, t1_oat=None,
                t2_a=t2_results["A"][cid].metrics,
                t2_b=t2_results["B"][cid].metrics,
                t2_b0a_a=t2_results["A"]["B0a"].metrics,
                t2_b0b_a=t2_results["A"]["B0b"].metrics,
                t2_oat=None,
            )
        else:
            t1_key = "M2" if cid == "M3" else cid
            kill_audits[cid] = evaluate_v2_kill_criteria(
                candidate_id=cid,
                t1_a=t1_results["A"][t1_key].metrics,
                t1_b=t1_results["B"][t1_key].metrics,
                t1_b0a_a=t1_results["A"]["B0a"].metrics,
                t1_b0b_a=t1_results["A"]["B0b"].metrics,
                t1_oat=t1_oat[t1_key],
                t2_a=t2_results["A"][cid].metrics,
                t2_b=t2_results["B"][cid].metrics,
                t2_b0a_a=t2_results["A"]["B0a"].metrics,
                t2_b0b_a=t2_results["A"]["B0b"].metrics,
                t2_oat=t2_oat[cid],
            )

    # For selection rule, map M3's Track 1 score to M2 (identical 2-asset 50/50 portfolio).
    oat_t1_for_sel = {"M1": t1_oat["M1"], "M2": t1_oat["M2"], "M3": t1_oat["M2"]}
    selection = select_holdout_candidate(kill_audits, oat_t1_for_sel, t2_oat)

    # Persist compact daily curves for later inspection
    t1_c_frames = []
    for scen in ("A", "B"):
        for sid, res in t1_results[scen].items():
            dc = res.daily_curve.copy()
            dc["strategy_id"] = sid
            dc["scenario"] = scen
            t1_c_frames.append(dc)
    pd.concat(t1_c_frames, ignore_index=True).to_parquet(V2_TRACK1_CURVES_PATH, index=False)

    t2_c_frames = []
    for scen in ("A", "B"):
        for sid, res in t2_results[scen].items():
            dc = res.daily_curve.copy()
            dc["strategy_id"] = sid
            dc["scenario"] = scen
            t2_c_frames.append(dc)
    pd.concat(t2_c_frames, ignore_index=True).to_parquet(V2_TRACK2_CURVES_PATH, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_excluded": True,
        "holdout_start_date": "2025-01-01",
        "cross_generation_in_sample_note": "BTC 2018–2024 influenced v2 architecture via v1; true OOS is 2025+ holdout & live paper only.",
        "experiment_count": {"strategies_registered": 7, "oat_axes_per_candidate": 4},
        "strategy_labels": STRATEGY_LABELS_V2,
        "track1_us_proxy": {
            "window": f"{TRACK1_DEV_START}..{TRACK1_DEV_END}",
            "venue": "option1_flatex",
            "capital_eur": DEFAULT_CAPITAL_EUR,
            "strategies": {scen: {sid: _res_to_summary(res, REGIMES_TRACK1) for sid, res in grp.items()} for scen, grp in t1_results.items()},
            "m2_zero_cash_stress": t1_m2_zero_cash.metrics,
            "oat_sensitivity": t1_oat,
            "bootstrap_m2": bs_t1_m2,
        },
        "track2_eur": {
            "window": f"{TRACK2_DEV_START}..{TRACK2_DEV_END}",
            "venue": "option1_flatex",
            "capital_eur": DEFAULT_CAPITAL_EUR,
            "cross_generation_in_sample": True,
            "strategies": {scen: {sid: _res_to_summary(res, REGIMES_TRACK2) for sid, res in grp.items()} for scen, grp in t2_results.items()},
            "m2_zero_cash_stress": t2_m2_zero_cash.metrics,
            "oat_sensitivity": t2_oat,
            "bootstrap_m2": bs_t2_m2,
            "bootstrap_m3": bs_t2_m3,
        },
        "capital_and_venue_scaling": scaling_matrix,
        "kill_audits": kill_audits,
        "holdout_selection": selection,
    }
    V2_DEV_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved v2 Phase 3 summary to %s", V2_DEV_SUMMARY_PATH)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_v2_development_research()
    print("\n=== TRACK 1 (2005–2024 US Proxys, Option 1 @ 10k EUR, Scenario A / B) ===")
    for sid, ra in out["track1_us_proxy"]["strategies"]["A"].items():
        ma = ra["metrics"]
        mb = out["track1_us_proxy"]["strategies"]["B"][sid]["metrics"]
        print(f"{sid:6s} | CAGR: {ma['cagr_pre_pct']:+5.2f}% / {mb['cagr_pre_pct']:+5.2f}% | ExSh: {ma['excess_sharpe']:+5.3f} / {mb['excess_sharpe']:+5.3f} | MaxDD: {ma['max_drawdown_pct']:6.2f}% | TaxCAGR: {ma['cagr_after_tax_pct']:+5.2f}% | Ep: {ma['n_episodes']:2d} | DragA/B: {ma['total_cost_drag_pct_pa']:.2f}/{mb['total_cost_drag_pct_pa']:.2f}%")
    print("\n=== TRACK 2 (2018–2024 EUR + BTC, Option 1 @ 10k EUR, Scenario A / B) ===")
    for sid, ra in out["track2_eur"]["strategies"]["A"].items():
        ma = ra["metrics"]
        mb = out["track2_eur"]["strategies"]["B"][sid]["metrics"]
        print(f"{sid:6s} | CAGR: {ma['cagr_pre_pct']:+5.2f}% / {mb['cagr_pre_pct']:+5.2f}% | ExSh: {ma['excess_sharpe']:+5.3f} / {mb['excess_sharpe']:+5.3f} | MaxDD: {ma['max_drawdown_pct']:6.2f}% | TaxCAGR: {ma['cagr_after_tax_pct']:+5.2f}% | Ep: {ma['n_episodes']:2d} | DragA/B: {ma['total_cost_drag_pct_pa']:.2f}/{mb['total_cost_drag_pct_pa']:.2f}%")
    print("\n=== KILL AUDITS & HOLDOUT SELECTION ===")
    for cid, ka in out["kill_audits"].items():
        print(f"{cid:6s}: {ka['overall_status']} (fails={ka['failed_criteria_ids']})")
    print("SELECTION:", json.dumps(out["holdout_selection"], indent=2))
