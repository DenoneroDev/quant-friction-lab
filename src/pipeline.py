"""Headless research pipeline for Quant Friction Lab.

Default execution (`run_development_research`):
- Strictly slices development data (`open_time_utc < 2025-01-01`).
- Evaluates Benchmarks (B0, B1), Rule Baselines (R1, R1_SMA100, R2), and
  Meta-Labeling ML (LogReg A/B, LightGBM A/B) over purged Walk-Forward Folds 1–3.
- Computes 5-level cost stress matrices (30–120 bps RT), ±20% sensitivity checks,
  promo check, Truncate-and-Compare lookahead verification, ML diagnostics,
  and all 7 Kill-Criteria.
- Persists UI-ready artifacts under `data/reports/`.
- NEVER reads or executes Fold 4 (`2025-01-01`+).

One-shot Holdout execution (`run_fold4_holdout_evaluation`):
- Only callable through explicit user confirmation via `HoldoutVault`.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.audit import evaluate_kill_criteria
from src.backtest import BacktestResult, run_backtest, run_cost_stress_matrix
from src.config import (
    COST_SCENARIO_ORDER,
    COST_SCENARIOS,
    DEV_EQUITY_PATH,
    DEV_ML_DIAGNOSTICS_PATH,
    DEV_ML_PREDICTIONS_PATH,
    DEV_SENSITIVITY_PATH,
    DEV_SUMMARY_PATH,
    DEV_TRADES_PATH,
    FEATURES_DATASET_A,
    FEATURES_DATASET_A_CLEAN,
    FEATURES_DATASET_B,
    FOLD4_DAILY_PATH,
    FOLD4_RESULT_PATH,
    FOLD4_TRADES_PATH,
    FOLD_4_HOLDOUT,
    META_THRESHOLD_TAU,
    R1_ALT_SMA_WINDOW,
    R1_HYSTERESIS,
    R1_SMA_WINDOW,
    R2_REBALANCE_BAND,
    R2_RV_WINDOW,
    R2_SIGMA_TARGET,
    STRATEGY_LABELS,
    ensure_directories,
)
from src.features import compute_features, run_promo_check, verify_no_lookahead
from src.fetch_data import load_merged_1d
from src.model_meta import (
    MetaModelResult,
    fit_frozen_dev_model,
    train_and_predict_meta_walkforward,
)
from src.strategies import (
    compute_strategy_weights_map,
    run_sensitivity_suite,
    strategy_b0_buy_and_hold,
    strategy_meta_hyst_vol,
    strategy_meta_soft_vol,
    strategy_r1_regime_trend,
    strategy_r2_vol_target,
)
from src.validation import HoldoutVault, PurgedExpandingWalkForward

logger = logging.getLogger(__name__)

DEV_EVAL_START = "2022-01-01"
DEV_EVAL_END = "2025-01-01"


def _stress_to_dict(stress: Dict[str, BacktestResult]) -> Dict[str, Any]:
    return {
        key: {
            "roundtrip_bps": res.cost_roundtrip_bps,
            "metrics": res.metrics,
            "regime_metrics": res.regime_metrics,
            "monthly_returns": res.monthly_returns,
        }
        for key, res in stress.items()
    }


def _count_fold_sharpe_wins(
    cand_regime: Dict[str, Dict[str, Any]],
    rule_regime: Dict[str, Dict[str, Any]],
) -> int:
    wins = 0
    for year in ("2022", "2023", "2024"):
        c_sh = float(cand_regime.get(year, {}).get("sharpe", -999.0))
        r_sh = float(rule_regime.get(year, {}).get("sharpe", 999.0))
        if c_sh > r_sh:
            wins += 1
    return wins


def run_development_research() -> Dict[str, Any]:
    """Run complete Folds 1–3 research evaluation and write artifacts to data/reports/."""
    ensure_directories()
    df_dev = load_merged_1d(dev_only=True)
    logger.info("Loaded dev dataset (strictly < 2025-01-01): %d rows (%s .. %s)", len(df_dev), df_dev["open_time_utc"].min(), df_dev["decision_time_utc"].max())

    # Safety assertion: zero Fold 4 rows inside development run.
    assert (df_dev["open_time_utc"] < pd.Timestamp("2025-01-01", tz="UTC")).all()

    # 1. Causal features, promo audit & Truncate-and-Compare lookahead proof.
    feats = compute_features(df_dev)
    df_feat = pd.concat([df_dev, feats], axis=1)
    promo_check = run_promo_check(df_feat)
    lookahead_audit = verify_no_lookahead(df_dev, atol=1e-12)
    logger.info("Lookahead audit passed=%s (max_diff=%g)", lookahead_audit["passed"], lookahead_audit["max_abs_diff"])

    # 2. Stage 0 & 1 rule weights.
    weights_map = compute_strategy_weights_map(df_dev)
    rebalance_bands: Dict[str, float] = {k: 0.0 for k in weights_map}
    rebalance_bands["R2"] = R2_REBALANCE_BAND

    # 3. Stage 2 Meta-Labeling ML on Dataset A (Spot-only) & Dataset B (+Derivatives).
    meta_specs = [
        ("ML-LogReg-A", "logreg", "A", FEATURES_DATASET_A),
        ("ML-LightGBM-A", "lightgbm", "A", FEATURES_DATASET_A),
        ("ML-LogReg-B", "logreg", "B", FEATURES_DATASET_B),
        ("ML-LightGBM-B", "lightgbm", "B", FEATURES_DATASET_B),
    ]
    meta_results: Dict[str, MetaModelResult] = {}
    meta_pred_frames: List[pd.DataFrame] = []
    meta_pred_map: Dict[str, pd.DataFrame] = {}
    ml_diagnostics: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tau_default": META_THRESHOLD_TAU,
        "folds_timeline": PurgedExpandingWalkForward().describe_all_windows(),
        "models": {},
    }

    for model_id, model_type, dataset, feat_cols in meta_specs:
        logger.info("Training purged walk-forward %s ...", model_id)
        mres = train_and_predict_meta_walkforward(
            df_dev=df_dev,
            features_df=feats,
            feature_cols=feat_cols,
            model_type=model_type,
            dataset=dataset,
            tau=META_THRESHOLD_TAU,
        )
        meta_results[model_id] = mres
        weights_map[model_id] = mres.weights
        rebalance_bands[model_id] = 0.0
        meta_pred_frames.append(mres.predictions_df)
        meta_pred_map[model_id] = mres.predictions_df
        ml_diagnostics["models"][model_id] = {
            "model_type": model_type,
            "dataset": dataset,
            "feature_cols": feat_cols,
            "tau": mres.tau,
            "combined_brier_r1": mres.combined_brier_r1,
            "combined_brier_all": mres.combined_brier_all,
            "combined_roc_auc_r1": mres.combined_roc_auc_r1,
            "combined_spearman_r1": mres.combined_spearman_r1,
            "calibration_r1": mres.calibration_r1,
            "calibration_all": mres.calibration_all,
            "folds": mres.fold_reports,
        }

    # 3b. Structured ML-LogReg-A variants (same OOS p_t, zero extra fitting).
    r1_dev = weights_map["R1"]
    dev_dt = pd.to_datetime(df_dev["decision_time_utc"], utc=True).dt.as_unit("ns")
    p_lr_a_map = (
        meta_pred_map["ML-LogReg-A"]
        .assign(decision_time_utc=lambda x: pd.to_datetime(x["decision_time_utc"], utc=True).dt.as_unit("ns"))
        .set_index("decision_time_utc")["p_pred"]
    )
    p_oos_full = dev_dt.map(p_lr_a_map).astype("float64")
    weights_map["ML-LogReg-A-HystVol"] = strategy_meta_hyst_vol(
        df_dev, r1_dev, p_oos_full, sigma_target=R2_SIGMA_TARGET, rv_window=R2_RV_WINDOW
    )
    rebalance_bands["ML-LogReg-A-HystVol"] = R2_REBALANCE_BAND
    weights_map["ML-LogReg-A-SoftVol"] = strategy_meta_soft_vol(
        df_dev, r1_dev, p_oos_full, sigma_target=R2_SIGMA_TARGET, rv_window=R2_RV_WINDOW
    )
    rebalance_bands["ML-LogReg-A-SoftVol"] = R2_REBALANCE_BAND

    # 4. Run full 5-level cost stress matrices on Folds 1–3 combined (2022–2024).
    strategy_order = [
        "B0",
        "B1",
        "R1",
        "R1_SMA100",
        "R2",
        "ML-LogReg-A",
        "ML-LogReg-A-HystVol",
        "ML-LogReg-A-SoftVol",
        "ML-LightGBM-A",
        "ML-LogReg-B",
        "ML-LightGBM-B",
    ]
    all_stress: Dict[str, Dict[str, BacktestResult]] = {}
    equity_frames: List[pd.DataFrame] = []
    trade_frames: List[pd.DataFrame] = []

    for sid in strategy_order:
        stress = run_cost_stress_matrix(
            df=df_dev,
            target_weights=weights_map[sid],
            strategy_id=sid,
            rebalance_band=rebalance_bands[sid],
            eval_start=DEV_EVAL_START,
            eval_end=DEV_EVAL_END,
        )
        all_stress[sid] = stress
        for ckey in COST_SCENARIO_ORDER:
            res = stress[ckey]
            ec = res.equity_curve[
                [
                    "decision_time_utc",
                    "exec_open_time_utc",
                    "target_weight",
                    "executed_weight",
                    "delta_w",
                    "cost_eur",
                    "net_return",
                    "equity_eur",
                    "drawdown",
                ]
            ].copy()
            ec["strategy_id"] = sid
            ec["cost_key"] = ckey
            equity_frames.append(ec)

            if ckey in ("A_30", "B_60") and not res.trades.empty:
                tr = res.trades.copy()
                tr["strategy_id"] = sid
                tr["cost_key"] = ckey
                trade_frames.append(tr)

    # 5. Identify best simple rule (between R1, R1_SMA100, R2 at 30 bps Sharpe) for ML Kill #4 benchmark.
    best_rule_id = max(
        ("R1", "R1_SMA100", "R2"),
        key=lambda rid: all_stress[rid]["A_30"].metrics["sharpe"],
    )

    # 6. Evaluate all 7 Kill-Criteria for every candidate.
    b0_30 = all_stress["B0"]["A_30"].metrics
    rule_30 = all_stress[best_rule_id]["A_30"].metrics
    rule_60 = all_stress[best_rule_id]["B_60"].metrics
    rule_reg_30 = all_stress[best_rule_id]["A_30"].regime_metrics

    kill_audit: Dict[str, Any] = {}
    for sid in strategy_order:
        is_ml = sid.startswith("ML-")
        wins = (
            _count_fold_sharpe_wins(all_stress[sid]["A_30"].regime_metrics, rule_reg_30)
            if is_ml
            else None
        )
        kill_audit[sid] = evaluate_kill_criteria(
            candidate_id=sid,
            metrics_30=all_stress[sid]["A_30"].metrics,
            metrics_60=all_stress[sid]["B_60"].metrics,
            b0_metrics_30=b0_30,
            rule_metrics_30=rule_30,
            rule_metrics_60=rule_60,
            is_ml=is_ml,
            fold_sharpe_wins_vs_best_rule=wins,
            lookahead_passed=lookahead_audit["passed"],
            paper_spread_audit=None,
        )

    # 7. Trade duration / whipsaw summary for ML diagnostics.
    ml_diagnostics["trade_duration_stats"] = {
        sid: {
            "n_completed_trades": all_stress[sid]["A_30"].metrics["n_completed_trades"],
            "n_1d_trades": all_stress[sid]["A_30"].metrics["n_1d_trades"],
            "n_le_3d_trades": all_stress[sid]["A_30"].metrics["n_le_3d_trades"],
            "median_holding_days": all_stress[sid]["A_30"].metrics["median_holding_days"],
        }
        for sid in strategy_order
    }

    # 8. Fair sensitivity checks (common ±0.10 threshold window + ±20% vol-target).
    sensitivity = run_sensitivity_suite(
        df_dev=df_dev,
        eval_start=DEV_EVAL_START,
        eval_end=DEV_EVAL_END,
        meta_predictions={
            "ML-LogReg-A": meta_pred_map["ML-LogReg-A"],
            "ML-LightGBM-A": meta_pred_map["ML-LightGBM-A"],
        },
    )

    # 8b. Promo-robustness diagnostic ablation (DIAGNOSTIC ONLY: 6 clean spot features vs 8).
    logger.info("Running diagnostic promo feature ablation (6 clean vs 8 spot features) ...")
    clean_res = train_and_predict_meta_walkforward(
        df_dev=df_dev,
        features_df=feats,
        feature_cols=FEATURES_DATASET_A_CLEAN,
        model_type="logreg",
        dataset="A",
        tau=META_THRESHOLD_TAU,
    )
    p_clean_map = (
        clean_res.predictions_df
        .assign(decision_time_utc=lambda x: pd.to_datetime(x["decision_time_utc"], utc=True).dt.as_unit("ns"))
        .set_index("decision_time_utc")["p_pred"]
    )
    p_clean_full = dev_dt.map(p_clean_map).astype("float64")
    clean_weights = {
        "ML-LogReg-A": (clean_res.weights, 0.0),
        "ML-LogReg-A-HystVol": (
            strategy_meta_hyst_vol(df_dev, r1_dev, p_clean_full, sigma_target=R2_SIGMA_TARGET, rv_window=R2_RV_WINDOW),
            R2_REBALANCE_BAND,
        ),
        "ML-LogReg-A-SoftVol": (
            strategy_meta_soft_vol(df_dev, r1_dev, p_clean_full, sigma_target=R2_SIGMA_TARGET, rv_window=R2_RV_WINDOW),
            R2_REBALANCE_BAND,
        ),
    }
    promo_ablation_variants: Dict[str, Any] = {}
    for vid, (cw, cband) in clean_weights.items():
        r30_c = run_backtest(df_dev, cw, COST_SCENARIOS["A_30"], f"{vid}_clean6", rebalance_band=cband, eval_start=DEV_EVAL_START, eval_end=DEV_EVAL_END)
        r60_c = run_backtest(df_dev, cw, COST_SCENARIOS["B_60"], f"{vid}_clean6", rebalance_band=cband, eval_start=DEV_EVAL_START, eval_end=DEV_EVAL_END)
        m30_8 = all_stress[vid]["A_30"].metrics
        m60_8 = all_stress[vid]["B_60"].metrics
        promo_ablation_variants[vid] = {
            "sharpe_30_8f": m30_8["sharpe"],
            "sharpe_30_6f": r30_c.metrics["sharpe"],
            "delta_sharpe_30": round(r30_c.metrics["sharpe"] - m30_8["sharpe"], 4),
            "sharpe_60_8f": m60_8["sharpe"],
            "sharpe_60_6f": r60_c.metrics["sharpe"],
            "delta_sharpe_60": round(r60_c.metrics["sharpe"] - m60_8["sharpe"], 4),
            "cagr_30_8f": m30_8["cagr_pct"],
            "cagr_30_6f": r30_c.metrics["cagr_pct"],
            "cagr_60_6f": r60_c.metrics["cagr_pct"],
            "max_dd_30_8f": m30_8["max_drawdown_pct"],
            "max_dd_30_6f": r30_c.metrics["max_drawdown_pct"],
            "trades_8f": m30_8["n_completed_trades"],
            "trades_6f": r30_c.metrics["n_completed_trades"],
        }
    promo_feature_ablation = {
        "diagnostic_only": True,
        "dropped_features": ["taker_buy_imbalance_5d", "vol_zscore_20d"],
        "n_clean_features": len(FEATURES_DATASET_A_CLEAN),
        "clean_features": FEATURES_DATASET_A_CLEAN,
        "combined_brier_r1_8f": meta_results["ML-LogReg-A"].combined_brier_r1,
        "combined_brier_r1_6f": clean_res.combined_brier_r1,
        "combined_roc_auc_r1_8f": meta_results["ML-LogReg-A"].combined_roc_auc_r1,
        "combined_roc_auc_r1_6f": clean_res.combined_roc_auc_r1,
        "combined_spearman_r1_8f": meta_results["ML-LogReg-A"].combined_spearman_r1,
        "combined_spearman_r1_6f": clean_res.combined_spearman_r1,
        "folds_6f": clean_res.fold_reports,
        "variants": promo_ablation_variants,
    }

    # 8. Ablation summary: Dataset A (Spot-only) vs Dataset B (+Derivatives).
    ablation = []
    for pair_name, id_a, id_b in [
        ("Meta-LogReg", "ML-LogReg-A", "ML-LogReg-B"),
        ("Meta-LightGBM", "ML-LightGBM-A", "ML-LightGBM-B"),
    ]:
        ma30, ma60 = all_stress[id_a]["A_30"].metrics, all_stress[id_a]["B_60"].metrics
        mb30, mb60 = all_stress[id_b]["A_30"].metrics, all_stress[id_b]["B_60"].metrics
        ablation.append(
            {
                "model_family": pair_name,
                "id_a": id_a,
                "id_b": id_b,
                "sharpe_30_a": ma30["sharpe"],
                "sharpe_30_b": mb30["sharpe"],
                "delta_sharpe_30": round(mb30["sharpe"] - ma30["sharpe"], 4),
                "sharpe_60_a": ma60["sharpe"],
                "sharpe_60_b": mb60["sharpe"],
                "delta_sharpe_60": round(mb60["sharpe"] - ma60["sharpe"], 4),
                "cagr_30_a": ma30["cagr_pct"],
                "cagr_30_b": mb30["cagr_pct"],
                "max_dd_30_a": ma30["max_drawdown_pct"],
                "max_dd_30_b": mb30["max_drawdown_pct"],
                "brier_r1_a": meta_results[id_a].combined_brier_r1,
                "brier_r1_b": meta_results[id_b].combined_brier_r1,
            }
        )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_window": {"start": DEV_EVAL_START, "end_exclusive": DEV_EVAL_END},
        "holdout_excluded": True,
        "holdout_start_utc": "2025-01-01T00:00:00+00:00",
        "dev_rows": int(len(df_dev)),
        "strategy_order": strategy_order,
        "strategy_labels": STRATEGY_LABELS,
        "best_rule_benchmark": best_rule_id,
        "lookahead_audit": lookahead_audit,
        "promo_check": promo_check,
        "promo_feature_ablation": promo_feature_ablation,
        "ablation_a_vs_b": ablation,
        "strategies": {sid: _stress_to_dict(all_stress[sid]) for sid in strategy_order},
        "kill_audit": kill_audit,
    }

    # Persist all artifacts cleanly.
    DEV_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    DEV_ML_DIAGNOSTICS_PATH.write_text(json.dumps(ml_diagnostics, indent=2), encoding="utf-8")
    DEV_SENSITIVITY_PATH.write_text(json.dumps(sensitivity, indent=2), encoding="utf-8")
    pd.concat(equity_frames, ignore_index=True).to_parquet(DEV_EQUITY_PATH, index=False)
    pd.concat(meta_pred_frames, ignore_index=True).to_parquet(DEV_ML_PREDICTIONS_PATH, index=False)
    if trade_frames:
        pd.concat(trade_frames, ignore_index=True).to_parquet(DEV_TRADES_PATH, index=False)

    logger.info("Saved Folds 1–3 research artifacts to %s", DEV_SUMMARY_PATH.parent)
    return summary


def compute_candidate_weights(
    df_full: pd.DataFrame,
    candidate_id: str,
    tau: float = META_THRESHOLD_TAU,
) -> tuple[pd.Series, float, Optional[pd.Series]]:
    """Compute causal weights for any frozen candidate using ONLY dev-window fit for ML.

    Returns `(weights, rebalance_band, meta_probs_or_none)`.
    """
    if candidate_id == "B0":
        return strategy_b0_buy_and_hold(df_full), 0.0, None
    if candidate_id == "R1":
        return strategy_r1_regime_trend(df_full, sma_window=R1_SMA_WINDOW, hysteresis=R1_HYSTERESIS), 0.0, None
    if candidate_id == "R1_SMA100":
        return strategy_r1_regime_trend(df_full, sma_window=R1_ALT_SMA_WINDOW, hysteresis=R1_HYSTERESIS), 0.0, None
    if candidate_id == "R2":
        return (
            strategy_r2_vol_target(
                df_full,
                sma_window=R1_SMA_WINDOW,
                hysteresis=R1_HYSTERESIS,
                sigma_target=R2_SIGMA_TARGET,
                rv_window=R2_RV_WINDOW,
            ),
            R2_REBALANCE_BAND,
            None,
        )

    ml_map = {
        "ML-LogReg-A": ("logreg", "A", FEATURES_DATASET_A),
        "ML-LogReg-A-HystVol": ("logreg", "A", FEATURES_DATASET_A),
        "ML-LogReg-A-SoftVol": ("logreg", "A", FEATURES_DATASET_A),
        "ML-LightGBM-A": ("lightgbm", "A", FEATURES_DATASET_A),
        "ML-LogReg-B": ("logreg", "B", FEATURES_DATASET_B),
        "ML-LightGBM-B": ("lightgbm", "B", FEATURES_DATASET_B),
    }
    if candidate_id not in ml_map:
        raise ValueError(f"Unknown candidate_id: {candidate_id}")

    model_type, dataset, feat_cols = ml_map[candidate_id]
    df_dev = df_full[pd.to_datetime(df_full["open_time_utc"], utc=True) < pd.Timestamp("2025-01-01", tz="UTC")].copy().reset_index(drop=True)
    feats_dev = compute_features(df_dev)
    est, _meta = fit_frozen_dev_model(df_dev, feats_dev, feat_cols, model_type, dataset)

    feats_full = compute_features(df_full)
    r1_full = strategy_r1_regime_trend(df_full, sma_window=R1_SMA_WINDOW, hysteresis=R1_HYSTERESIS)
    X_full = feats_full[feat_cols].astype("float64")
    valid = np.isfinite(X_full).all(axis=1)

    probs = pd.Series(np.nan, index=df_full.index, dtype="float64")
    if valid.any():
        probs.loc[valid] = est.predict_proba(X_full.loc[valid])[:, 1]
    if candidate_id == "ML-LogReg-A-HystVol":
        w_hv = strategy_meta_hyst_vol(
            df_full, r1_full, probs, sigma_target=R2_SIGMA_TARGET, rv_window=R2_RV_WINDOW
        )
        return w_hv, R2_REBALANCE_BAND, probs
    if candidate_id == "ML-LogReg-A-SoftVol":
        w_sv = strategy_meta_soft_vol(
            df_full, r1_full, probs, sigma_target=R2_SIGMA_TARGET, rv_window=R2_RV_WINDOW
        )
        return w_sv, R2_REBALANCE_BAND, probs
    w = np.where((r1_full.to_numpy() > 0.5) & (probs.fillna(-1.0).to_numpy() >= tau), 1.0, 0.0)
    return pd.Series(w, index=df_full.index, dtype="float64"), 0.0, probs


def run_fold4_holdout_evaluation(
    candidate_id: str,
    confirmation_phrase: str,
    confirmed_by: str = "user",
    vault: HoldoutVault | None = None,
) -> Dict[str, Any]:
    """Execute the one-shot Fold 4 Final Holdout evaluation via HoldoutVault."""
    hv = vault or HoldoutVault()
    dataset = "B" if candidate_id.endswith("-B") else "A"

    def _runner(cid: str, _ds: str) -> Dict[str, Any]:
        df_full = load_merged_1d(dev_only=False)
        w_cand, band, probs = compute_candidate_weights(df_full, cid)
        w_b0 = strategy_b0_buy_and_hold(df_full)
        r1_full = strategy_r1_regime_trend(df_full, sma_window=R1_SMA_WINDOW, hysteresis=R1_HYSTERESIS)

        cand_stress = run_cost_stress_matrix(
            df_full, w_cand, strategy_id=cid, rebalance_band=band,
            eval_start=FOLD_4_HOLDOUT.oos_start, eval_end=None,
        )
        b0_stress = run_cost_stress_matrix(
            df_full, w_b0, strategy_id="B0", rebalance_band=0.0,
            eval_start=FOLD_4_HOLDOUT.oos_start, eval_end=None,
        )

        # Persist complete daily and trade-level audit files only for the real vault.
        if vault is None or hv.result_path == FOLD4_RESULT_PATH:
            ensure_directories()
            aux = df_full[["decision_time_utc", "open", "high", "low", "close"]].copy()
            aux["decision_time_utc"] = pd.to_datetime(aux["decision_time_utc"], utc=True).dt.as_unit("ns")
            aux["r1_signal"] = r1_full.to_numpy(dtype=np.float64)
            aux["p_pred"] = probs.to_numpy(dtype=np.float64) if probs is not None else np.nan

            ec30 = cand_stress["A_30"].equity_curve[
                [
                    "decision_time_utc",
                    "exec_open_time_utc",
                    "exec_open_price",
                    "target_weight",
                    "executed_weight",
                    "delta_w",
                    "cost_eur",
                    "net_return",
                    "equity_eur",
                    "drawdown",
                ]
            ].copy()
            ec60 = cand_stress["B_60"].equity_curve[
                ["decision_time_utc", "cost_eur", "net_return", "equity_eur", "drawdown"]
            ].rename(
                columns={
                    "cost_eur": "cost_eur_60",
                    "net_return": "net_return_60",
                    "equity_eur": "equity_eur_60",
                    "drawdown": "drawdown_60",
                }
            )
            ecb0 = b0_stress["A_30"].equity_curve[
                ["decision_time_utc", "net_return", "equity_eur", "drawdown"]
            ].rename(
                columns={
                    "net_return": "b0_net_return_30",
                    "equity_eur": "b0_equity_30",
                    "drawdown": "b0_drawdown_30",
                }
            )
            daily = (
                ec30.merge(aux, on="decision_time_utc", how="left")
                .merge(ec60, on="decision_time_utc", how="left")
                .merge(ecb0, on="decision_time_utc", how="left")
                .sort_values("decision_time_utc")
                .reset_index(drop=True)
            )
            daily.to_parquet(FOLD4_DAILY_PATH, index=False)

            trade_parts = []
            for ck in ("A_30", "B_60"):
                tdf = cand_stress[ck].trades.copy()
                if not tdf.empty:
                    tdf["cost_key"] = ck
                    tdf["trade_num"] = np.arange(1, len(tdf) + 1)
                    trade_parts.append(tdf)
            if trade_parts:
                pd.concat(trade_parts, ignore_index=True).to_parquet(FOLD4_TRADES_PATH, index=False)
            else:
                pd.DataFrame(
                    columns=[
                        "trade_num", "cost_key", "entry_time_utc", "exit_time_utc",
                        "entry_price", "exit_price", "holding_days", "avg_weight",
                        "gross_pnl_eur", "cost_eur", "net_pnl_eur", "net_return_pct", "is_open",
                    ]
                ).to_parquet(FOLD4_TRADES_PATH, index=False)

        return {
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            "candidate_id": cid,
            "holdout_start_utc": FOLD_4_HOLDOUT.oos_start,
            "holdout_end_utc": df_full["decision_time_utc"].max().isoformat(),
            "candidate": {k: v.metrics for k, v in cand_stress.items()},
            "b0": {k: v.metrics for k, v in b0_stress.items()},
        }

    return hv.execute_once(
        candidate_id=candidate_id,
        dataset=dataset,
        confirmation_phrase=confirmation_phrase,
        confirmed_by=confirmed_by,
        runner_fn=_runner,
    )


def load_dev_reports() -> Dict[str, Any]:
    """Load persisted Folds 1–3 report artifacts for UI consumption."""
    out: Dict[str, Any] = {}
    out["summary"] = json.loads(DEV_SUMMARY_PATH.read_text(encoding="utf-8")) if DEV_SUMMARY_PATH.exists() else None
    out["ml_diagnostics"] = json.loads(DEV_ML_DIAGNOSTICS_PATH.read_text(encoding="utf-8")) if DEV_ML_DIAGNOSTICS_PATH.exists() else None
    out["sensitivity"] = json.loads(DEV_SENSITIVITY_PATH.read_text(encoding="utf-8")) if DEV_SENSITIVITY_PATH.exists() else None
    out["equity_curves"] = pd.read_parquet(DEV_EQUITY_PATH) if DEV_EQUITY_PATH.exists() else pd.DataFrame()
    out["ml_predictions"] = pd.read_parquet(DEV_ML_PREDICTIONS_PATH) if DEV_ML_PREDICTIONS_PATH.exists() else pd.DataFrame()
    out["trades"] = pd.read_parquet(DEV_TRADES_PATH) if DEV_TRADES_PATH.exists() else pd.DataFrame()
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    summary = run_development_research()
    print("\n=== Quant Friction Lab Folds 1–3 Summary (30 bps & 60 bps RT) ===")
    for sid in summary["strategy_order"]:
        m30 = summary["strategies"][sid]["A_30"]["metrics"]
        m60 = summary["strategies"][sid]["B_60"]["metrics"]
        ka = summary["kill_audit"][sid]
        print(
            f"{sid:14s} | CAGR 30/60: {m30['cagr_pct']:+6.2f}% / {m60['cagr_pct']:+6.2f}% | "
            f"Sharpe 30/60: {m30['sharpe']:+6.3f} / {m60['sharpe']:+6.3f} | "
            f"MaxDD: {m30['max_drawdown_pct']:6.2f}% | Trades: {m30['n_completed_trades']:2d} | "
            f"Audit: {ka['overall_status']} (fails={ka['failed_criteria_ids']})"
        )
