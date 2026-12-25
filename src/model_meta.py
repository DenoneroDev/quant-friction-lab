"""Stage 2 Meta-Labeling ML models: heavily regularized L2-LogReg & shallow LightGBM.

Architecture (docs/03_modeling_strategy.md):
- Primary model: R1 (SMA 50 ±1% hysteresis).
- Secondary model: estimates p_t = P(long H=10d trade beats threshold after costs | X_t).
- Regime-flat mapping: w_t = 1.0 if (R1_t == 1 and p_t >= tau) else 0.0.
- All scaling (`StandardScaler`) happens strictly INSIDE each fold Pipeline.
- Diagnostics: per-fold signed LogReg coefficients, per-fold LightGBM importances,
  reliability curve (calibration bins), and Brier score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    LABEL_HORIZON_DAYS,
    LABEL_RETURN_THRESHOLD,
    META_THRESHOLD_TAU,
    PURGE_EMBARGO_DAYS,
    R1_HYSTERESIS,
    R1_SMA_WINDOW,
)
from src.labeling import build_forward_label
from src.strategies import strategy_r1_regime_trend
from src.validation import PurgedExpandingWalkForward


def _build_estimator(model_type: str):
    if model_type == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
            ]
        )
    if model_type == "lightgbm":
        return lgb.LGBMClassifier(
            max_depth=3,
            num_leaves=6,
            min_child_samples=50,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=5.0,
            reg_alpha=1.0,
            n_estimators=100,
            learning_rate=0.04,
            random_state=42,
            verbose=-1,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def _extract_feature_attribution(estimator, feature_cols: List[str], model_type: str) -> Dict[str, float]:
    if model_type == "logreg":
        coefs = estimator.named_steps["clf"].coef_[0]
        return {col: round(float(val), 6) for col, val in zip(feature_cols, coefs)}
    importances = estimator.booster_.feature_importance(importance_type="gain")
    total = float(np.sum(importances))
    if total > 0:
        norm = importances / total
    else:
        norm = importances
    return {col: round(float(val), 6) for col, val in zip(feature_cols, norm)}


def _calibration_bins(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 8) -> List[Dict[str, Any]]:
    valid = np.isfinite(y_true) & np.isfinite(p_pred)
    y = y_true[valid]
    p = p_pred[valid]
    if len(y) == 0:
        return []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        bins.append(
            {
                "bin_low": round(float(lo), 3),
                "bin_high": round(float(hi), 3),
                "mean_pred": round(float(p[mask].mean()), 4),
                "empirical_rate": round(float(y[mask].mean()), 4),
                "count": count,
            }
        )
    return bins


def _rank_metrics(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    fwd_ret: np.ndarray,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute ROC-AUC (binary y) and Spearman correlation (p vs fwd_return)."""
    m_auc = np.isfinite(y_true) & np.isfinite(p_pred)
    y_a = y_true[m_auc]
    p_a = p_pred[m_auc]
    if len(y_a) >= 2 and len(np.unique(y_a)) >= 2:
        roc_auc: Optional[float] = round(float(roc_auc_score(y_a, p_a)), 4)
    else:
        roc_auc = None

    m_sp = np.isfinite(p_pred) & np.isfinite(fwd_ret)
    p_s = p_pred[m_sp]
    f_s = fwd_ret[m_sp]
    if len(p_s) >= 3 and np.std(p_s) > 1e-12 and np.std(f_s) > 1e-12:
        sp_val = pd.Series(p_s).corr(pd.Series(f_s), method="spearman")
        spearman: Optional[float] = round(float(sp_val), 4) if np.isfinite(sp_val) else None
    else:
        spearman = None
    return roc_auc, spearman


@dataclass
class MetaModelResult:
    model_id: str
    model_type: str
    dataset: str
    feature_cols: List[str]
    tau: float
    weights: pd.Series
    predictions_df: pd.DataFrame
    fold_reports: List[Dict[str, Any]]
    combined_brier_r1: Optional[float]
    combined_brier_all: Optional[float]
    calibration_r1: List[Dict[str, Any]]
    calibration_all: List[Dict[str, Any]]
    combined_roc_auc_r1: Optional[float] = None
    combined_spearman_r1: Optional[float] = None


def train_and_predict_meta_walkforward(
    df_dev: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_cols: List[str],
    model_type: str,
    dataset: str,
    tau: float = META_THRESHOLD_TAU,
    horizon_days: int = LABEL_HORIZON_DAYS,
    label_threshold: float = LABEL_RETURN_THRESHOLD,
    purge_days: int = PURGE_EMBARGO_DAYS,
) -> MetaModelResult:
    """Run purged expanding-window walk-forward training/prediction on Folds 1–3."""
    model_id = f"ML-{'LogReg' if model_type == 'logreg' else 'LightGBM'}-{dataset}"
    r1 = strategy_r1_regime_trend(df_dev, sma_window=R1_SMA_WINDOW, hysteresis=R1_HYSTERESIS)
    labels = build_forward_label(df_dev, horizon_days=horizon_days, threshold=label_threshold)

    splitter = PurgedExpandingWalkForward(purge_days=purge_days)
    splits = splitter.get_dev_splits(df_dev, labels["label_end_time_utc"], dataset=dataset)

    p_oos = pd.Series(np.nan, index=df_dev.index, dtype="float64")
    fold_id_series = pd.Series(0, index=df_dev.index, dtype="int64")
    weights = pd.Series(0.0, index=df_dev.index, dtype="float64")
    fold_reports: List[Dict[str, Any]] = []

    X_all = features_df[feature_cols].astype("float64")
    y_all = labels["y"].astype("float64")

    for sp in splits:
        train_idx = sp.train_indices
        oos_idx = sp.oos_indices

        # Fit strictly on purged train rows where R1 == 1 and features + y are finite.
        X_tr_cand = X_all.loc[train_idx]
        y_tr_cand = y_all.loc[train_idx]
        r1_tr_cand = r1.loc[train_idx]
        tr_valid = (
            (r1_tr_cand > 0.5)
            & y_tr_cand.notna()
            & np.isfinite(X_tr_cand).all(axis=1)
        )
        X_tr = X_tr_cand.loc[tr_valid]
        y_tr = y_tr_cand.loc[tr_valid].astype(int)

        if len(X_tr) < 30 or y_tr.nunique() < 2:
            fold_reports.append(
                {
                    "fold_id": sp.fold_id,
                    "name": sp.name,
                    "regime": sp.regime,
                    "train_samples": int(len(X_tr)),
                    "train_pos_rate": None,
                    "brier_r1": None,
                    "brier_all": None,
                    "feature_attribution": {c: 0.0 for c in feature_cols},
                    "warning": f"Insufficient valid R1 training samples ({len(X_tr)})",
                }
            )
            fold_id_series.loc[oos_idx] = sp.fold_id
            continue

        est = _build_estimator(model_type)
        est.fit(X_tr, y_tr)
        attr = _extract_feature_attribution(est, feature_cols, model_type)

        # Predict on all OOS rows that have finite features (R1 filter applied at weight stage).
        X_oo_cand = X_all.loc[oos_idx]
        oo_valid = np.isfinite(X_oo_cand).all(axis=1)
        valid_oos_idx = X_oo_cand.index[oo_valid].tolist()
        fold_id_series.loc[oos_idx] = sp.fold_id

        if valid_oos_idx:
            probs = est.predict_proba(X_oo_cand.loc[valid_oos_idx])[:, 1]
            p_oos.loc[valid_oos_idx] = probs
            r1_oo = r1.loc[valid_oos_idx].to_numpy(dtype=np.float64)
            w_oo = np.where((r1_oo > 0.5) & (probs >= tau), 1.0, 0.0)
            weights.loc[valid_oos_idx] = w_oo

        # Fold-level calibration & rank diagnostics.
        y_oo = y_all.loc[oos_idx].to_numpy(dtype=np.float64)
        p_oo = p_oos.loc[oos_idx].to_numpy(dtype=np.float64)
        f_oo = labels["fwd_return"].loc[oos_idx].to_numpy(dtype=np.float64)
        r1_oo_mask = r1.loc[oos_idx].to_numpy(dtype=np.float64) > 0.5

        m_all = np.isfinite(y_oo) & np.isfinite(p_oo)
        m_r1 = m_all & r1_oo_mask
        fold_auc_r1, fold_spearman_r1 = _rank_metrics(
            y_oo[r1_oo_mask], p_oo[r1_oo_mask], f_oo[r1_oo_mask]
        )

        fold_reports.append(
            {
                "fold_id": sp.fold_id,
                "name": sp.name,
                "regime": sp.regime,
                "train_start_utc": sp.train_start_utc.isoformat(),
                "purge_start_utc": sp.purge_start_utc.isoformat(),
                "oos_start_utc": sp.oos_start_utc.isoformat(),
                "oos_end_utc": sp.oos_end_utc.isoformat(),
                "train_samples": int(len(X_tr)),
                "train_pos_rate": round(float(y_tr.mean()), 4),
                "oos_r1_days": int(r1_oo_mask.sum()),
                "oos_r1_pos_rate": round(float(y_oo[m_r1].mean()), 4) if m_r1.sum() > 0 else None,
                "oos_active_days": int((weights.loc[oos_idx] > 0.5).sum()),
                "brier_r1": round(float(brier_score_loss(y_oo[m_r1], p_oo[m_r1])), 4) if m_r1.sum() > 0 else None,
                "brier_all": round(float(brier_score_loss(y_oo[m_all], p_oo[m_all])), 4) if m_all.sum() > 0 else None,
                "roc_auc_r1": fold_auc_r1,
                "spearman_r1": fold_spearman_r1,
                "feature_attribution": attr,
                "attribution_type": "signed_coef_standardized" if model_type == "logreg" else "normalized_gain_importance",
            }
        )

    pred_df = pd.DataFrame(
        {
            "decision_time_utc": pd.to_datetime(df_dev["decision_time_utc"], utc=True).dt.as_unit("ns"),
            "fold_id": fold_id_series,
            "r1_signal": r1,
            "p_pred": p_oos,
            "y_true": y_all,
            "fwd_return": labels["fwd_return"],
            "weight": weights,
            "model_id": model_id,
        }
    )
    oos_only = pred_df[pred_df["fold_id"] > 0].copy().reset_index(drop=True)

    y_c = oos_only["y_true"].to_numpy(dtype=np.float64)
    p_c = oos_only["p_pred"].to_numpy(dtype=np.float64)
    f_c = oos_only["fwd_return"].to_numpy(dtype=np.float64)
    r1_c = oos_only["r1_signal"].to_numpy(dtype=np.float64) > 0.5
    m_all = np.isfinite(y_c) & np.isfinite(p_c)
    m_r1 = m_all & r1_c
    comb_auc_r1, comb_spearman_r1 = _rank_metrics(y_c[r1_c], p_c[r1_c], f_c[r1_c])

    return MetaModelResult(
        model_id=model_id,
        model_type=model_type,
        dataset=dataset,
        feature_cols=feature_cols,
        tau=tau,
        weights=weights,
        predictions_df=oos_only,
        fold_reports=fold_reports,
        combined_brier_r1=round(float(brier_score_loss(y_c[m_r1], p_c[m_r1])), 4) if m_r1.sum() > 0 else None,
        combined_brier_all=round(float(brier_score_loss(y_c[m_all], p_c[m_all])), 4) if m_all.sum() > 0 else None,
        calibration_r1=_calibration_bins(y_c[m_r1], p_c[m_r1]),
        calibration_all=_calibration_bins(y_c[m_all], p_c[m_all]),
        combined_roc_auc_r1=comb_auc_r1,
        combined_spearman_r1=comb_spearman_r1,
    )


def fit_frozen_dev_model(
    df_dev: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_cols: List[str],
    model_type: str,
    dataset: str,
    horizon_days: int = LABEL_HORIZON_DAYS,
    label_threshold: float = LABEL_RETURN_THRESHOLD,
    purge_days: int = PURGE_EMBARGO_DAYS,
):
    """Fit ONE frozen model strictly on purged dev window (`<= 2024-12-31`).

    Used by Paper-Trading (and later Fold 4 one-shot evaluation) so Fold 4 data
    is NEVER used for fitting.
    """
    r1 = strategy_r1_regime_trend(df_dev, sma_window=R1_SMA_WINDOW, hysteresis=R1_HYSTERESIS)
    labels = build_forward_label(df_dev, horizon_days=horizon_days, threshold=label_threshold)
    splitter = PurgedExpandingWalkForward(purge_days=purge_days)
    sp = splitter.get_holdout_split(df_dev, labels["label_end_time_utc"], dataset=dataset)

    X_tr_cand = features_df.loc[sp.train_indices, feature_cols].astype("float64")
    y_tr_cand = labels.loc[sp.train_indices, "y"].astype("float64")
    r1_tr_cand = r1.loc[sp.train_indices]
    valid = (r1_tr_cand > 0.5) & y_tr_cand.notna() & np.isfinite(X_tr_cand).all(axis=1)

    est = _build_estimator(model_type)
    est.fit(X_tr_cand.loc[valid], y_tr_cand.loc[valid].astype(int))
    return est, {
        "train_start_utc": sp.train_start_utc.isoformat(),
        "purge_start_utc": sp.purge_start_utc.isoformat(),
        "train_samples": int(valid.sum()),
        "train_pos_rate": round(float(y_tr_cand.loc[valid].mean()), 4),
        "feature_attribution": _extract_feature_attribution(est, feature_cols, model_type),
    }
