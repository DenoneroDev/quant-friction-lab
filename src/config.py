"""Central configuration for Quant Friction Lab.

All paths, cost scenarios, feature sets, strategy parameters, walk-forward fold
boundaries, and exchange fee reference notes live here so core modules and the
UI stay strictly consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"
PAPER_DIR = DATA_DIR / "paper"
AUDIT_DIR = DATA_DIR / "audit"

SPOT_1D_PATH = PROCESSED_DIR / "spot_1d.parquet"
SPOT_4H_PATH = PROCESSED_DIR / "spot_4h.parquet"
PERP_1D_PATH = PROCESSED_DIR / "perp_1d.parquet"
FUNDING_8H_PATH = PROCESSED_DIR / "funding_8h.parquet"
MERGED_1D_PATH = PROCESSED_DIR / "merged_1d.parquet"
DATA_QUALITY_PATH = PROCESSED_DIR / "data_quality.json"

DEV_SUMMARY_PATH = REPORTS_DIR / "dev_summary_folds_1_3.json"
DEV_EQUITY_PATH = REPORTS_DIR / "dev_equity_curves.parquet"
DEV_ML_DIAGNOSTICS_PATH = REPORTS_DIR / "dev_ml_diagnostics.json"
DEV_ML_PREDICTIONS_PATH = REPORTS_DIR / "dev_ml_predictions.parquet"
DEV_SENSITIVITY_PATH = REPORTS_DIR / "dev_sensitivity.json"
DEV_TRADES_PATH = REPORTS_DIR / "dev_trades.parquet"
LAST_PYTEST_PATH = REPORTS_DIR / "last_pytest.json"
FOLD4_RESULT_PATH = REPORTS_DIR / "fold4_holdout_result.json"
FOLD4_DAILY_PATH = REPORTS_DIR / "fold4_daily_detail.parquet"
FOLD4_TRADES_PATH = REPORTS_DIR / "fold4_trades.parquet"

PAPER_DB_PATH = PAPER_DIR / "state.db"
HOLDOUT_AUDIT_PATH = AUDIT_DIR / "holdout_access.jsonl"

# ---------------------------------------------------------------------------
# Market & track definitions
# ---------------------------------------------------------------------------
SYMBOL = "BTCUSDT"
PRIMARY_INTERVAL = "1d"
SECONDARY_INTERVAL = "4h"

DATASET_A_START = "2018-01-01"
DATASET_B_START = "2020-01-01"
HOLDOUT_START_UTC = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
HOLDOUT_CONFIRMATION_PHRASE = "UNLOCK FOLD 4 ONCE"

# Binance Spot BTCUSDT 0%-Fee Promo window (volume & taker structure distortion!)
PROMO_START_UTC = pd.Timestamp("2022-07-08 00:00:00", tz="UTC")
PROMO_END_UTC = pd.Timestamp("2023-03-22 23:59:59", tz="UTC")

# Public endpoints (read-only, zero API keys required)
BINANCE_VISION_BASE = "https://data.binance.vision"
BINANCE_SPOT_REST_BASE = "https://api.binance.com"
BINANCE_FAPI_REST_BASE = "https://fapi.binance.com"

# ---------------------------------------------------------------------------
# Exchange fee reference notes (docs/01_feasibility_and_constraints.md)
# ---------------------------------------------------------------------------
EXCHANGE_FEE_NOTES = {
    "policy": "Taker-only simulation (no Maker backtests due to adverse selection bias).",
    "binance_eu_spot_proxy": "Binance EU Spot BTC/USDC or BTC/EUR: ~0.10% taker/side reference (Szenario A).",
    "kraken_pro_entry_tier": "Kraken Pro Entry-Tier BTC/EUR: ~0.25%–0.40% taker/side reference (Szenario B uses 0.25% fee + 0.05% slip = 60 bps RT).",
    "austria_tax_note": "Research/backtests are pre-tax. Real AT-KESt (27.5% on crypto post-01.03.2022) & MiCA notes apply before any real capital > 10 EUR.",
    "last_verified_note": "Baseline assumptions taken from project spec docs/01_feasibility_and_constraints.md; verify live tier on exchange before any real trade.",
}

# ---------------------------------------------------------------------------
# Cost scenarios (Taker-only, one-way = fee + slippage)
# ---------------------------------------------------------------------------
INITIAL_CAPITAL_EUR = 10_000.0


@dataclass(frozen=True)
class CostScenario:
    key: str
    label: str
    fee_one_way: float
    slippage_one_way: float
    description: str

    @property
    def one_way(self) -> float:
        return self.fee_one_way + self.slippage_one_way

    @property
    def roundtrip(self) -> float:
        return 2.0 * self.one_way

    @property
    def roundtrip_bps(self) -> float:
        return round(self.roundtrip * 10_000.0, 2)


COST_SCENARIOS: Dict[str, CostScenario] = {
    "A_30": CostScenario(
        key="A_30",
        label="A: 30 bps RT (Basis)",
        fee_one_way=0.0010,
        slippage_one_way=0.0005,
        description="Binance Spot Proxy (0.10% Fee + 0.05% Slippage pro Seite)",
    ),
    "A_45": CostScenario(
        key="A_45",
        label="A×1.5: 45 bps RT",
        fee_one_way=0.0015,
        slippage_one_way=0.00075,
        description="Szenario A × 1.5 Stress (0.15% Fee + 0.075% Slippage pro Seite)",
    ),
    "B_60": CostScenario(
        key="B_60",
        label="B: 60 bps RT (Konservativ / Kill-Hürde)",
        fee_one_way=0.0025,
        slippage_one_way=0.0005,
        description="Kraken Pro Entry-Tier / EU-Buch (0.25% Fee + 0.05% Slippage pro Seite)",
    ),
    "B_90": CostScenario(
        key="B_90",
        label="B×1.5: 90 bps RT (Stress)",
        fee_one_way=0.00375,
        slippage_one_way=0.00075,
        description="Szenario B × 1.5 Extremer Stress",
    ),
    "B_120": CostScenario(
        key="B_120",
        label="B×2.0: 120 bps RT (Extrem-Stress)",
        fee_one_way=0.0050,
        slippage_one_way=0.0010,
        description="Szenario B × 2.0 Extremer Stress",
    ),
}

COST_SCENARIO_ORDER: List[str] = ["A_30", "A_45", "B_60", "B_90", "B_120"]
PAPER_COST_SCENARIO_KEYS: List[str] = ["A_30", "B_60", "B_90", "B_120"]

# ---------------------------------------------------------------------------
# Feature catalog (10 core features from docs/02_data_and_features.md)
# ---------------------------------------------------------------------------
FEATURES_DATASET_A: List[str] = [
    "ret_log_20d",
    "dist_ema50_atr",
    "trend_ratio_20_100",
    "rv_20",
    "vol_ratio_10_60",
    "drawdown_90d",
    "taker_buy_imbalance_5d",
    "vol_zscore_20d",
]

FEATURES_DATASET_A_CLEAN: List[str] = [
    f for f in FEATURES_DATASET_A if f not in ("taker_buy_imbalance_5d", "vol_zscore_20d")
]

FEATURES_DATASET_B: List[str] = FEATURES_DATASET_A + [
    "funding_zscore_30d",
    "perp_spot_basis_7d",
]

FEATURE_METADATA: Dict[str, Dict[str, str]] = {
    "ret_log_20d": {
        "group": "Trend & Momentum",
        "track": "A (Spot)",
        "formula": "ln(close_t / close_{t-20})",
        "hypothesis": "Langsames Momentum persistiert durch Trendfolger & Zuflüsse.",
    },
    "dist_ema50_atr": {
        "group": "Trend & Momentum",
        "track": "A (Spot)",
        "formula": "(close_t - EMA50) / ATR20",
        "hypothesis": "Volatilitätsnormierter Trendabstand trennt gesunde Trends von Überdehnung.",
    },
    "trend_ratio_20_100": {
        "group": "Trend & Momentum",
        "track": "A (Spot)",
        "formula": "(EMA20 - EMA100) / close_t",
        "hypothesis": "Mittelfristige Regime-Struktur (Aufbau vs. Abbau).",
    },
    "rv_20": {
        "group": "Volatilität & Risiko",
        "track": "A (Spot)",
        "formula": "std(r_log, 20) * sqrt(365)",
        "hypothesis": "Volatility Clustering in Crashs/Distribution.",
    },
    "vol_ratio_10_60": {
        "group": "Volatilität & Risiko",
        "track": "A (Spot)",
        "formula": "rv_10 / rv_60",
        "hypothesis": "Vol-Expansion (Stress) vs. Kompression (Ausbruch).",
    },
    "drawdown_90d": {
        "group": "Volatilität & Risiko",
        "track": "A (Spot)",
        "formula": "close_t / max(close_{t-89..t}) - 1",
        "hypothesis": "Ruhiger ATH-Trend vs. beschädigtes Marktregime.",
    },
    "taker_buy_imbalance_5d": {
        "group": "Spot-Volumen & Aggression",
        "track": "A (Spot)",
        "formula": "SMA5(taker_buy_quote_vol / quote_vol - 0.5)",
        "hypothesis": "Aggressive Käufe stützen Breakout-Qualität (Promo-Strukturbruch 2022–23 prüfen!).",
    },
    "vol_zscore_20d": {
        "group": "Spot-Volumen & Aggression",
        "track": "A (Spot)",
        "formula": "Rolling 20d Z-Score von ln(quote_vol)",
        "hypothesis": "Ungewöhnliches Volumen markiert Regimewechsel (Promo-Effekt 2022–23 prüfen!).",
    },
    "funding_zscore_30d": {
        "group": "Derivate-Kontext",
        "track": "B (Perp)",
        "formula": "Rolling 30d Z-Score von funding_24h_sum",
        "hypothesis": "Extrem positives Funding zeigt überfüllte gehebelte Longs.",
    },
    "perp_spot_basis_7d": {
        "group": "Derivate-Kontext",
        "track": "B (Perp)",
        "formula": "SMA7((perp_close - spot_close) / spot_close)",
        "hypothesis": "Spekulative Prämie vs. Abschlag als Stress-/Gier-Indikator.",
    },
}

# ---------------------------------------------------------------------------
# Strategy, labeling & validation defaults
# ---------------------------------------------------------------------------
R1_SMA_WINDOW = 50
R1_ALT_SMA_WINDOW = 100
R1_HYSTERESIS = 0.01
R2_SIGMA_TARGET = 0.30
R2_RV_WINDOW = 20
R2_REBALANCE_BAND = 0.10

LABEL_HORIZON_DAYS = 10
LABEL_RETURN_THRESHOLD = 0.015
META_THRESHOLD_TAU = 0.55
META_HYST_ENTER = 0.55
META_HYST_EXIT = 0.45
META_SOFT_LOW = 0.45
META_SOFT_HIGH = 0.65
META_SOFT_MIN_WEIGHT = 0.10
PURGE_EMBARGO_DAYS = 15

# Strategy catalog for backtests & paper-trading
PAPER_CANDIDATES: List[str] = [
    "R1",
    "R1_SMA100",
    "R2",
    "ML-LogReg-A",
    "ML-LightGBM-A",
    "ML-LogReg-B",
    "ML-LightGBM-B",
]

STRATEGY_LABELS: Dict[str, str] = {
    "B0": "B0: Buy & Hold (BTC)",
    "B1": "B1: Cash (0%)",
    "R1": "R1: Regime-Trend (SMA 50 ±1%)",
    "R1_SMA100": "R1b: Regime-Trend (SMA 100 ±1%)",
    "R2": "R2: Vol-Target (30%, Band 0.10)",
    "ML-LogReg-A": "2a: Meta-LogReg (Dataset A: Spot)",
    "ML-LogReg-A-HystVol": "2a-HystVol: Meta-LogReg (Hysterese 0.55/0.45 × R2 Vol)",
    "ML-LogReg-A-SoftVol": "2a-SoftVol: Meta-LogReg (Soft-Rampe 0.45–0.65 × R2 Vol)",
    "ML-LightGBM-A": "2b: Meta-LightGBM (Dataset A: Spot)",
    "ML-LogReg-B": "2a: Meta-LogReg (Dataset B: +Derivate)",
    "ML-LightGBM-B": "2b: Meta-LightGBM (Dataset B: +Derivate)",
}


@dataclass(frozen=True)
class FoldDefinition:
    fold_id: int
    name: str
    oos_start: str
    oos_end: str  # exclusive upper bound for dev folds; None = open-ended latest for Fold 4
    regime: str
    is_holdout: bool = False


FOLDS: List[FoldDefinition] = [
    FoldDefinition(
        fold_id=1,
        name="Fold 1",
        oos_start="2022-01-01",
        oos_end="2023-01-01",
        regime="2022 Crash / Bärenmarkt",
        is_holdout=False,
    ),
    FoldDefinition(
        fold_id=2,
        name="Fold 2",
        oos_start="2023-01-01",
        oos_end="2024-01-01",
        regime="2023 Chop / Erholung",
        is_holdout=False,
    ),
    FoldDefinition(
        fold_id=3,
        name="Fold 3",
        oos_start="2024-01-01",
        oos_end="2025-01-01",
        regime="2024 Bull / ETF-Regime",
        is_holdout=False,
    ),
]

FOLD_4_HOLDOUT = FoldDefinition(
    fold_id=4,
    name="Fold 4 (Final Holdout)",
    oos_start="2025-01-01",
    oos_end="2099-01-01",
    regime="2025+ Unberührter Abschlusstest",
    is_holdout=True,
)


def ensure_directories() -> None:
    """Create all local data directories if missing."""
    for d in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR, PAPER_DIR, AUDIT_DIR):
        d.mkdir(parents=True, exist_ok=True)
