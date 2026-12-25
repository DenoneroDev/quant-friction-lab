"""Central configuration for Quant Friction Lab v2 (docs/v2/ specification).

Strict isolation from v1:
- All v2 data lives under `data/v2/`.
- v2 Holdout access audit log lives at `data/audit/v2_holdout_access.jsonl`.
- Verified Phase-0 broker fees, tickers, TERs, and AT tax parameters are frozen here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_V2_DIR = ROOT_DIR / "data" / "v2"
RAW_V2_DIR = DATA_V2_DIR / "raw"
RAW_YAHOO_DIR = RAW_V2_DIR / "yahoo"
RAW_ECB_DIR = RAW_V2_DIR / "ecb"
RAW_BINANCE_1H_DIR = RAW_V2_DIR / "binance_1h"
PROCESSED_V2_DIR = DATA_V2_DIR / "processed"
REPORTS_V2_DIR = DATA_V2_DIR / "reports"
PAPER_V2_DIR = DATA_V2_DIR / "paper"
AUDIT_DIR = ROOT_DIR / "data" / "audit"

TRACK1_PANEL_PATH = PROCESSED_V2_DIR / "panel_track1_us_proxy.parquet"
TRACK2_PANEL_PATH = PROCESSED_V2_DIR / "panel_track2_eur.parquet"
RATES_ESTR_PATH = PROCESSED_V2_DIR / "rates_eur_estr.parquet"
DATA_QUALITY_V2_PATH = PROCESSED_V2_DIR / "data_quality_v2.json"

V2_DEV_SUMMARY_PATH = REPORTS_V2_DIR / "v2_dev_summary.json"
V2_TRACK1_CURVES_PATH = REPORTS_V2_DIR / "v2_track1_curves.parquet"
V2_TRACK2_CURVES_PATH = REPORTS_V2_DIR / "v2_track2_curves.parquet"
V2_HOLDOUT_AUDIT_PATH = AUDIT_DIR / "v2_holdout_access.jsonl"
V2_HOLDOUT_RESULT_PATH = REPORTS_V2_DIR / "v2_holdout_result.json"

# ---------------------------------------------------------------------------
# Universe & Verified Phase-0 Tickers
# ---------------------------------------------------------------------------
TRACK1_ASSETS: List[str] = ["EQ_WORLD", "GOLD"]
TRACK2_ASSETS: List[str] = ["EQ_WORLD", "GOLD", "BTC"]

TICKER_MAP_TRACK1: Dict[str, str] = {
    "EQ_WORLD": "SPY",
    "GOLD": "GLD",
}

TICKER_MAP_TRACK2: Dict[str, str] = {
    "EQ_WORLD": "EUNL.DE",   # IE00B4L5Y983, TER 0.20%, ÖKB Meldefonds = Yes
    "GOLD": "EWG2.SG",       # DE000EWG2LD7, TER 0.00%, no Flatex custody fee
    "BTC": "VBTC.DE",        # DE000A28M8D0, TER 1.00%, XETRA EUR (launched 2020-11-19)
}
GOLD_CROSSCHECK_TICKER = "4GLD.DE"

# Annualized TER drag for pre-ETP BTC proxy (VBTC.DE = 1.00% p.a.)
VBTC_TER_ANNUAL = 0.0100

# Date boundaries
TRACK1_DEV_START = "2005-01-01"
TRACK1_DEV_END = "2024-12-31"
TRACK2_DEV_START = "2018-01-01"
TRACK2_DEV_END = "2024-12-31"
HOLDOUT_START_DATE = "2025-01-01"
HOLDOUT_CONFIRM_PHRASE = "UNLOCK V2 HOLDOUT ONCE"

# Binance 0%-fee promo window (metadata annotation only)
PROMO_START_DATE = "2022-07-08"
PROMO_END_DATE = "2023-03-22"

# Timezone & Exchange calendar
XETRA_TZ = "Europe/Berlin"
XETRA_OPEN_HOUR_MIN = (9, 0)
XETRA_CLOSE_HOUR_MIN = (17, 35)
ANN_FACTOR_XETRA = 252.0

# ---------------------------------------------------------------------------
# Pre-Registered Strategy Parameters (docs/v2/03_portfolio_and_signal_architecture.md)
# ---------------------------------------------------------------------------
DEFAULT_HORIZONS: Tuple[int, ...] = (20, 60, 120)
SINGLE_HORIZON_M1: Tuple[int, ...] = (60,)
DEFAULT_HYSTERESIS: float = 0.01
DEFAULT_RV_WINDOW: int = 20
DEFAULT_SIGMA_TARGET: float = 0.12
DEFAULT_DELTA_BAND: float = 0.05
DEFAULT_MIN_WEIGHT: float = 0.05

DEFAULT_BUCKETS_TRACK2: Dict[str, float] = {
    "EQ_WORLD": 0.40,
    "GOLD": 0.40,
    "BTC": 0.20,
}
EQUAL_BUCKETS_TRACK2: Dict[str, float] = {
    "EQ_WORLD": 1.0 / 3.0,
    "GOLD": 1.0 / 3.0,
    "BTC": 1.0 / 3.0,
}
W_MAX_TRACK2: Dict[str, float] = {
    "EQ_WORLD": 0.50,
    "GOLD": 0.50,
    "BTC": 0.25,
}
W_MAX_EQUAL_TRACK2: Dict[str, float] = {
    "EQ_WORLD": 0.50,
    "GOLD": 0.50,
    "BTC": 0.42,
}

DEFAULT_BUCKETS_TRACK1: Dict[str, float] = {
    "EQ_WORLD": 0.50,
    "GOLD": 0.50,
}
W_MAX_TRACK1: Dict[str, float] = {
    "EQ_WORLD": 0.625,
    "GOLD": 0.625,
}

# Capital & minimum order sizes
DEFAULT_CAPITAL_EUR = 10_000.0
CAPITAL_LEVELS_EUR: Tuple[float, ...] = (10_000.0, 25_000.0, 50_000.0)
MIN_ORDER_EUR_OPTION1 = 1_000.0
MIN_ORDER_EUR_OPTION2 = 500.0
SEPA_TRANSFER_MIN_EUR = 1_500.0
SEPA_TRANSFER_DAYS = 2

# Tax & Cash Interest (AT-KESt, moving average cost basis, NOT FIFO)
AT_KEST_RATE = 0.275
AGE_ANNUAL_RATE_EQ_WORLD = 0.005  # conservative annual tax drag on accumulating ETF
CASH_RATE_SPREAD_FLOOR = 0.0025   # realistic bank margin below €STR: max(0, €STR - 0.25%)

# v1-R2 legacy comparison parameters (BTC-only)
V1_R2_SMA_WINDOW = 50
V1_R2_HYSTERESIS = 0.01
V1_R2_SIGMA_TARGET = 0.30
V1_R2_RV_WINDOW = 20
V1_R2_REBALANCE_BAND = 0.10


# ---------------------------------------------------------------------------
# Cost Models (Verified Phase-0 Retail Fee Schedules, Taker-Only)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VenueCostConfig:
    scenario_key: str   # "A" or "B"
    venue_mode: str     # "option1_flatex" or "option2_ibkr_kraken"
    min_order_eur: float
    # Option 1 (Flatex AT XETRA tiered fixed fees incl. ~2.10 EUR exchange fees)
    flatex_tier1_fee: float = 8.00    # <= 3,500 EUR
    flatex_tier2_fee: float = 12.00   # 3,500.01 - 12,500 EUR
    flatex_tier3_fee: float = 22.00   # > 12,500 EUR
    flatex_var_slip: float = 0.0010   # 10 bps half-spread + slippage
    # Option 2 (IBKR XETRA Tiered + Kraken Pro EUR Spot Tier 1/2)
    ibkr_rate: float = 0.0005         # 0.05%
    ibkr_min_fee: float = 1.25
    ibkr_max_fee: float = 29.00
    ibkr_slip: float = 0.0005         # 5 bps
    kraken_tier1_taker: float = 0.0080  # <= 2,500 EUR 30d vol
    kraken_tier2_taker: float = 0.0060  # 2,500 - 10,000 EUR 30d vol
    kraken_slip: float = 0.0005         # 5 bps

    def order_cost_eur(self, asset_id: str, notional_eur: float, rolling_crypto_30d_vol: float = 0.0) -> float:
        """Compute exact one-way taker fee + half-spread/slippage in EUR."""
        notional = abs(float(notional_eur))
        if notional <= 1e-12:
            return 0.0
        if self.venue_mode == "option1_flatex":
            if notional <= 3_500.0:
                fix = self.flatex_tier1_fee
            elif notional <= 12_500.0:
                fix = self.flatex_tier2_fee
            else:
                fix = self.flatex_tier3_fee
            return fix + notional * self.flatex_var_slip

        if self.venue_mode == "option2_ibkr_kraken":
            if asset_id == "BTC":
                taker = self.kraken_tier2_taker if rolling_crypto_30d_vol > 2_500.0 else self.kraken_tier1_taker
                return notional * (taker + self.kraken_slip)
            fee = min(max(notional * self.ibkr_rate, self.ibkr_min_fee), self.ibkr_max_fee)
            return fee + notional * self.ibkr_slip

        raise ValueError(f"Unknown venue_mode: {self.venue_mode}")

    def approx_var_rate(self, asset_id: str, rolling_crypto_30d_vol: float = 0.0) -> float:
        if self.venue_mode == "option1_flatex":
            return self.flatex_var_slip
        if asset_id == "BTC":
            return (self.kraken_tier2_taker if rolling_crypto_30d_vol > 2_500.0 else self.kraken_tier1_taker) + self.kraken_slip
        return self.ibkr_rate + self.ibkr_slip


COST_CONFIGS: Dict[Tuple[str, str], VenueCostConfig] = {
    ("option1_flatex", "A"): VenueCostConfig(
        scenario_key="A",
        venue_mode="option1_flatex",
        min_order_eur=MIN_ORDER_EUR_OPTION1,
        flatex_tier1_fee=8.00,
        flatex_tier2_fee=12.00,
        flatex_tier3_fee=22.00,
        flatex_var_slip=0.0010,
    ),
    ("option1_flatex", "B"): VenueCostConfig(
        scenario_key="B",
        venue_mode="option1_flatex",
        min_order_eur=MIN_ORDER_EUR_OPTION1,
        flatex_tier1_fee=16.00,
        flatex_tier2_fee=24.00,
        flatex_tier3_fee=44.00,
        flatex_var_slip=0.0020,
    ),
    ("option2_ibkr_kraken", "A"): VenueCostConfig(
        scenario_key="A",
        venue_mode="option2_ibkr_kraken",
        min_order_eur=MIN_ORDER_EUR_OPTION2,
        ibkr_rate=0.0005,
        ibkr_min_fee=1.25,
        ibkr_max_fee=29.00,
        ibkr_slip=0.0005,
        kraken_tier1_taker=0.0080,
        kraken_tier2_taker=0.0060,
        kraken_slip=0.0005,
    ),
    ("option2_ibkr_kraken", "B"): VenueCostConfig(
        scenario_key="B",
        venue_mode="option2_ibkr_kraken",
        min_order_eur=MIN_ORDER_EUR_OPTION2,
        ibkr_rate=0.0010,
        ibkr_min_fee=2.50,
        ibkr_max_fee=58.00,
        ibkr_slip=0.0010,
        kraken_tier1_taker=0.0160,
        kraken_tier2_taker=0.0120,
        kraken_slip=0.0010,
    ),
}

# Strategy registry (fixed pre-registration budget = 7)
STRATEGY_ORDER_TRACK2: List[str] = ["B0a", "B0b", "B1", "v1-R2", "M1", "M2", "M3"]
STRATEGY_ORDER_TRACK1: List[str] = ["B0a", "B0b", "B1", "M1", "M2"]

STRATEGY_LABELS_V2: Dict[str, str] = {
    "B0a": "B0a: Static Buy & Hold (40/40/20, jährl. Reb., steuerstundend)",
    "B0b": "B0b: Vol-Matched Buy & Hold + €STR-Cash",
    "B1": "B1: 100% CASH_EUR (€STR)",
    "v1-R2": "v1-R2: BTC-only Erbe (SMA 50 ±1%, σ=30%, Band 0.10)",
    "M1": "M1: Single-Horizon Multi-Asset (H={60}, 40/40/20)",
    "M2": "M2: Multi-Horizont Multi-Asset (H={20,60,120}, 40/40/20)",
    "M3": "M3: Multi-Horizont Equal-Buckets (H={20,60,120}, 1/3-1/3-1/3)",
}

# Public endpoints (zero API keys)
YAHOO_CHART_BASE = "https://query1.finance.yahoo.com/v8/finance/chart"
ECB_DATA_BASE = "https://data-api.ecb.europa.eu/service/data"
BINANCE_VISION_BASE = "https://data.binance.vision"


def ensure_v2_directories() -> None:
    """Create all local v2 data directories if missing."""
    for d in (
        RAW_V2_DIR,
        RAW_YAHOO_DIR,
        RAW_ECB_DIR,
        RAW_BINANCE_1H_DIR,
        PROCESSED_V2_DIR,
        REPORTS_V2_DIR,
        PAPER_V2_DIR,
        AUDIT_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
