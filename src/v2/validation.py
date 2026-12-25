"""Phase 3 Validation, Regimes, 1D-OAT Plateau, Block-Bootstrap & HoldoutVault v2.

NOTE: No ML-cargo-cult Purge/Embargo! Strategies M1/M2/M3 are strictly rule-based
with zero fitted parameters and zero forward labels. Validation uses:
- Fixed crisis/regime subperiods (Track 1: 2005–2024; Track 2: 2018–2024)
- Cross-generation-in-sample annotation for BTC 2018–2024
- Identical 1D One-at-a-Time (OAT) signal-parameter perturbations
  (`sigma_target` reported separately for MaxDD/CAGR scaling — NOT Sharpe plateau!)
- Stationary block bootstrap (block=20, n=5,000)
- Strict One-Shot HoldoutVaultV2 locking >= 2025-01-01
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.v2.backtest import V2BacktestResult, run_v2_backtest
from src.v2.config import (
    ANN_FACTOR_XETRA,
    COST_CONFIGS,
    DEFAULT_CAPITAL_EUR,
    DEFAULT_DELTA_BAND,
    DEFAULT_HORIZONS,
    DEFAULT_HYSTERESIS,
    DEFAULT_SIGMA_TARGET,
    HOLDOUT_CONFIRM_PHRASE,
    HOLDOUT_START_DATE,
    V2_HOLDOUT_AUDIT_PATH,
    V2_HOLDOUT_RESULT_PATH,
)
from src.v2.signals import compute_portfolio_target_weights

REGIMES_TRACK1 = [
    ("2008-2009", "2008-01-01", "2009-12-31", "GFC / Finanzkrise"),
    ("2011-2012", "2011-01-01", "2012-12-31", "Eurokrise / Gold-Peak"),
    ("2013-2019", "2013-01-01", "2019-12-31", "Niedrigzins / Bullenmarkt"),
    ("2020", "2020-01-01", "2020-12-31", "COVID-Crash & V-Reversal"),
    ("2022", "2022-01-01", "2022-12-31", "Inflations- & Zinsschock"),
    ("2023-2024", "2023-01-01", "2024-12-31", "Erholung & KI-Rally"),
]

REGIMES_TRACK2 = [
    ("2018-2021", "2018-01-01", "2021-12-31", "Krypto-Winter + COVID + Bullrun (Cross-Gen IS)"),
    ("2022", "2022-01-01", "2022-12-31", "Krypto- & Zins-Crash (Cross-Gen IS)"),
    ("2023-2024", "2023-01-01", "2024-12-31", "Erholung & Bullrun (Cross-Gen IS)"),
]


def compute_regime_breakdown(curve: pd.DataFrame, regimes: List[tuple[str, str, str, str]]) -> Dict[str, Dict[str, Any]]:
    """Slice pre-computed daily curve into fixed macro/crisis regimes."""
    out: Dict[str, Dict[str, Any]] = {}
    for key, r0, r1, label in regimes:
        sub = curve[(curve["exec_date"] >= r0) & (curve["exec_date"] <= r1)]
        if len(sub) < 10:
            continue
        r_net = sub["net_return_pre"].to_numpy(dtype=np.float64)
        r_rf = sub["rf_daily"].to_numpy(dtype=np.float64)
        r_ex = r_net - r_rf
        eq = sub["equity_pre"].to_numpy(dtype=np.float64)
        start_eq = eq[0] / (1.0 + r_net[0]) if (1.0 + r_net[0]) > 0 else eq[0]
        yrs = len(sub) / ANN_FACTOR_XETRA
        tot_ret = (eq[-1] / start_eq) - 1.0
        cagr = ((eq[-1] / start_eq) ** (1.0 / yrs) - 1.0) if (yrs > 0 and eq[-1] > 0 and start_eq > 0) else 0.0
        std_ex = float(np.std(r_ex, ddof=1)) if len(r_ex) > 1 else 0.0
        ex_sh = (float(np.mean(r_ex)) / std_ex * np.sqrt(ANN_FACTOR_XETRA)) if std_ex > 1e-12 else 0.0
        eq_f = np.concatenate(([start_eq], eq))
        dd = float((eq_f / np.maximum.accumulate(eq_f) - 1.0).min())
        out[key] = {
            "label": label,
            "days": int(len(sub)),
            "total_return_pct": round(tot_ret * 100.0, 2),
            "cagr_pct": round(cagr * 100.0, 2),
            "excess_sharpe": round(ex_sh, 4),
            "max_drawdown_pct": round(dd * 100.0, 2),
        }
    return out


def stationary_block_bootstrap(
    curve_m: pd.DataFrame,
    curve_b0b: Optional[pd.DataFrame] = None,
    block_len: int = 20,
    n_resamples: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stationary block bootstrap (expected block=20 trading days) for 95% CIs."""
    r_net = curve_m["net_return_pre"].to_numpy(dtype=np.float64)
    r_rf = curve_m["rf_daily"].to_numpy(dtype=np.float64)
    r_ex = r_net - r_rf
    n = len(r_ex)
    if n < 40:
        return {"n_days": n, "error": "Too short for bootstrap"}

    rng = np.random.default_rng(seed)
    p_new = 1.0 / float(block_len)

    # Pre-generate index matrices in batches for speed and low memory.
    sh_samples = np.empty(n_resamples, dtype=np.float64)
    dd_diff_samples = np.empty(n_resamples, dtype=np.float64) if (curve_b0b is not None and len(curve_b0b) == n) else None
    r_b0 = curve_b0b["net_return_pre"].to_numpy(dtype=np.float64) if dd_diff_samples is not None else None

    for b in range(n_resamples):
        idx = np.empty(n, dtype=np.int64)
        cur = int(rng.integers(0, n))
        for t in range(n):
            if t > 0 and rng.random() < p_new:
                cur = int(rng.integers(0, n))
            else:
                cur = (cur + 1) % n if t > 0 else cur
            idx[t] = cur

        s_ex = r_ex[idx]
        sd = float(np.std(s_ex, ddof=1))
        sh_samples[b] = (float(np.mean(s_ex)) / sd * np.sqrt(ANN_FACTOR_XETRA)) if sd > 1e-12 else 0.0

        if dd_diff_samples is not None and r_b0 is not None:
            eq_m = np.cumprod(1.0 + r_net[idx])
            eq_b = np.cumprod(1.0 + r_b0[idx])
            dd_m = float((eq_m / np.maximum.accumulate(eq_m) - 1.0).min())
            dd_b = float((eq_b / np.maximum.accumulate(eq_b) - 1.0).min())
            # Positive value means M had smaller drawdown than B0b (since both dd <= 0)
            dd_diff_samples[b] = (dd_m - dd_b) * 100.0

    out: Dict[str, Any] = {
        "n_days": int(n),
        "block_len": int(block_len),
        "n_resamples": int(n_resamples),
        "excess_sharpe_ci95": [
            round(float(np.percentile(sh_samples, 2.5)), 4),
            round(float(np.percentile(sh_samples, 97.5)), 4),
        ],
        "prob_excess_sharpe_gt_0": round(float(np.mean(sh_samples > 0.0)), 4),
    }
    if dd_diff_samples is not None:
        out["dd_improvement_vs_b0b_pct_ci95"] = [
            round(float(np.percentile(dd_diff_samples, 2.5)), 2),
            round(float(np.percentile(dd_diff_samples, 97.5)), 2),
        ]
    return out


def run_oat_sensitivity(
    panel_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    assets: List[str],
    base_horizons: tuple[int, ...],
    buckets: Dict[str, float],
    w_max: Dict[str, float],
    eval_start: str,
    eval_end: str,
    venue_mode: str = "option1_flatex",
    initial_capital: float = DEFAULT_CAPITAL_EUR,
    strategy_id: str = "M2",
) -> Dict[str, Any]:
    """Run strict 1D One-at-a-Time (OAT) sensitivity on signal parameters at Scenario B (2x stress).

    CRITICAL RULE (docs/v2/04):
    - Signal plateau uses ONLY: horizon scale {0.8, 1.0, 1.2}, hysteresis {0, 0.5, 1.0, 1.5, 2.0}%,
      and delta_band {3, 5, 7}%.
    - `sigma_target` {9, 12, 15}% is reported SEPARATELY for MaxDD/CAGR scaling —
      it MUST NOT enter the Sharpe plateau score!
    """
    cost_b = COST_CONFIGS[(venue_mode, "B")]

    def _eval(horizons=base_horizons, hyst=DEFAULT_HYSTERESIS, band=DEFAULT_DELTA_BAND, sigma=DEFAULT_SIGMA_TARGET) -> Dict[str, Any]:
        w, s, _ = compute_portfolio_target_weights(
            panel_df, assets, horizons=horizons, hysteresis=hyst, buckets=buckets,
            sigma_target=sigma, w_max=w_max,
        )
        res = run_v2_backtest(
            panel_df, rates_df, assets, w, s, cost_b, strategy_id,
            eval_start=eval_start, eval_end=eval_end,
            initial_capital=initial_capital, delta_band=band,
        )
        return {
            "excess_sharpe_B": res.metrics["excess_sharpe"],
            "cagr_pre_B": res.metrics["cagr_pre_pct"],
            "max_dd_B": res.metrics["max_drawdown_pct"],
            "cost_drag_B": res.metrics["total_cost_drag_pct_pa"],
            "orders_per_yr": res.metrics["orders_per_year"],
        }

    # 1. Common horizon scaling {0.8, 1.0, 1.2}
    h_rows = []
    for mult in (0.8, 1.0, 1.2):
        hs = tuple(max(5, int(round(h * mult))) for h in base_horizons)
        r = _eval(horizons=hs)
        h_rows.append({"param": f"x{mult:.1f} {hs}", "is_default": abs(mult - 1.0) < 1e-9, **r})

    # 2. Hysteresis {0.0, 0.5, 1.0, 1.5, 2.0}%
    hy_rows = []
    for hy in (0.0, 0.005, 0.010, 0.015, 0.020):
        r = _eval(hyst=hy)
        hy_rows.append({"param": f"{hy*100:.1f}%", "is_default": abs(hy - DEFAULT_HYSTERESIS) < 1e-9, **r})

    # 3. Rebalance band {3, 5, 7}%
    b_rows = []
    for bd in (0.03, 0.05, 0.07):
        r = _eval(band=bd)
        b_rows.append({"param": f"{bd*100:.0f}%", "is_default": abs(bd - DEFAULT_DELTA_BAND) < 1e-9, **r})

    # 4. Separate sigma_target scaling check (NOT included in Sharpe plateau score!)
    sig_rows = []
    for sg in (0.09, 0.12, 0.15):
        r = _eval(sigma=sg)
        sig_rows.append({"param": f"{sg*100:.0f}%", "is_default": abs(sg - DEFAULT_SIGMA_TARGET) < 1e-9, **r})

    # Aggregate strictly across the 3 signal axes (excluding sigma_target!)
    signal_sharpes = [row["excess_sharpe_B"] for grp in (h_rows, hy_rows, b_rows) for row in grp]
    default_sh = next(row["excess_sharpe_B"] for row in h_rows if row["is_default"])
    worst_sh = min(signal_sharpes)
    drop_pct = ((default_sh - worst_sh) / default_sh * 100.0) if default_sh > 1e-12 else 100.0

    return {
        "strategy_id": strategy_id,
        "venue_mode": venue_mode,
        "initial_capital_eur": initial_capital,
        "signal_axes": {
            "horizon_scale": h_rows,
            "hysteresis_pct": hy_rows,
            "delta_band_pct": b_rows,
        },
        "sigma_target_scaling_only": sig_rows,
        "plateau_summary": {
            "default_excess_sharpe_B": round(default_sh, 4),
            "worst_neighbor_excess_sharpe_B": round(worst_sh, 4),
            "best_neighbor_excess_sharpe_B": round(max(signal_sharpes), 4),
            "drop_pct_from_default": round(drop_pct, 2),
            "sigma_target_excluded_from_plateau": True,
        },
    }


class HoldoutVaultV2:
    """Strict one-shot lock for v2 Holdout (trade_date >= 2025-01-01)."""

    def __init__(
        self,
        audit_path: Path = V2_HOLDOUT_AUDIT_PATH,
        result_path: Path = V2_HOLDOUT_RESULT_PATH,
    ) -> None:
        self.audit_path = Path(audit_path)
        self.result_path = Path(result_path)

    def _append_log(self, entry: Dict[str, Any]) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def get_status(self) -> Dict[str, Any]:
        entries: List[Dict[str, Any]] = []
        if self.audit_path.exists():
            for line in self.audit_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entries.append(json.loads(line))
        executed = [e for e in entries if e.get("event") == "EXECUTED"]
        return {
            "unlocked": len(executed) > 0,
            "status_label": "ALREADY_EXECUTED" if executed else "LOCKED",
            "holdout_start_date": HOLDOUT_START_DATE,
            "n_executions": len(executed),
            "n_audit_entries": len(entries),
            "last_execution": executed[-1] if executed else None,
        }

    def execute_once(
        self,
        candidate_id: str,
        confirmation_phrase: str,
        runner_fn: Callable[[str], Dict[str, Any]],
        confirmed_by: str = "user",
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        if confirmation_phrase.strip() != HOLDOUT_CONFIRM_PHRASE:
            self._append_log({"timestamp_utc": now, "event": "REJECTED_PHRASE", "candidate_id": candidate_id, "confirmed_by": confirmed_by})
            raise ValueError(f"Invalid confirmation phrase. Expected exactly: {HOLDOUT_CONFIRM_PHRASE!r}")

        status = self.get_status()
        if status["unlocked"]:
            self._append_log({"timestamp_utc": now, "event": "BLOCKED_SECOND_RUN", "candidate_id": candidate_id, "confirmed_by": confirmed_by})
            raise RuntimeError("v2 Holdout vault already consumed — second evaluation is permanently forbidden.")

        result = runner_fn(candidate_id)
        self.result_path.parent.mkdir(parents=True, exist_ok=True)
        self.result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        self._append_log(
            {
                "timestamp_utc": now,
                "event": "EXECUTED",
                "candidate_id": candidate_id,
                "confirmed_by": confirmed_by,
                "holdout_start_date": HOLDOUT_START_DATE,
            }
        )
        return result
