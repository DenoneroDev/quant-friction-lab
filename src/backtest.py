"""Leak-free, transparent daily/bar backtest engine for Quant Friction Lab.

Implements the exact equations from docs/04_backtest_and_validation.md:
- Signal w_t is computed at decision_time_utc[t] (Close_t) using only data <= Close_t.
- Virtual taker order executes at Open_{t+1}.
- Holding-period open-to-open asset return: r_{t+1}^{open} = Open_{t+2} / Open_{t+1} - 1.
- Drifted weight before rebalancing at Open_{t+1}:
      w_{t-1}^{drifted} = (w_{t-1} * (1 + r_t^{open})) / (1 + w_{t-1} * r_t^{open})
- Rebalance delta: delta_w_t = |w_exec_t - w_{t-1}^{drifted}|.
- Cost deduction: Cost_t = delta_w_t * (fee_one_way + slippage_one_way).
- Net return: r_{t+1}^{net} = w_exec_t * r_{t+1}^{open} - Cost_t.
- Equity update: E_{t+1} = E_t * (1 + r_{t+1}^{net}).
- Cash interest is strictly 0% (conservative).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from src.config import (
    COST_SCENARIO_ORDER,
    COST_SCENARIOS,
    CostScenario,
    INITIAL_CAPITAL_EUR,
)

PERIODS_PER_YEAR_1D = 365.0


def apply_rebalance_band(
    target_w: float,
    prev_drifted_w: float,
    band: float = 0.0,
    force_zero_exit: bool = True,
) -> float:
    """Apply symmetric rebalancing band shared by backtester and paper engine."""
    target_w = float(np.clip(target_w, 0.0, 1.0))
    if band <= 0.0:
        return target_w
    if force_zero_exit and target_w == 0.0 and prev_drifted_w > 0.0:
        return 0.0
    if prev_drifted_w == 0.0 and target_w > 0.0:
        return target_w
    if abs(target_w - prev_drifted_w) > band:
        return target_w
    return prev_drifted_w


@dataclass
class BacktestResult:
    strategy_id: str
    cost_key: str
    cost_roundtrip_bps: float
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: Dict[str, Any]
    regime_metrics: Dict[str, Dict[str, Any]]
    monthly_returns: List[Dict[str, Any]]


def _compute_metrics_from_curve(
    curve: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float,
    periods_per_year: float = PERIODS_PER_YEAR_1D,
) -> Dict[str, Any]:
    if curve.empty:
        return {
            "bars": 0,
            "years": 0.0,
            "final_equity_eur": round(initial_capital, 2),
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar": 0.0,
            "n_completed_trades": 0,
            "n_1d_trades": 0,
            "n_le_3d_trades": 0,
            "median_holding_days": 0.0,
            "win_rate_pct": 0.0,
            "net_expectancy_eur": 0.0,
            "net_expectancy_pct": 0.0,
            "profit_factor": 0.0,
            "annual_turnover": 0.0,
            "fee_drag_pct_pa": 0.0,
            "total_cost_eur": 0.0,
            "time_in_market_pct": 0.0,
            "avg_exposure_pct": 0.0,
            "max_single_trade_profit_share_pct": 0.0,
        }

    net_r = curve["net_return"].to_numpy(dtype=np.float64)
    equity = curve["equity_eur"].to_numpy(dtype=np.float64)
    n_bars = len(curve)
    years = n_bars / periods_per_year

    start_eq = float(equity[0] / (1.0 + net_r[0])) if (1.0 + net_r[0]) > 0 else initial_capital
    end_eq = float(equity[-1])
    total_return = (end_eq / start_eq) - 1.0 if start_eq > 0 else 0.0
    cagr = ((end_eq / start_eq) ** (1.0 / years) - 1.0) if (years > 0 and end_eq > 0 and start_eq > 0) else 0.0

    std_r = float(np.std(net_r, ddof=1)) if n_bars > 1 else 0.0
    ann_vol = std_r * np.sqrt(periods_per_year)
    mean_r = float(np.mean(net_r))
    sharpe = (mean_r / std_r * np.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0

    downside = np.minimum(net_r, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2))) if n_bars > 0 else 0.0
    sortino = (mean_r / downside_dev * np.sqrt(periods_per_year)) if downside_dev > 1e-12 else 0.0

    # Peak includes starting equity so drawdowns on bar 0 are captured accurately.
    eq_with_start = np.concatenate(([start_eq], equity))
    running_max = np.maximum.accumulate(eq_with_start)
    dd_series = (eq_with_start / running_max) - 1.0
    max_dd = float(dd_series.min())  # <= 0.0
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    # Trade-level statistics (completed roundtrips; exclude unclosed terminal position for N_RT).
    if not trades.empty:
        completed = trades[~trades["is_open"]].copy()
    else:
        completed = pd.DataFrame()

    n_completed = int(len(completed))
    if n_completed > 0:
        pnl = completed["net_pnl_eur"].to_numpy(dtype=np.float64)
        ret_pct = completed["net_return_pct"].to_numpy(dtype=np.float64)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        win_rate_pct = float(len(wins) / n_completed * 100.0)
        net_exp_eur = float(np.mean(pnl))
        net_exp_pct = float(np.mean(ret_pct))
        gross_win = float(np.sum(wins))
        gross_loss = float(abs(np.sum(losses)))
        profit_factor = (gross_win / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)
        total_net_profit = float(np.sum(pnl))
        max_single_win = float(np.max(wins)) if len(wins) > 0 else 0.0
        if total_net_profit > 0 and max_single_win > 0:
            max_share_pct = float(max_single_win / total_net_profit * 100.0)
        elif max_single_win > 0 and total_net_profit <= 0:
            max_share_pct = 100.0
        else:
            max_share_pct = 0.0
        holding_arr = completed["holding_days"].to_numpy(dtype=np.float64)
        n_1d_trades = int(np.sum(holding_arr == 1.0))
        n_le_3d_trades = int(np.sum(holding_arr <= 3.0))
        median_holding_days = round(float(np.median(holding_arr)), 2)
    else:
        win_rate_pct = 0.0
        net_exp_eur = 0.0
        net_exp_pct = 0.0
        profit_factor = 0.0
        max_share_pct = 0.0
        n_1d_trades = 0
        n_le_3d_trades = 0
        median_holding_days = 0.0

    total_turnover = float(curve["delta_w"].sum())
    annual_turnover = total_turnover / years if years > 0 else 0.0
    total_cost_frac = float(curve["cost_frac"].sum())
    fee_drag_pct_pa = (total_cost_frac / years * 100.0) if years > 0 else 0.0
    total_cost_eur = float(curve["cost_eur"].sum())
    time_in_market_pct = float((curve["executed_weight"] > 1e-9).mean() * 100.0)
    avg_exposure_pct = float(curve["executed_weight"].mean() * 100.0)

    return {
        "bars": int(n_bars),
        "years": round(float(years), 4),
        "final_equity_eur": round(end_eq, 2),
        "total_return_pct": round(total_return * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 4),
        "n_completed_trades": n_completed,
        "n_1d_trades": n_1d_trades,
        "n_le_3d_trades": n_le_3d_trades,
        "median_holding_days": median_holding_days,
        "win_rate_pct": round(win_rate_pct, 2),
        "net_expectancy_eur": round(net_exp_eur, 2),
        "net_expectancy_pct": round(net_exp_pct, 3),
        "profit_factor": round(profit_factor, 3),
        "annual_turnover": round(annual_turnover, 3),
        "fee_drag_pct_pa": round(fee_drag_pct_pa, 3),
        "total_cost_eur": round(total_cost_eur, 2),
        "time_in_market_pct": round(time_in_market_pct, 2),
        "avg_exposure_pct": round(avg_exposure_pct, 2),
        "max_single_trade_profit_share_pct": round(max_share_pct, 2),
    }


def _compute_monthly_returns(curve: pd.DataFrame) -> List[Dict[str, Any]]:
    if curve.empty:
        return []
    tmp = curve[["exec_open_time_utc", "net_return"]].copy()
    tmp["year"] = tmp["exec_open_time_utc"].dt.year
    tmp["month"] = tmp["exec_open_time_utc"].dt.month
    grouped = (
        tmp.groupby(["year", "month"], as_index=False)["net_return"]
        .apply(lambda s: float((1.0 + s).prod() - 1.0) * 100.0)
    )
    return [
        {"year": int(r["year"]), "month": int(r["month"]), "return_pct": round(float(r["net_return"]), 2)}
        for _, r in grouped.iterrows()
    ]


def run_backtest(
    df: pd.DataFrame,
    target_weights: pd.Series,
    cost_scenario: CostScenario,
    strategy_id: str = "strategy",
    initial_capital: float = INITIAL_CAPITAL_EUR,
    rebalance_band: float = 0.0,
    force_zero_exit: bool = True,
    eval_start: Optional[pd.Timestamp | str] = None,
    eval_end: Optional[pd.Timestamp | str] = None,
    periods_per_year: float = PERIODS_PER_YEAR_1D,
) -> BacktestResult:
    """Run leak-free Close_t -> Open_{t+1} backtest over df.

    Requires columns: `decision_time_utc`, `open_time_utc`, `open`.
    `target_weights` must be aligned by index/position with `df`.
    `eval_start` / `eval_end` slice the evaluation window on `decision_time_utc`
    (inclusive start, exclusive end) AFTER computing shifted Open_{t+1} / Open_{t+2}
    prices so boundary transitions are exact and never silently dropped.
    """
    work = df[["open_time_utc", "decision_time_utc", "open"]].copy().reset_index(drop=True)
    work["open_time_utc"] = pd.to_datetime(work["open_time_utc"], utc=True).dt.as_unit("ns")
    work["decision_time_utc"] = pd.to_datetime(work["decision_time_utc"], utc=True).dt.as_unit("ns")

    w_raw = pd.Series(target_weights).reset_index(drop=True).fillna(0.0).astype("float64")
    if len(w_raw) != len(work):
        raise ValueError(f"target_weights length {len(w_raw)} != df length {len(work)}")
    work["target_weight"] = np.clip(w_raw.to_numpy(dtype=np.float64), 0.0, 1.0)

    # Strict next-open execution & holding period Open_{t+1} -> Open_{t+2}.
    work["exec_open_time_utc"] = work["open_time_utc"].shift(-1)
    work["exit_open_time_utc"] = work["open_time_utc"].shift(-2)
    work["exec_open_price"] = work["open"].shift(-1)
    work["exit_open_price"] = work["open"].shift(-2)
    work["asset_return_open"] = (work["exit_open_price"] / work["exec_open_price"]) - 1.0

    # Drop trailing rows lacking Open_{t+1} or Open_{t+2}.
    work = work.dropna(subset=["exec_open_price", "exit_open_price", "asset_return_open"]).reset_index(drop=True)

    # Slice evaluation period on decision_time_utc (Wait: decision at t fills at Open_{t+1}).
    # Using decision_time_utc in [eval_start, eval_end) covers trades decided inside that fold.
    if eval_start is not None:
        es = pd.Timestamp(eval_start)
        es = es.tz_localize("UTC") if es.tzinfo is None else es.tz_convert("UTC")
        work = work[work["decision_time_utc"] >= es].copy()
    if eval_end is not None:
        ee = pd.Timestamp(eval_end)
        ee = ee.tz_localize("UTC") if ee.tzinfo is None else ee.tz_convert("UTC")
        work = work[work["decision_time_utc"] < ee].copy()
    work = work.reset_index(drop=True)

    if work.empty:
        empty_curve = pd.DataFrame(
            columns=[
                "decision_time_utc",
                "exec_open_time_utc",
                "exit_open_time_utc",
                "exec_open_price",
                "exit_open_price",
                "target_weight",
                "executed_weight",
                "drifted_weight_before",
                "delta_w",
                "asset_return_open",
                "cost_frac",
                "cost_eur",
                "net_return",
                "equity_eur",
                "drawdown",
            ]
        )
        empty_trades = pd.DataFrame(
            columns=[
                "entry_time_utc",
                "exit_time_utc",
                "entry_price",
                "exit_price",
                "holding_days",
                "avg_weight",
                "gross_pnl_eur",
                "cost_eur",
                "net_pnl_eur",
                "net_return_pct",
                "is_open",
            ]
        )
        return BacktestResult(
            strategy_id=strategy_id,
            cost_key=cost_scenario.key,
            cost_roundtrip_bps=cost_scenario.roundtrip_bps,
            equity_curve=empty_curve,
            trades=empty_trades,
            metrics=_compute_metrics_from_curve(empty_curve, empty_trades, initial_capital, periods_per_year),
            regime_metrics={},
            monthly_returns=[],
        )

    one_way_cost = cost_scenario.one_way
    n = len(work)
    targets = work["target_weight"].to_numpy(dtype=np.float64)
    asset_rets = work["asset_return_open"].to_numpy(dtype=np.float64)
    exec_times = work["exec_open_time_utc"].tolist()
    exit_times = work["exit_open_time_utc"].tolist()
    exec_prices = work["exec_open_price"].to_numpy(dtype=np.float64)
    exit_prices = work["exit_open_price"].to_numpy(dtype=np.float64)

    executed_w = np.zeros(n, dtype=np.float64)
    drifted_before = np.zeros(n, dtype=np.float64)
    delta_w = np.zeros(n, dtype=np.float64)
    cost_frac = np.zeros(n, dtype=np.float64)
    cost_eur = np.zeros(n, dtype=np.float64)
    net_ret = np.zeros(n, dtype=np.float64)
    equity = np.zeros(n, dtype=np.float64)

    prev_w_exec = 0.0
    prev_asset_ret = 0.0
    eq = float(initial_capital)

    # Trade episode tracker (flat -> exposed -> flat).
    trade_rows: List[Dict[str, Any]] = []
    in_trade = False
    t_entry_time = None
    t_entry_price = 0.0
    t_start_eq = eq
    t_gross_pnl = 0.0
    t_cost_eur = 0.0
    t_days = 0
    t_weight_sum = 0.0

    for i in range(n):
        if i == 0:
            w_drifted = 0.0
        else:
            denom = 1.0 + prev_w_exec * prev_asset_ret
            w_drifted = (prev_w_exec * (1.0 + prev_asset_ret)) / denom if denom > 1e-12 else 0.0

        w_exec = apply_rebalance_band(
            target_w=targets[i],
            prev_drifted_w=w_drifted,
            band=rebalance_band,
            force_zero_exit=force_zero_exit,
        )
        dw = abs(w_exec - w_drifted)
        c_frac = dw * one_way_cost
        c_eur_i = eq * c_frac
        r_asset = asset_rets[i]
        gross_pnl_i = eq * w_exec * r_asset
        r_net = w_exec * r_asset - c_frac
        eq_next = eq * (1.0 + r_net)

        drifted_before[i] = w_drifted
        executed_w[i] = w_exec
        delta_w[i] = dw
        cost_frac[i] = c_frac
        cost_eur[i] = c_eur_i
        net_ret[i] = r_net
        equity[i] = eq_next

        # Track roundtrip trade episodes cleanly (captures exit cost on the bar going to 0).
        if not in_trade and w_exec > 1e-9:
            in_trade = True
            t_entry_time = exec_times[i]
            t_entry_price = float(exec_prices[i])
            t_start_eq = eq
            t_gross_pnl = gross_pnl_i
            t_cost_eur = c_eur_i
            t_days = 1
            t_weight_sum = w_exec
        elif in_trade and w_exec > 1e-9:
            t_gross_pnl += gross_pnl_i
            t_cost_eur += c_eur_i
            t_days += 1
            t_weight_sum += w_exec
        elif in_trade and w_exec <= 1e-9:
            # Closing trade at Open_{t+1} (exec_times[i], exec_prices[i]).
            t_cost_eur += c_eur_i
            net_pnl = t_gross_pnl - t_cost_eur
            ret_pct = (net_pnl / t_start_eq * 100.0) if t_start_eq > 0 else 0.0
            trade_rows.append(
                {
                    "entry_time_utc": t_entry_time,
                    "exit_time_utc": exec_times[i],
                    "entry_price": round(t_entry_price, 2),
                    "exit_price": round(float(exec_prices[i]), 2),
                    "holding_days": int(t_days),
                    "avg_weight": round(t_weight_sum / max(t_days, 1), 4),
                    "gross_pnl_eur": round(t_gross_pnl, 2),
                    "cost_eur": round(t_cost_eur, 2),
                    "net_pnl_eur": round(net_pnl, 2),
                    "net_return_pct": round(ret_pct, 3),
                    "is_open": False,
                }
            )
            in_trade = False

        prev_w_exec = w_exec
        prev_asset_ret = r_asset
        eq = eq_next

    if in_trade:
        net_pnl = t_gross_pnl - t_cost_eur
        ret_pct = (net_pnl / t_start_eq * 100.0) if t_start_eq > 0 else 0.0
        trade_rows.append(
            {
                "entry_time_utc": t_entry_time,
                "exit_time_utc": exit_times[-1],
                "entry_price": round(t_entry_price, 2),
                "exit_price": round(float(exit_prices[-1]), 2),
                "holding_days": int(t_days),
                "avg_weight": round(t_weight_sum / max(t_days, 1), 4),
                "gross_pnl_eur": round(t_gross_pnl, 2),
                "cost_eur": round(t_cost_eur, 2),
                "net_pnl_eur": round(net_pnl, 2),
                "net_return_pct": round(ret_pct, 3),
                "is_open": True,
            }
        )

    eq_with_start = np.concatenate(([initial_capital], equity))
    running_peak = np.maximum.accumulate(eq_with_start)[1:]
    drawdowns = (equity / running_peak) - 1.0

    work["executed_weight"] = executed_w
    work["drifted_weight_before"] = drifted_before
    work["delta_w"] = delta_w
    work["cost_frac"] = cost_frac
    work["cost_eur"] = cost_eur
    work["net_return"] = net_ret
    work["equity_eur"] = equity
    work["drawdown"] = drawdowns

    trades_df = pd.DataFrame(trade_rows)
    if trades_df.empty:
        trades_df = pd.DataFrame(
            columns=[
                "entry_time_utc",
                "exit_time_utc",
                "entry_price",
                "exit_price",
                "holding_days",
                "avg_weight",
                "gross_pnl_eur",
                "cost_eur",
                "net_pnl_eur",
                "net_return_pct",
                "is_open",
            ]
        )

    metrics = _compute_metrics_from_curve(work, trades_df, initial_capital, periods_per_year)

    # Regime breakdown by calendar year of exec_open_time_utc (Wait: decision year aligns cleanly with folds!).
    regime_metrics: Dict[str, Dict[str, Any]] = {}
    years = sorted(work["decision_time_utc"].dt.year.unique().tolist())
    for y in years:
        y_curve = work[work["decision_time_utc"].dt.year == y].copy()
        y_trades = (
            trades_df[pd.to_datetime(trades_df["entry_time_utc"], utc=True).dt.year == y].copy()
            if not trades_df.empty
            else pd.DataFrame()
        )
        # Re-normalize starting equity to period start for accurate per-year CAGR/MaxDD.
        first_eq_before = (
            float(y_curve["equity_eur"].iloc[0] / (1.0 + y_curve["net_return"].iloc[0]))
            if (1.0 + y_curve["net_return"].iloc[0]) > 0
            else initial_capital
        )
        regime_metrics[str(int(y))] = _compute_metrics_from_curve(
            y_curve, y_trades, first_eq_before, periods_per_year
        )

    monthly = _compute_monthly_returns(work)

    return BacktestResult(
        strategy_id=strategy_id,
        cost_key=cost_scenario.key,
        cost_roundtrip_bps=cost_scenario.roundtrip_bps,
        equity_curve=work,
        trades=trades_df,
        metrics=metrics,
        regime_metrics=regime_metrics,
        monthly_returns=monthly,
    )


def run_cost_stress_matrix(
    df: pd.DataFrame,
    target_weights: pd.Series,
    strategy_id: str,
    rebalance_band: float = 0.0,
    eval_start: Optional[pd.Timestamp | str] = None,
    eval_end: Optional[pd.Timestamp | str] = None,
    cost_scenarios: Mapping[str, CostScenario] = COST_SCENARIOS,
    initial_capital: float = INITIAL_CAPITAL_EUR,
) -> Dict[str, BacktestResult]:
    """Evaluate a strategy across all mandatory cost stress levels (30–120 bps RT)."""
    results: Dict[str, BacktestResult] = {}
    for key in COST_SCENARIO_ORDER:
        if key not in cost_scenarios:
            continue
        results[key] = run_backtest(
            df=df,
            target_weights=target_weights,
            cost_scenario=cost_scenarios[key],
            strategy_id=strategy_id,
            initial_capital=initial_capital,
            rebalance_band=rebalance_band,
            eval_start=eval_start,
            eval_end=eval_end,
        )
    return results
