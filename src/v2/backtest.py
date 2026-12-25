"""Leak-free Multi-Asset EUR Backtest Engine with Venue Silos & AT-KESt Ledger (v2).

Strictly implements docs/v2/04_backtest_validation_and_kill_criteria.md:
- Signal computed at XETRA Close_t; executes at next regular XETRA Open_{t+1} (never Close_t).
- Option 1 (`option1_flatex`): 1 shared EUR cash pool, tiered Flatex XETRA fixed fees
  (8/12/22 EUR Basis, 16/24/44 EUR Stress) + var spread/slippage, integer share floor().
- Option 2 (`option2_ibkr_kraken`): 2 STRICTLY SEPARATE cash silos (`C_tradfi`, `C_crypto`),
  IBKR tiered + Kraken Pro Tier 1/2 taker fees, optional 2-bank-day SEPA rebalance when
  imbalance > 1,500 EUR and no active order occurs.
- Parallel AT-KESt 27.5% tax ledger using MOVING AVERAGE cost basis (NOT FIFO!),
  separate loss-offset pots (`pot_securities` vs `pot_crypto`), calendar-year reset,
  and annual accumulating-ETF AgE drag (0.5% on EQ_WORLD).
- Tracks full regime episodes (S > 0 -> S == 0) instead of micro-adjustments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.v2.config import (
    AGE_ANNUAL_RATE_EQ_WORLD,
    ANN_FACTOR_XETRA,
    AT_KEST_RATE,
    CASH_RATE_SPREAD_FLOOR,
    COST_CONFIGS,
    DEFAULT_CAPITAL_EUR,
    DEFAULT_DELTA_BAND,
    SEPA_TRANSFER_DAYS,
    SEPA_TRANSFER_MIN_EUR,
    VenueCostConfig,
)
from src.v2.signals import pivot_panel_wide


@dataclass
class V2BacktestResult:
    strategy_id: str
    venue_mode: str
    scenario_key: str
    initial_capital_eur: float
    daily_curve: pd.DataFrame
    episodes: pd.DataFrame
    orders: pd.DataFrame
    metrics: Dict[str, Any]
    asset_pnl_eur: Dict[str, float]
    stress_tail_corr: Dict[str, Dict[str, float]]


def _build_cash_rate_series(dates: pd.Index, rates_df: pd.DataFrame, cash_rate_mode: str = "estr") -> tuple[np.ndarray, np.ndarray]:
    """Return (estr_daily_rf_for_excess, applied_cash_daily_rate)."""
    r_map = rates_df.set_index("trade_date")["rate_annual_pct"].astype("float64") / 100.0
    dt_idx = pd.to_datetime(dates)
    r_df = pd.DataFrame({"_dt": dt_idx})
    ref_df = pd.DataFrame({"_dt": pd.to_datetime(r_map.index), "r_ann": r_map.values}).sort_values("_dt")
    merged = pd.merge_asof(r_df.sort_values("_dt"), ref_df, on="_dt", direction="backward")
    r_ann = merged["r_ann"].fillna(0.0).to_numpy(dtype=np.float64)
    # Excess-return benchmark uses floored €STR (no negative risk-free reward boost)
    rf_daily = np.maximum(0.0, r_ann) / ANN_FACTOR_XETRA
    if cash_rate_mode == "zero":
        cash_daily = np.zeros_like(rf_daily)
    else:
        cash_daily = np.maximum(0.0, r_ann - CASH_RATE_SPREAD_FLOOR) / ANN_FACTOR_XETRA
    return rf_daily, cash_daily


def _compute_stress_tail_corr(close_w: pd.DataFrame, assets: List[str]) -> Dict[str, Dict[str, float]]:
    """Weekly return correlation conditioned on worst 10% of EQ_WORLD weeks."""
    if len(assets) < 2 or "EQ_WORLD" not in assets:
        return {}
    c_dt = close_w.copy()
    c_dt.index = pd.to_datetime(c_dt.index)
    wk_ret = c_dt.resample("W-FRI").last().pct_change().dropna(how="all")
    if len(wk_ret) < 20 or "EQ_WORLD" not in wk_ret.columns:
        return {}
    eq_r = wk_ret["EQ_WORLD"].dropna()
    q10 = float(eq_r.quantile(0.10))
    tail = wk_ret.loc[eq_r.index[eq_r <= q10]].dropna()
    if len(tail) < 5:
        return {}
    corr = tail.corr()
    return {a: {b: round(float(corr.loc[a, b]), 3) for b in corr.columns} for a in corr.index}


def _tax_pot_for(asset_id: str) -> str:
    return "crypto" if asset_id == "BTC" else "securities"


def _compute_metrics(
    curve: pd.DataFrame,
    episodes: pd.DataFrame,
    orders: pd.DataFrame,
    initial_capital: float,
    total_cost_eur: float,
    total_fix_fee_eur: float,
    rejected_orders: int,
    total_turnover_eur: float,
    time_in_market: Dict[str, float],
    asset_pnl_eur: Dict[str, float],
) -> Dict[str, Any]:
    if curve.empty:
        return {}

    n = len(curve)
    years = n / ANN_FACTOR_XETRA
    r_net = curve["net_return_pre"].to_numpy(dtype=np.float64)
    r_rf = curve["rf_daily"].to_numpy(dtype=np.float64)
    r_ex = r_net - r_rf
    eq_pre = curve["equity_pre"].to_numpy(dtype=np.float64)
    eq_tax = curve["equity_after_tax"].to_numpy(dtype=np.float64)
    eq_liq = float(curve["equity_after_tax_liq"].iloc[-1])

    start_eq = float(initial_capital)
    end_pre = float(eq_pre[-1])
    end_tax = float(eq_tax[-1])

    cagr_pre = ((end_pre / start_eq) ** (1.0 / years) - 1.0) if (years > 0 and end_pre > 0) else -1.0
    cagr_tax = ((end_tax / start_eq) ** (1.0 / years) - 1.0) if (years > 0 and end_tax > 0) else -1.0
    cagr_liq = ((eq_liq / start_eq) ** (1.0 / years) - 1.0) if (years > 0 and eq_liq > 0) else -1.0

    # Compounded €STR cash benchmark CAGR over identical window
    rf_cum = float(np.prod(1.0 + r_rf))
    cagr_rf = (rf_cum ** (1.0 / years) - 1.0) if years > 0 else 0.0

    std_net = float(np.std(r_net, ddof=1)) if n > 1 else 0.0
    std_ex = float(np.std(r_ex, ddof=1)) if n > 1 else 0.0
    ann_vol = std_net * np.sqrt(ANN_FACTOR_XETRA)
    sharpe_0 = (float(np.mean(r_net)) / std_net * np.sqrt(ANN_FACTOR_XETRA)) if std_net > 1e-12 else 0.0
    excess_sharpe = (float(np.mean(r_ex)) / std_ex * np.sqrt(ANN_FACTOR_XETRA)) if std_ex > 1e-12 else 0.0

    downside = np.minimum(r_ex, 0.0)
    dd_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino = (float(np.mean(r_ex)) / dd_dev * np.sqrt(ANN_FACTOR_XETRA)) if dd_dev > 1e-12 else 0.0

    eq_full = np.concatenate(([start_eq], eq_pre))
    peak = np.maximum.accumulate(eq_full)
    dd_arr = eq_full / peak - 1.0
    max_dd = float(dd_arr.min())
    calmar = (cagr_pre / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    # Longest underwater duration in months
    uw_days = 0
    max_uw_days = 0
    for d in dd_arr[1:]:
        if d < -1e-9:
            uw_days += 1
            if uw_days > max_uw_days:
                max_uw_days = uw_days
        else:
            uw_days = 0
    max_uw_months = round(max_uw_days / 21.0, 1)

    eq_tax_full = np.concatenate(([start_eq], eq_tax))
    peak_tax = np.maximum.accumulate(eq_tax_full)
    max_dd_tax = float((eq_tax_full / peak_tax - 1.0).min())

    # Episode-level stats (S>0 -> S==0 per asset)
    n_episodes = int(len(episodes))
    if n_episodes > 0:
        ep_pnl = episodes["net_pnl_eur"].to_numpy(dtype=np.float64)
        ep_wins = ep_pnl[ep_pnl > 0]
        total_ep_pnl = float(np.sum(ep_pnl))
        max_ep = float(np.max(ep_wins)) if len(ep_wins) > 0 else 0.0
        if total_ep_pnl > 0 and max_ep > 0:
            max_ep_share_pct = max_ep / total_ep_pnl * 100.0
        elif max_ep > 0 and total_ep_pnl <= 0:
            max_ep_share_pct = 100.0
        else:
            max_ep_share_pct = 0.0
        ep_win_rate_pct = float(len(ep_wins) / n_episodes * 100.0)
        ep_med_days = float(np.median(episodes["holding_days"].to_numpy(dtype=np.float64)))
    else:
        max_ep_share_pct = 0.0
        ep_win_rate_pct = 0.0
        ep_med_days = 0.0

    # Asset profit share (positive net profit contribution share)
    tot_pos_asset = sum(max(0.0, v) for v in asset_pnl_eur.values())
    max_asset_share_pct = (max((max(0.0, v) for v in asset_pnl_eur.values()), default=0.0) / tot_pos_asset * 100.0) if tot_pos_asset > 1e-9 else 0.0

    avg_eq = float(np.mean(eq_pre)) if n > 0 else initial_capital
    annual_turnover = (total_turnover_eur / avg_eq / years) if (avg_eq > 0 and years > 0) else 0.0
    total_cost_drag_pa = (total_cost_eur / avg_eq / years * 100.0) if (avg_eq > 0 and years > 0) else 0.0
    fix_fee_drag_pa = (total_fix_fee_eur / avg_eq / years * 100.0) if (avg_eq > 0 and years > 0) else 0.0
    n_orders = int(len(orders))
    avg_order_eur = float(orders["notional_eur"].abs().mean()) if n_orders > 0 else 0.0

    return {
        "days": int(n),
        "years": round(float(years), 3),
        "final_equity_pre_eur": round(end_pre, 2),
        "final_equity_after_tax_eur": round(end_tax, 2),
        "final_equity_after_tax_liq_eur": round(eq_liq, 2),
        "cagr_pre_pct": round(cagr_pre * 100.0, 2),
        "cagr_rf_pct": round(cagr_rf * 100.0, 2),
        "excess_cagr_pct": round((cagr_pre - cagr_rf) * 100.0, 2),
        "cagr_after_tax_pct": round(cagr_tax * 100.0, 2),
        "cagr_after_tax_liq_pct": round(cagr_liq * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_0": round(sharpe_0, 4),
        "excess_sharpe": round(excess_sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "max_drawdown_after_tax_pct": round(max_dd_tax * 100.0, 2),
        "calmar": round(calmar, 4),
        "max_underwater_months": max_uw_months,
        "n_episodes": n_episodes,
        "episode_win_rate_pct": round(ep_win_rate_pct, 2),
        "episode_median_days": round(ep_med_days, 1),
        "max_single_episode_share_pct": round(max_ep_share_pct, 2),
        "max_single_asset_share_pct": round(max_asset_share_pct, 2),
        "n_orders": n_orders,
        "orders_per_year": round(n_orders / years, 2) if years > 0 else 0.0,
        "avg_order_eur": round(avg_order_eur, 2),
        "rejected_min_order_count": int(rejected_orders),
        "annual_turnover": round(annual_turnover, 3),
        "total_cost_eur": round(total_cost_eur, 2),
        "total_fix_fee_eur": round(total_fix_fee_eur, 2),
        "total_cost_drag_pct_pa": round(total_cost_drag_pa, 3),
        "fix_fee_drag_pct_pa": round(fix_fee_drag_pa, 3),
        "time_in_market_pct": {a: round(v, 2) for a, v in time_in_market.items()},
    }


def run_v2_backtest(
    panel_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    assets: List[str],
    target_weights: pd.DataFrame,
    ensemble_signals: pd.DataFrame,
    cost_config: VenueCostConfig,
    strategy_id: str,
    eval_start: str,
    eval_end: str,
    initial_capital: float = DEFAULT_CAPITAL_EUR,
    delta_band: float = DEFAULT_DELTA_BAND,
    force_zero_exit: bool = True,
    cash_rate_mode: str = "estr",
    annual_rebalance_only: bool = False,
    integer_shares: bool = True,
    apply_age_tax: bool = True,
) -> V2BacktestResult:
    """Run leak-free multi-asset EUR backtest (Close_t -> Open_{t+1}) with AT-KESt ledger."""
    close_w, open_w, trad_w, _stale_w = pivot_panel_wide(panel_df, assets)
    dates = close_w.index
    if len(dates) < 3:
        raise ValueError("Panel too short for Close_t -> Open_{t+1} backtest")

    # Align spot BTC prices if running Option 2 on Track 2
    use_spot_btc = (cost_config.venue_mode == "option2_ibkr_kraken") and ("BTC" in assets) and ("btc_spot_open_eur" in panel_df.columns)
    if use_spot_btc:
        btc_df = panel_df[panel_df["asset_id"] == "BTC"].set_index("trade_date")
        spot_o = btc_df["btc_spot_open_eur"].reindex(dates)
        if spot_o.notna().any():
            open_w = open_w.copy()
            open_w["BTC"] = spot_o.where(spot_o.notna(), open_w["BTC"])

    tw_w = target_weights.reindex(index=dates, columns=assets).fillna(0.0).clip(0.0, 1.0)
    sig_w = ensemble_signals.reindex(index=dates, columns=assets).fillna(0.0)
    rf_daily_all, cash_daily_all = _build_cash_rate_series(dates, rates_df, cash_rate_mode=cash_rate_mode)

    # Determine evaluation slice indices (signal on dates[i], fill on dates[i+1], held to dates[i+2] or mark-to-open).
    eval_indices = [i for i in range(len(dates) - 2) if eval_start <= dates[i] <= eval_end]
    if not eval_indices:
        raise ValueError(f"No evaluation dates in [{eval_start}, {eval_end}]")

    is_option2 = cost_config.venue_mode == "option2_ibkr_kraken"
    # Venue cash pools (Option 1 uses c_tradfi as single shared pool).
    if is_option2 and "BTC" in assets:
        c_tradfi = initial_capital * 0.80
        c_crypto = initial_capital * 0.20
    else:
        c_tradfi = initial_capital
        c_crypto = 0.0
    c_tradfi_tax = c_tradfi
    c_crypto_tax = c_crypto

    # Pending SEPA transfer for Option 2: (arrival_step, amount_eur, direction)
    sepa_in_flight: Optional[tuple[int, float, str]] = None

    qty: Dict[str, float] = {a: 0.0 for a in assets}
    qty_tax: Dict[str, float] = {a: 0.0 for a in assets}
    avg_basis: Dict[str, float] = {a: 0.0 for a in assets}
    # Tax pots reset annually (no loss carry-forward across calendar years in AT)
    pot_pnl: Dict[str, float] = {"securities": 0.0, "crypto": 0.0}
    pot_tax_paid: Dict[str, float] = {"securities": 0.0, "crypto": 0.0}
    current_year = int(dates[eval_indices[0]][:4])

    # Tracking
    total_cost = 0.0
    total_fix_fee = 0.0
    total_turnover = 0.0
    rejected_orders = 0
    asset_pnl: Dict[str, float] = {a: 0.0 for a in assets}
    in_market_counts: Dict[str, int] = {a: 0 for a in assets}
    rolling_crypto_notionals: List[tuple[int, float]] = []

    # Episode tracking (S > 0 -> S == 0 per asset)
    ep_active: Dict[str, bool] = {a: False for a in assets}
    ep_start_date: Dict[str, str] = {a: "" for a in assets}
    ep_days: Dict[str, int] = {a: 0 for a in assets}
    ep_pnl: Dict[str, float] = {a: 0.0 for a in assets}
    episode_rows: List[Dict[str, Any]] = []
    order_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []

    prev_eq_pre = initial_capital
    prev_eq_tax = initial_capital
    prev_exec_prices: Dict[str, float] = {a: float(open_w.iloc[eval_indices[0] + 1][a]) for a in assets}

    def _cash_of(a: str, tax: bool = False) -> float:
        if is_option2 and a == "BTC":
            return c_crypto_tax if tax else c_crypto
        return c_tradfi_tax if tax else c_tradfi

    def _add_cash(a: str, delta: float, tax: bool = False) -> None:
        nonlocal c_tradfi, c_crypto, c_tradfi_tax, c_crypto_tax
        if is_option2 and a == "BTC":
            if tax:
                c_crypto_tax += delta
            else:
                c_crypto += delta
        else:
            if tax:
                c_tradfi_tax += delta
            else:
                c_tradfi += delta

    def _fix_component(a: str, notional: float) -> float:
        if cost_config.venue_mode == "option1_flatex":
            if notional <= 3_500.0:
                return cost_config.flatex_tier1_fee
            if notional <= 12_500.0:
                return cost_config.flatex_tier2_fee
            return cost_config.flatex_tier3_fee
        if a != "BTC":
            raw = notional * cost_config.ibkr_rate
            return cost_config.ibkr_min_fee if raw < cost_config.ibkr_min_fee else 0.0
        return 0.0

    for step, idx in enumerate(eval_indices):
        sig_date = dates[idx]
        exec_idx = idx + 1
        exec_date = dates[exec_idx]
        exec_yr = int(exec_date[:4])

        # Credit daily cash interest prior to rebalancing (conservative floored €STR)
        cd = cash_daily_all[exec_idx]
        rf_d = rf_daily_all[exec_idx]
        if step > 0:
            c_tradfi *= (1.0 + cd)
            c_crypto *= (1.0 + cd)
            c_tradfi_tax *= (1.0 + cd)
            c_crypto_tax *= (1.0 + cd)

        # Complete SEPA transfer if arrived (Option 2)
        if is_option2 and sepa_in_flight is not None and step >= sepa_in_flight[0]:
            amt, direction = sepa_in_flight[1], sepa_in_flight[2]
            if direction == "to_crypto":
                c_crypto += amt
                c_crypto_tax += amt
            else:
                c_tradfi += amt
                c_tradfi_tax += amt
            sepa_in_flight = None

        # Mark portfolio at Open_{t+1} (pre-rebalance)
        prices_open = {a: float(open_w.iloc[exec_idx][a]) for a in assets}
        for a in assets:
            if not np.isfinite(prices_open[a]) or prices_open[a] <= 0:
                prices_open[a] = prev_exec_prices[a]

        # Year-end reset & annual AgE tax drag on EQ_WORLD (accumulating Meldefonds ETF)
        if exec_yr > current_year:
            if apply_age_tax and "EQ_WORLD" in assets and qty_tax["EQ_WORLD"] > 0:
                age_tax = qty_tax["EQ_WORLD"] * prev_exec_prices["EQ_WORLD"] * AGE_ANNUAL_RATE_EQ_WORLD
                if c_tradfi_tax >= age_tax:
                    c_tradfi_tax -= age_tax
                else:
                    # Cover small AgE shortfall by reducing tax-ledger equity proportionally
                    shortfall = age_tax - c_tradfi_tax
                    c_tradfi_tax = 0.0
                    # Reduce share count fractionally only in tax ledger
                    sh_drop = shortfall / max(prev_exec_prices["EQ_WORLD"], 1e-9)
                    qty_tax["EQ_WORLD"] = max(0.0, qty_tax["EQ_WORLD"] - sh_drop)
            pot_pnl = {"securities": 0.0, "crypto": 0.0}
            pot_tax_paid = {"securities": 0.0, "crypto": 0.0}
            current_year = exec_yr

        # Attribute open-to-open asset PnL from previous execution to current open
        if step > 0:
            for a in assets:
                d_pnl = qty[a] * (prices_open[a] - prev_exec_prices[a])
                asset_pnl[a] += d_pnl
                if ep_active[a]:
                    ep_pnl[a] += d_pnl
                    ep_days[a] += 1

        eq_pre = c_tradfi + c_crypto + (sepa_in_flight[1] if sepa_in_flight else 0.0) + sum(qty[a] * prices_open[a] for a in assets)
        eq_tax_pre = c_tradfi_tax + c_crypto_tax + (sepa_in_flight[1] if sepa_in_flight else 0.0) + sum(qty_tax[a] * prices_open[a] for a in assets)

        # Rolling 30d (~21 XETRA days) crypto volume for Kraken fee tier
        rolling_crypto_notionals = [(s, v) for s, v in rolling_crypto_notionals if step - s <= 21]
        crypto_vol_30d = sum(v for _, v in rolling_crypto_notionals)

        # Decide orders (sells before buys)
        is_annual_reb_day = annual_rebalance_only and (step == 0 or int(dates[idx][:4]) != int(dates[eval_indices[step - 1]][:4]))
        do_reb = (not annual_rebalance_only) or is_annual_reb_day

        planned_sells: List[tuple[str, float, bool]] = []  # (asset, target_qty_delta_neg, is_forced_exit)
        planned_buys: List[tuple[str, float]] = []

        if do_reb:
            for a in assets:
                if not bool(trad_w.iloc[exec_idx][a]):
                    continue
                p_exec = prices_open[a]
                w_tgt = float(tw_w.iloc[idx][a])
                s_val = float(sig_w.iloc[idx][a])
                w_cur = (qty[a] * p_exec) / eq_pre if eq_pre > 0 else 0.0

                forced_exit = force_zero_exit and (not annual_rebalance_only) and (s_val <= 1e-9) and (qty[a] > 0)
                if forced_exit:
                    planned_sells.append((a, -qty[a], True))
                    continue

                if abs(w_tgt - w_cur) <= delta_band and not (annual_rebalance_only and step == 0 and w_tgt > 0):
                    continue

                delta_eur = w_tgt * eq_pre - qty[a] * p_exec
                if abs(delta_eur) < cost_config.min_order_eur:
                    rejected_orders += 1
                    continue

                var_r = cost_config.approx_var_rate(a, crypto_vol_30d)
                if integer_shares and not (is_option2 and a == "BTC"):
                    dq = float(int(abs(delta_eur) / (p_exec * (1.0 + var_r))))
                else:
                    dq = abs(delta_eur) / (p_exec * (1.0 + var_r))
                if dq <= 1e-12:
                    rejected_orders += 1
                    continue
                if delta_eur < 0:
                    dq = min(dq, qty[a])
                    if dq > 1e-12:
                        planned_sells.append((a, -dq, False))
                else:
                    planned_buys.append((a, dq))

        def _execute_trade(a: str, dq: float, p_exec: float) -> None:
            nonlocal total_cost, total_fix_fee, total_turnover
            notional = abs(dq) * p_exec
            cost = cost_config.order_cost_eur(a, notional, crypto_vol_30d)
            fix_c = _fix_component(a, notional)
            total_cost += cost
            total_fix_fee += fix_c
            total_turnover += notional
            asset_pnl[a] -= cost
            if ep_active[a]:
                ep_pnl[a] -= cost
            if a == "BTC":
                rolling_crypto_notionals.append((step, notional))

            pot = _tax_pot_for(a)
            if dq < 0:
                sell_q = abs(dq)
                qty[a] = max(0.0, qty[a] - sell_q)
                _add_cash(a, notional - cost, tax=False)

                # Tax ledger (proportional if tax qty slightly lower from AgE)
                sell_q_tax = min(sell_q, qty_tax[a])
                if sell_q_tax > 1e-12:
                    gain = sell_q_tax * (p_exec - avg_basis[a]) - cost
                    qty_tax[a] = max(0.0, qty_tax[a] - sell_q_tax)
                    pot_pnl[pot] += gain
                    target_tax_total = max(0.0, pot_pnl[pot]) * AT_KEST_RATE
                    tax_delta = target_tax_total - pot_tax_paid[pot]
                    pot_tax_paid[pot] = target_tax_total
                    _add_cash(a, sell_q_tax * p_exec - cost - tax_delta, tax=True)
            else:
                buy_q = dq
                qty[a] += buy_q
                _add_cash(a, -(notional + cost), tax=False)

                # Moving average cost basis (AT tax law: gleitender Durchschnittspreis, NOT FIFO!)
                old_q = qty_tax[a]
                new_q = old_q + buy_q
                if new_q > 1e-12:
                    avg_basis[a] = (old_q * avg_basis[a] + notional + cost) / new_q
                qty_tax[a] = new_q
                _add_cash(a, -(notional + cost), tax=True)

            order_rows.append(
                {
                    "exec_date": exec_date,
                    "sig_date": sig_date,
                    "asset_id": a,
                    "side": "BUY" if dq > 0 else "SELL",
                    "qty": round(dq, 6),
                    "price_eur": round(p_exec, 4),
                    "notional_eur": round(notional, 2),
                    "cost_eur": round(cost, 2),
                    "fix_fee_eur": round(fix_c, 2),
                }
            )

        # Execute sells first
        for a, dq_neg, _forced in planned_sells:
            _execute_trade(a, dq_neg, prices_open[a])

        # Execute buys within available venue cash (no margin!)
        for a, dq_pos in planned_buys:
            p_exec = prices_open[a]
            avail = _cash_of(a, tax=False)
            var_r = cost_config.approx_var_rate(a, crypto_vol_30d)
            est_cost = cost_config.order_cost_eur(a, dq_pos * p_exec, crypto_vol_30d)
            if dq_pos * p_exec + est_cost > avail:
                fix_est = _fix_component(a, max(avail, 1.0))
                max_notional = max(0.0, avail - fix_est) / (1.0 + var_r)
                if integer_shares and not (is_option2 and a == "BTC"):
                    dq_pos = float(int(max_notional / p_exec))
                else:
                    dq_pos = max_notional / p_exec
            if dq_pos <= 1e-12:
                continue
            notional = dq_pos * p_exec
            actual_cost = cost_config.order_cost_eur(a, notional, crypto_vol_30d)
            if notional + actual_cost > avail:
                if integer_shares and not (is_option2 and a == "BTC"):
                    while dq_pos >= 1.0 and dq_pos * p_exec + cost_config.order_cost_eur(a, dq_pos * p_exec, crypto_vol_30d) > avail:
                        dq_pos -= 1.0
                else:
                    dq_pos = max(0.0, (avail - actual_cost) / p_exec)
            if dq_pos > 1e-12 and (notional >= cost_config.min_order_eur or (annual_rebalance_only and step == 0)):
                _execute_trade(a, dq_pos, p_exec)

        # Option 2 SEPA rebalance only if idle & imbalance > 1,500 EUR
        if is_option2 and sepa_in_flight is None and "BTC" in assets:
            cur_eq_tot = c_tradfi + c_crypto + sum(qty[a] * prices_open[a] for a in assets)
            tgt_crypto_pool = cur_eq_tot * 0.20
            cur_crypto_pool = c_crypto + qty["BTC"] * prices_open["BTC"]
            imbal = tgt_crypto_pool - cur_crypto_pool
            if imbal > SEPA_TRANSFER_MIN_EUR and c_tradfi > imbal:
                c_tradfi -= imbal
                c_tradfi_tax -= min(imbal, c_tradfi_tax)
                sepa_in_flight = (step + SEPA_TRANSFER_DAYS, imbal, "to_crypto")
            elif -imbal > SEPA_TRANSFER_MIN_EUR and c_crypto > -imbal:
                amt = -imbal
                c_crypto -= amt
                c_crypto_tax -= min(amt, c_crypto_tax)
                sepa_in_flight = (step + SEPA_TRANSFER_DAYS, amt, "to_tradfi")

        # Track real open-to-open PnL and fix entry/exit episode accounting cleanly
        # Update episode state (S > 0 -> S == 0 using executed holdings)
        for a in assets:
            if qty[a] > 1e-9:
                in_market_counts[a] += 1
                if not ep_active[a]:
                    ep_active[a] = True
                    ep_start_date[a] = exec_date
                    ep_days[a] = 1
                    ep_costs = [float(o["cost_eur"]) for o in order_rows if o["asset_id"] == a and o["exec_date"] == exec_date]
                    ep_pnl[a] = -sum(ep_costs)
            elif ep_active[a]:
                episode_rows.append(
                    {
                        "asset_id": a,
                        "entry_date": ep_start_date[a],
                        "exit_date": exec_date,
                        "holding_days": int(ep_days[a]),
                        "net_pnl_eur": round(float(ep_pnl[a]), 2),
                    }
                )
                ep_active[a] = False
                ep_start_date[a] = ""
                ep_days[a] = 0
                ep_pnl[a] = 0.0

        # End-of-open mark after rebalance
        in_flight_val = sepa_in_flight[1] if sepa_in_flight else 0.0
        eq_post = c_tradfi + c_crypto + in_flight_val + sum(qty[a] * prices_open[a] for a in assets)
        eq_tax_post = c_tradfi_tax + c_crypto_tax + in_flight_val + sum(qty_tax[a] * prices_open[a] for a in assets)

        # Compute hypothetical full liquidation equity (AT-KESt) for fair comparison vs Buy & Hold
        liq_tax = 0.0
        tmp_pot = dict(pot_pnl)
        tmp_paid = dict(pot_tax_paid)
        for a in assets:
            if qty_tax[a] > 1e-12:
                notional = qty_tax[a] * prices_open[a]
                c_exit = cost_config.order_cost_eur(a, notional, crypto_vol_30d)
                gain = qty_tax[a] * (prices_open[a] - avg_basis[a]) - c_exit
                pot = _tax_pot_for(a)
                tmp_pot[pot] += gain
                req = max(0.0, tmp_pot[pot]) * AT_KEST_RATE
                liq_tax += c_exit + max(0.0, req - tmp_paid[pot])
                tmp_paid[pot] = max(tmp_paid[pot], req)
        eq_tax_liq = max(0.0, eq_tax_post - liq_tax)

        r_pre = (eq_post / prev_eq_pre - 1.0) if step > 0 else (eq_post / initial_capital - 1.0)
        r_tax = (eq_tax_post / prev_eq_tax - 1.0) if step > 0 else (eq_tax_post / initial_capital - 1.0)

        prev_eq_pre = eq_post
        prev_eq_tax = eq_tax_post
        prev_exec_prices = prices_open

        row_dict: Dict[str, Any] = {
            "sig_date": sig_date,
            "exec_date": exec_date,
            "equity_pre": eq_post,
            "equity_after_tax": eq_tax_post,
            "equity_after_tax_liq": eq_tax_liq,
            "net_return_pre": r_pre,
            "net_return_tax": r_tax,
            "rf_daily": rf_d,
            "cash_eur": c_tradfi + c_crypto,
            "cash_weight": (c_tradfi + c_crypto) / eq_post if eq_post > 0 else 1.0,
        }
        for a in assets:
            row_dict[f"w_{a}"] = (qty[a] * prices_open[a]) / eq_post if eq_post > 0 else 0.0
        curve_rows.append(row_dict)

    curve = pd.DataFrame(curve_rows)
    episodes = pd.DataFrame(episode_rows, columns=["asset_id", "entry_date", "exit_date", "holding_days", "net_pnl_eur"])
    orders = pd.DataFrame(order_rows, columns=["exec_date", "sig_date", "asset_id", "side", "qty", "price_eur", "notional_eur", "cost_eur", "fix_fee_eur"])
    tim = {a: (in_market_counts[a] / len(eval_indices) * 100.0) for a in assets}
    stress_corr = _compute_stress_tail_corr(
        close_w.loc[[dates[i] for i in eval_indices]], assets
    )
    metrics = _compute_metrics(
        curve=curve,
        episodes=episodes,
        orders=orders,
        initial_capital=initial_capital,
        total_cost_eur=total_cost,
        total_fix_fee_eur=total_fix_fee,
        rejected_orders=rejected_orders,
        total_turnover_eur=total_turnover,
        time_in_market=tim,
        asset_pnl_eur=asset_pnl,
    )
    return V2BacktestResult(
        strategy_id=strategy_id,
        venue_mode=cost_config.venue_mode,
        scenario_key=cost_config.scenario_key,
        initial_capital_eur=initial_capital,
        daily_curve=curve,
        episodes=episodes,
        orders=orders,
        metrics=metrics,
        asset_pnl_eur={k: round(float(v), 2) for k, v in asset_pnl.items()},
        stress_tail_corr=stress_corr,
    )


def run_cash_benchmark(
    panel_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    assets: List[str],
    eval_start: str,
    eval_end: str,
    initial_capital: float = DEFAULT_CAPITAL_EUR,
    cash_rate_mode: str = "estr",
) -> V2BacktestResult:
    """B1: 100% CASH_EUR benchmark earning floored €STR (0% in zero stress mode)."""
    zero_w = pd.DataFrame(0.0, index=sorted(panel_df["trade_date"].unique()), columns=assets)
    return run_v2_backtest(
        panel_df=panel_df,
        rates_df=rates_df,
        assets=assets,
        target_weights=zero_w,
        ensemble_signals=zero_w,
        cost_config=COST_CONFIGS[("option1_flatex", "A")],
        strategy_id="B1",
        eval_start=eval_start,
        eval_end=eval_end,
        initial_capital=initial_capital,
        delta_band=0.0,
        force_zero_exit=False,
        cash_rate_mode=cash_rate_mode,
        annual_rebalance_only=True,
        apply_age_tax=False,
    )


def run_static_buy_and_hold(
    panel_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    assets: List[str],
    buckets: Dict[str, float],
    cost_config: VenueCostConfig,
    eval_start: str,
    eval_end: str,
    initial_capital: float = DEFAULT_CAPITAL_EUR,
    strategy_id: str = "B0a",
    cash_rate_mode: str = "estr",
) -> V2BacktestResult:
    """B0a: Static annual-rebalanced buy & hold (tax-deferred compounding)."""
    dates = sorted(panel_df["trade_date"].unique())
    tw = pd.DataFrame({a: buckets[a] for a in assets}, index=dates, dtype="float64")
    sig = pd.DataFrame(1.0, index=dates, columns=assets, dtype="float64")
    return run_v2_backtest(
        panel_df=panel_df,
        rates_df=rates_df,
        assets=assets,
        target_weights=tw,
        ensemble_signals=sig,
        cost_config=cost_config,
        strategy_id=strategy_id,
        eval_start=eval_start,
        eval_end=eval_end,
        initial_capital=initial_capital,
        delta_band=0.01,
        force_zero_exit=False,
        cash_rate_mode=cash_rate_mode,
        annual_rebalance_only=True,
        apply_age_tax=True,
    )


def run_vol_matched_buy_and_hold(
    panel_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    assets: List[str],
    buckets: Dict[str, float],
    target_ann_vol_pct: float,
    cost_config: VenueCostConfig,
    eval_start: str,
    eval_end: str,
    initial_capital: float = DEFAULT_CAPITAL_EUR,
    cash_rate_mode: str = "estr",
) -> V2BacktestResult:
    """B0b: Static B0a portfolio scaled with €STR cash to match realized vol of M2."""
    b0a = run_static_buy_and_hold(
        panel_df, rates_df, assets, buckets, cost_config, eval_start, eval_end,
        initial_capital=initial_capital, strategy_id="B0a_tmp", cash_rate_mode=cash_rate_mode,
    )
    b0_vol = float(b0a.metrics["ann_vol_pct"])
    scale = float(np.clip(target_ann_vol_pct / b0_vol, 0.0, 1.0)) if b0_vol > 1e-9 else 1.0
    scaled_buckets = {a: buckets[a] * scale for a in assets}
    res = run_static_buy_and_hold(
        panel_df, rates_df, assets, scaled_buckets, cost_config, eval_start, eval_end,
        initial_capital=initial_capital, strategy_id="B0b", cash_rate_mode=cash_rate_mode,
    )
    res.metrics["vol_match_scale"] = round(scale, 4)
    return res
