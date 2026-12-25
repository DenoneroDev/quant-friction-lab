"""Atomic SQLite Paper-Trading Engine for Quant Friction Lab.

Safety & architecture rules:
- READ-ONLY public Binance market data ONLY (spot klines + bookTicker snapshot).
- ZERO API keys, ZERO private endpoints, ZERO real-money order execution.
- Atomic SQLite state (`data/paper/state.db`) with WAL mode & BEGIN IMMEDIATE so
  CLI (`paper_run.py`) and Streamlit dashboard (`ui/`) never collide.
- ML candidates (`ML-LogReg-*`, `ML-LightGBM-*`) strictly use frozen models fit
  on the purged development window (`<= 2024-12-31`) — Fold 4 stays pure!
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from src.backtest import apply_rebalance_band
from src.config import (
    BINANCE_SPOT_REST_BASE,
    COST_SCENARIOS,
    INITIAL_CAPITAL_EUR,
    PAPER_CANDIDATES,
    PAPER_COST_SCENARIO_KEYS,
    PAPER_DB_PATH,
    R2_REBALANCE_BAND,
    SYMBOL,
)
from src.fetch_data import load_merged_1d, sync_all_data
from src.pipeline import compute_candidate_weights

# ---------------------------------------------------------------------------
# DISABLED STUB NOTE (intentionally NOT implemented in MVP):
# Live real-money exchange execution (max. 10 EUR technical API smoke test per
# docs/01_feasibility_and_constraints.md) is intentionally disabled. Never store
# exchange API keys in this repo or add private order endpoints here.
# ---------------------------------------------------------------------------
LIVE_EXECUTION_ENABLED = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path = PAPER_DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_paper_db(db_path: Path = PAPER_DB_PATH) -> None:
    """Create schema and seed initial 10,000 EUR virtual portfolio if absent."""
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS portfolio_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_capital_eur REAL NOT NULL,
                cash_eur REAL NOT NULL,
                btc_qty REAL NOT NULL,
                last_price REAL,
                equity_eur REAL NOT NULL,
                peak_equity_eur REAL NOT NULL,
                cumulative_fees_eur REAL NOT NULL,
                trade_count INTEGER NOT NULL,
                active_candidate TEXT NOT NULL,
                cost_scenario TEXT NOT NULL,
                paused INTEGER NOT NULL DEFAULT 0,
                kill_switch INTEGER NOT NULL DEFAULT 0,
                last_decision_time_utc TEXT,
                last_run_utc TEXT,
                last_target_weight REAL NOT NULL DEFAULT 0.0,
                last_spread_bps REAL,
                last_signal_action TEXT,
                updated_at_utc TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signal_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_time_utc TEXT NOT NULL,
                decision_time_utc TEXT,
                candidate_id TEXT NOT NULL,
                cost_scenario TEXT NOT NULL,
                action TEXT NOT NULL,
                reason TEXT,
                signal_prob REAL,
                target_weight REAL NOT NULL,
                drifted_weight_before REAL NOT NULL,
                executed_weight REAL NOT NULL,
                spot_close REAL,
                live_bid REAL,
                live_ask REAL,
                live_mid REAL,
                live_spread_bps REAL,
                assumed_one_way_bps REAL,
                live_one_way_bps REAL,
                equity_eur REAL NOT NULL,
                dry_run INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_time_utc TEXT NOT NULL,
                decision_time_utc TEXT,
                candidate_id TEXT NOT NULL,
                side TEXT NOT NULL,
                reason TEXT,
                qty_btc REAL NOT NULL,
                notional_eur REAL NOT NULL,
                fill_price REAL NOT NULL,
                live_spread_bps REAL,
                fee_eur REAL NOT NULL,
                slippage_eur REAL NOT NULL,
                total_cost_eur REAL NOT NULL,
                weight_before REAL NOT NULL,
                weight_after REAL NOT NULL,
                cash_after_eur REAL NOT NULL,
                btc_after REAL NOT NULL,
                equity_after_eur REAL NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS system_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                level TEXT NOT NULL,
                component TEXT NOT NULL,
                message TEXT NOT NULL,
                details_json TEXT
            );
            """
        )

        exists = conn.execute("SELECT 1 FROM portfolio_state WHERE id = 1").fetchone()
        if not exists:
            now = _now_iso()
            conn.execute(
                """
                INSERT INTO portfolio_state (
                    id, initial_capital_eur, cash_eur, btc_qty, last_price,
                    equity_eur, peak_equity_eur, cumulative_fees_eur, trade_count,
                    active_candidate, cost_scenario, paused, kill_switch,
                    last_decision_time_utc, last_run_utc, last_target_weight,
                    last_spread_bps, last_signal_action, updated_at_utc
                ) VALUES (1, ?, ?, 0.0, NULL, ?, ?, 0.0, 0, 'R1', 'A_30', 0, 0, NULL, NULL, 0.0, NULL, 'INIT', ?);
                """,
                (INITIAL_CAPITAL_EUR, INITIAL_CAPITAL_EUR, INITIAL_CAPITAL_EUR, INITIAL_CAPITAL_EUR, now),
            )
            conn.execute(
                "INSERT INTO system_events (timestamp_utc, level, component, message, details_json) VALUES (?, ?, ?, ?, ?)",
                (now, "INFO", "paper_engine", "Initialized 10,000 EUR virtual paper portfolio.", json.dumps({"candidate": "R1", "cost_scenario": "A_30"})),
            )
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


def _log_event(conn: sqlite3.Connection, level: str, component: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
    conn.execute(
        "INSERT INTO system_events (timestamp_utc, level, component, message, details_json) VALUES (?, ?, ?, ?, ?)",
        (_now_iso(), level, component, message, json.dumps(details or {}, default=str)),
    )


def fetch_live_book_ticker(symbol: str = SYMBOL, timeout: int = 10) -> Dict[str, Any]:
    """Read-only public Binance Spot bookTicker snapshot to measure real Bid/Ask spread."""
    url = f"{BINANCE_SPOT_REST_BASE}/api/v3/ticker/bookTicker"
    resp = requests.get(url, params={"symbol": symbol}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    bid = float(data["bidPrice"])
    ask = float(data["askPrice"])
    mid = (bid + ask) / 2.0
    spread_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 0.0
    return {
        "symbol": symbol,
        "bid": bid,
        "ask": ask,
        "mid": mid,
        "spread_bps": round(spread_bps, 4),
        "half_spread_bps": round(spread_bps / 2.0, 4),
        "bid_qty": float(data.get("bidQty", 0.0)),
        "ask_qty": float(data.get("askQty", 0.0)),
        "fetched_at_utc": _now_iso(),
    }


def _rebalance_portfolio_locked(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    exec_price: float,
    target_w: float,
    reason: str,
    decision_time_utc: Optional[str],
    live_spread_bps: Optional[float],
    cost_key: str,
) -> Optional[Dict[str, Any]]:
    """Execute virtual taker rebalance inside an active BEGIN IMMEDIATE transaction."""
    scenario = COST_SCENARIOS[cost_key]
    cash = float(row["cash_eur"])
    btc_qty = float(row["btc_qty"])
    eq_before = cash + btc_qty * exec_price
    w_before = (btc_qty * exec_price / eq_before) if eq_before > 0 else 0.0
    delta_w = target_w - w_before
    if abs(delta_w) <= 1e-6 or eq_before <= 0:
        return None

    target_btc_val = eq_before * target_w
    current_btc_val = btc_qty * exec_price
    trade_notional = abs(target_btc_val - current_btc_val)
    fee_eur = trade_notional * scenario.fee_one_way
    slip_eur = trade_notional * scenario.slippage_one_way
    total_cost = fee_eur + slip_eur

    if delta_w > 0:
        # BUY: cap notional so cash never goes negative after fee+slippage.
        max_notional = cash / (1.0 + scenario.one_way) if (1.0 + scenario.one_way) > 0 else 0.0
        buy_notional = min(trade_notional, max_notional)
        qty_delta = buy_notional / exec_price
        fee_eur = buy_notional * scenario.fee_one_way
        slip_eur = buy_notional * scenario.slippage_one_way
        total_cost = fee_eur + slip_eur
        cash_after = max(0.0, cash - buy_notional - total_cost)
        btc_after = btc_qty + qty_delta
        side = "BUY"
        notional = buy_notional
    else:
        # SELL: cap qty at held BTC.
        sell_val = min(trade_notional, current_btc_val)
        qty_delta = sell_val / exec_price
        fee_eur = sell_val * scenario.fee_one_way
        slip_eur = sell_val * scenario.slippage_one_way
        total_cost = fee_eur + slip_eur
        cash_after = cash + sell_val - total_cost
        btc_after = max(0.0, btc_qty - qty_delta)
        if target_w == 0.0:
            btc_after = 0.0
        side = "SELL"
        notional = sell_val

    eq_after = cash_after + btc_after * exec_price
    w_after = (btc_after * exec_price / eq_after) if eq_after > 0 else 0.0
    now = _now_iso()

    conn.execute(
        """
        INSERT INTO paper_trades (
            trade_time_utc, decision_time_utc, candidate_id, side, reason,
            qty_btc, notional_eur, fill_price, live_spread_bps,
            fee_eur, slippage_eur, total_cost_eur,
            weight_before, weight_after, cash_after_eur, btc_after, equity_after_eur
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            now, decision_time_utc, row["active_candidate"], side, reason,
            round(qty_delta, 8), round(notional, 2), round(exec_price, 2), live_spread_bps,
            round(fee_eur, 4), round(slip_eur, 4), round(total_cost, 4),
            round(w_before, 6), round(w_after, 6), round(cash_after, 2), round(btc_after, 8), round(eq_after, 2),
        ),
    )

    return {
        "side": side,
        "reason": reason,
        "qty_btc": round(qty_delta, 8),
        "notional_eur": round(notional, 2),
        "fill_price": round(exec_price, 2),
        "fee_eur": round(fee_eur, 4),
        "slippage_eur": round(slip_eur, 4),
        "total_cost_eur": round(total_cost, 4),
        "cash_after_eur": round(cash_after, 2),
        "btc_after": round(btc_after, 8),
        "equity_after_eur": round(eq_after, 2),
        "weight_after": round(w_after, 6),
    }


def set_paused(paused: bool, reason: str = "", db_path: Path = PAPER_DB_PATH) -> Dict[str, Any]:
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            "UPDATE portfolio_state SET paused = ?, updated_at_utc = ? WHERE id = 1;",
            (1 if paused else 0, _now_iso()),
        )
        _log_event(
            conn, "WARNING" if paused else "INFO", "control",
            f"Paper trading {'PAUSED' if paused else 'RESUMED'}.",
            {"reason": reason},
        )
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    return get_portfolio_state(db_path)


def set_active_candidate(candidate_id: str, db_path: Path = PAPER_DB_PATH) -> Dict[str, Any]:
    if candidate_id not in PAPER_CANDIDATES:
        raise ValueError(f"Candidate '{candidate_id}' not allowed. Allowed: {PAPER_CANDIDATES}")
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            "UPDATE portfolio_state SET active_candidate = ?, updated_at_utc = ? WHERE id = 1;",
            (candidate_id, _now_iso()),
        )
        _log_event(conn, "INFO", "control", f"Switched active paper candidate to {candidate_id}.", {"candidate_id": candidate_id})
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    return get_portfolio_state(db_path)


def set_cost_scenario(cost_key: str, db_path: Path = PAPER_DB_PATH) -> Dict[str, Any]:
    if cost_key not in PAPER_COST_SCENARIO_KEYS:
        raise ValueError(f"Cost scenario '{cost_key}' not allowed. Allowed: {PAPER_COST_SCENARIO_KEYS}")
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            "UPDATE portfolio_state SET cost_scenario = ?, updated_at_utc = ? WHERE id = 1;",
            (cost_key, _now_iso()),
        )
        _log_event(conn, "INFO", "control", f"Switched paper cost scenario to {cost_key}.", {"cost_scenario": cost_key})
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    return get_portfolio_state(db_path)


def activate_kill_switch(
    reason: str = "Manual Kill-Switch",
    live_price: Optional[float] = None,
    live_spread_bps: Optional[float] = None,
    db_path: Path = PAPER_DB_PATH,
) -> Dict[str, Any]:
    """Immediately flatten any open BTC position to Cash and block all future trades."""
    init_paper_db(db_path)
    conn = _connect(db_path)
    trade_info = None
    try:
        conn.execute("BEGIN IMMEDIATE;")
        row = conn.execute("SELECT * FROM portfolio_state WHERE id = 1;").fetchone()
        price = live_price if live_price and live_price > 0 else (float(row["last_price"]) if row["last_price"] else 0.0)
        now = _now_iso()

        if float(row["btc_qty"]) > 1e-10 and price > 0:
            trade_info = _rebalance_portfolio_locked(
                conn=conn,
                row=row,
                exec_price=price,
                target_w=0.0,
                reason=f"KILL_SWITCH_FLATTEN: {reason}",
                decision_time_utc=row["last_decision_time_utc"],
                live_spread_bps=live_spread_bps,
                cost_key=row["cost_scenario"],
            )
            cash_after = trade_info["cash_after_eur"]
            btc_after = 0.0
            eq_after = trade_info["equity_after_eur"]
            fees_after = float(row["cumulative_fees_eur"]) + float(trade_info["total_cost_eur"])
            tc_after = int(row["trade_count"]) + 1
        else:
            cash_after = float(row["cash_eur"])
            btc_after = 0.0
            eq_after = cash_after
            fees_after = float(row["cumulative_fees_eur"])
            tc_after = int(row["trade_count"])

        peak_eq = max(float(row["peak_equity_eur"]), eq_after)
        conn.execute(
            """
            UPDATE portfolio_state
            SET kill_switch = 1, cash_eur = ?, btc_qty = ?, equity_eur = ?, peak_equity_eur = ?,
                cumulative_fees_eur = ?, trade_count = ?, last_target_weight = 0.0,
                last_signal_action = 'KILL_SWITCH_ACTIVE', updated_at_utc = ?
            WHERE id = 1;
            """,
            (cash_after, btc_after, eq_after, peak_eq, fees_after, tc_after, now),
        )
        _log_event(
            conn, "CRITICAL", "kill_switch",
            f"KILL-SWITCH ACTIVATED: {reason}",
            {"flattened_trade": trade_info},
        )
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()

    return {"state": get_portfolio_state(db_path), "flattened_trade": trade_info}


def reset_kill_switch(confirmation: str, db_path: Path = PAPER_DB_PATH) -> Dict[str, Any]:
    if confirmation.strip().upper() != "RESET KILL SWITCH":
        raise ValueError("Invalid confirmation. Type 'RESET KILL SWITCH' to release.")
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            "UPDATE portfolio_state SET kill_switch = 0, last_signal_action = 'KILL_RESET', updated_at_utc = ? WHERE id = 1;",
            (_now_iso(),),
        )
        _log_event(conn, "WARNING", "kill_switch", "Kill-switch released by explicit confirmation.", {})
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    return get_portfolio_state(db_path)


def run_paper_cycle(
    db_path: Path = PAPER_DB_PATH,
    market_df: Optional[pd.DataFrame] = None,
    book_ticker: Optional[Dict[str, Any]] = None,
    sync_data: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run one deterministic paper-trading decision cycle.

    Respects `kill_switch` (blocks entries & forces flat), `paused` (skips execution),
    and logs real Bid/Ask spread telemetry for Kill-Criterion #7 monitoring.
    """
    init_paper_db(db_path)

    if sync_data:
        try:
            sync_all_data(include_4h=False)
        except Exception as exc:  # noqa: BLE001
            conn = _connect(db_path)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                _log_event(conn, "ERROR", "data_sync", f"Incremental sync failed: {exc}", {})
                conn.execute("COMMIT;")
            finally:
                conn.close()
            raise

    # 1. Fetch read-only live Bid/Ask snapshot if not injected.
    ticker_error: Optional[str] = None
    ticker = book_ticker
    if ticker is None:
        try:
            ticker = fetch_live_book_ticker(SYMBOL, timeout=10)
        except Exception as exc:  # noqa: BLE001
            ticker_error = str(exc)
            ticker = None

    # 2. Load market data (closed bars only).
    if market_df is None:
        df = load_merged_1d(dev_only=False)
    else:
        df = market_df.copy().reset_index(drop=True)

    state_before = get_portfolio_state(db_path)
    candidate_id = state_before["active_candidate"]
    cost_key = state_before["cost_scenario"]
    scenario = COST_SCENARIOS[cost_key]

    # 3. Compute causal signal strictly from closed bars (ML uses dev-only frozen fit!).
    weights, band, probs = compute_candidate_weights(df, candidate_id)
    last_idx = len(df) - 1
    decision_time_utc = pd.to_datetime(df["decision_time_utc"].iloc[last_idx], utc=True).isoformat()
    spot_close = float(df["close"].iloc[last_idx])
    raw_target_w = float(weights.iloc[last_idx])
    signal_prob = float(probs.iloc[last_idx]) if (probs is not None and pd.notna(probs.iloc[last_idx])) else None

    fill_price = float(ticker["mid"]) if ticker else spot_close
    live_bid = float(ticker["bid"]) if ticker else None
    live_ask = float(ticker["ask"]) if ticker else None
    live_spread_bps = float(ticker["spread_bps"]) if ticker else None
    live_half_spread_bps = float(ticker["half_spread_bps"]) if ticker else None
    assumed_one_way_bps = round(scenario.one_way * 10_000.0, 4)
    live_one_way_bps = (
        round(scenario.fee_one_way * 10_000.0 + live_half_spread_bps, 4)
        if live_half_spread_bps is not None
        else None
    )

    trade_result = None
    now = _now_iso()

    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        row = conn.execute("SELECT * FROM portfolio_state WHERE id = 1;").fetchone()
        cash = float(row["cash_eur"])
        btc_qty = float(row["btc_qty"])
        eq_now = cash + btc_qty * fill_price
        drifted_w = (btc_qty * fill_price / eq_now) if eq_now > 0 else 0.0

        if ticker_error:
            _log_event(conn, "ERROR", "book_ticker", f"Public bookTicker failed: {ticker_error}", {"fallback_price": spot_close})

        if int(row["kill_switch"]) == 1:
            action = "BLOCKED_KILL"
            reason = "Kill-Switch active: new entries blocked, flat enforced."
            exec_w = 0.0
            if btc_qty > 1e-10 and not dry_run:
                trade_result = _rebalance_portfolio_locked(
                    conn, row, fill_price, 0.0, "KILL_ENFORCE_FLAT",
                    decision_time_utc, live_spread_bps, cost_key,
                )
        elif int(row["paused"]) == 1:
            action = "PAUSED_SKIP"
            reason = "Paper engine paused: state & position held unchanged."
            exec_w = drifted_w
        else:
            banded_target = apply_rebalance_band(raw_target_w, drifted_w, band=band, force_zero_exit=True)
            if abs(banded_target - drifted_w) <= 1e-6:
                action = "HOLD"
                reason = f"Target w={raw_target_w:.3f} within band/aligned (drifted={drifted_w:.3f})."
                exec_w = drifted_w
            elif dry_run:
                action = "DRY_RUN_WOULD_BUY" if banded_target > drifted_w else "DRY_RUN_WOULD_SELL"
                reason = f"Dry-run preview: w {drifted_w:.3f} -> {banded_target:.3f} (state unchanged)."
                exec_w = drifted_w
            else:
                reason = f"Signal {candidate_id}: w {drifted_w:.3f} -> {banded_target:.3f}" + (
                    f" (p={signal_prob:.3f})" if signal_prob is not None else ""
                )
                trade_result = _rebalance_portfolio_locked(
                    conn, row, fill_price, banded_target, reason,
                    decision_time_utc, live_spread_bps, cost_key,
                )
                if trade_result:
                    action = trade_result["side"]
                    exec_w = trade_result["weight_after"]
                else:
                    action = "HOLD"
                    exec_w = drifted_w

        # Recompute final portfolio snapshot after optional trade.
        if trade_result:
            cash_final = trade_result["cash_after_eur"]
            btc_final = trade_result["btc_after"]
            eq_final = trade_result["equity_after_eur"]
            fees_final = float(row["cumulative_fees_eur"]) + float(trade_result["total_cost_eur"])
            tc_final = int(row["trade_count"]) + 1
        else:
            cash_final = cash
            btc_final = btc_qty
            eq_final = eq_now
            fees_final = float(row["cumulative_fees_eur"])
            tc_final = int(row["trade_count"])

        peak_final = max(float(row["peak_equity_eur"]), eq_final)

        conn.execute(
            """
            INSERT INTO signal_log (
                run_time_utc, decision_time_utc, candidate_id, cost_scenario, action, reason,
                signal_prob, target_weight, drifted_weight_before, executed_weight,
                spot_close, live_bid, live_ask, live_mid, live_spread_bps,
                assumed_one_way_bps, live_one_way_bps, equity_eur, dry_run
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                now, decision_time_utc, candidate_id, cost_key, action, reason,
                signal_prob, round(raw_target_w, 6), round(drifted_w, 6), round(exec_w, 6),
                round(spot_close, 2), live_bid, live_ask, round(fill_price, 2), live_spread_bps,
                assumed_one_way_bps, live_one_way_bps, round(eq_final, 2), 1 if dry_run else 0,
            ),
        )

        if not dry_run:
            conn.execute(
                """
                UPDATE portfolio_state
                SET cash_eur = ?, btc_qty = ?, last_price = ?, equity_eur = ?, peak_equity_eur = ?,
                    cumulative_fees_eur = ?, trade_count = ?, last_decision_time_utc = ?,
                    last_run_utc = ?, last_target_weight = ?, last_spread_bps = ?,
                    last_signal_action = ?, updated_at_utc = ?
                WHERE id = 1;
                """,
                (
                    cash_final, btc_final, fill_price, eq_final, peak_final,
                    fees_final, tc_final, decision_time_utc,
                    now, raw_target_w, live_spread_bps,
                    action, now,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE portfolio_state
                SET last_price = ?, last_run_utc = ?, last_target_weight = ?,
                    last_spread_bps = ?, last_signal_action = ?, updated_at_utc = ?
                WHERE id = 1;
                """,
                (fill_price, now, raw_target_w, live_spread_bps, action, now),
            )

        _log_event(
            conn, "INFO", "paper_cycle",
            f"Cycle completed: {action} ({candidate_id})",
            {
                "dry_run": dry_run,
                "decision_time_utc": decision_time_utc,
                "target_weight": round(raw_target_w, 4),
                "live_spread_bps": live_spread_bps,
                "ticker_error": ticker_error,
                "trade": trade_result,
            },
        )
        conn.execute("COMMIT;")
    except Exception as exc:
        conn.execute("ROLLBACK;")
        err_conn = _connect(db_path)
        try:
            err_conn.execute("BEGIN IMMEDIATE;")
            _log_event(err_conn, "ERROR", "paper_cycle", f"Cycle failed: {exc}", {})
            err_conn.execute("COMMIT;")
        finally:
            err_conn.close()
        raise
    finally:
        conn.close()

    return {
        "action": action,
        "reason": reason,
        "dry_run": dry_run,
        "decision_time_utc": decision_time_utc,
        "candidate_id": candidate_id,
        "cost_scenario": cost_key,
        "target_weight": round(raw_target_w, 6),
        "signal_prob": signal_prob,
        "live_spread_bps": live_spread_bps,
        "assumed_one_way_bps": assumed_one_way_bps,
        "live_one_way_bps": live_one_way_bps,
        "ticker_error": ticker_error,
        "trade": trade_result,
        "state": get_portfolio_state(db_path),
        "spread_audit": get_paper_spread_audit(db_path),
    }


def get_portfolio_state(db_path: Path = PAPER_DB_PATH) -> Dict[str, Any]:
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM portfolio_state WHERE id = 1;").fetchone()
        d = dict(row)
    finally:
        conn.close()

    init_cap = float(d["initial_capital_eur"])
    eq = float(d["equity_eur"])
    peak = float(d["peak_equity_eur"])
    d["pnl_eur"] = round(eq - init_cap, 2)
    d["pnl_pct"] = round(((eq / init_cap) - 1.0) * 100.0, 3) if init_cap > 0 else 0.0
    d["drawdown_pct"] = round(((eq / peak) - 1.0) * 100.0, 3) if peak > 0 else 0.0
    d["position_value_eur"] = round(float(d["btc_qty"]) * float(d["last_price"] or 0.0), 2)
    d["current_weight"] = round((d["position_value_eur"] / eq) if eq > 0 else 0.0, 4)
    if int(d["kill_switch"]) == 1:
        d["status_mode"] = "KILL-SWITCH ACTIVE"
    elif int(d["paused"]) == 1:
        d["status_mode"] = "PAUSED"
    else:
        d["status_mode"] = "RUNNING"
    return d


def get_signal_logs(db_path: Path = PAPER_DB_PATH, limit: int = 200) -> pd.DataFrame:
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM signal_log ORDER BY id DESC LIMIT ?;", (limit,)
        ).fetchall()
    finally:
        conn.close()
    return pd.DataFrame([dict(r) for r in rows])


def get_paper_trades(db_path: Path = PAPER_DB_PATH, limit: int = 200) -> pd.DataFrame:
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM paper_trades ORDER BY id DESC LIMIT ?;", (limit,)
        ).fetchall()
    finally:
        conn.close()
    return pd.DataFrame([dict(r) for r in rows])


def get_system_events(db_path: Path = PAPER_DB_PATH, limit: int = 200) -> pd.DataFrame:
    init_paper_db(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM system_events ORDER BY id DESC LIMIT ?;", (limit,)
        ).fetchall()
    finally:
        conn.close()
    return pd.DataFrame([dict(r) for r in rows])


def get_paper_spread_audit(db_path: Path = PAPER_DB_PATH) -> Dict[str, Any]:
    """Evaluate Kill-Criterion #7 telemetry: live measured execution cost vs assumption."""
    signals = get_signal_logs(db_path, limit=500)
    if signals.empty:
        return {
            "n_observations": 0,
            "avg_live_spread_bps": None,
            "max_live_spread_bps": None,
            "avg_live_one_way_bps": None,
            "assumed_one_way_bps": None,
            "avg_cost_ratio_vs_assumption": None,
            "status": "PENDING",
        }
    valid = signals.dropna(subset=["live_one_way_bps", "assumed_one_way_bps"])
    if valid.empty:
        return {
            "n_observations": 0,
            "avg_live_spread_bps": None,
            "max_live_spread_bps": None,
            "avg_live_one_way_bps": None,
            "assumed_one_way_bps": None,
            "avg_cost_ratio_vs_assumption": None,
            "status": "PENDING",
        }
    avg_live_1w = float(valid["live_one_way_bps"].mean())
    avg_assumed_1w = float(valid["assumed_one_way_bps"].mean())
    ratio = (avg_live_1w / avg_assumed_1w) if avg_assumed_1w > 0 else 0.0
    return {
        "n_observations": int(len(valid)),
        "avg_live_spread_bps": round(float(valid["live_spread_bps"].mean()), 4),
        "max_live_spread_bps": round(float(valid["live_spread_bps"].max()), 4),
        "avg_live_one_way_bps": round(avg_live_1w, 4),
        "assumed_one_way_bps": round(avg_assumed_1w, 4),
        "avg_cost_ratio_vs_assumption": round(ratio, 4),
        "status": "PASS" if ratio <= 2.0 else "KILL",
    }
