"""Phase 4 mandatory tests for the atomic SQLite paper-trading engine.

Covers:
1. Initial 10,000 EUR virtual state.
2. Buy signal execution, exact cost deduction, and live spread logging.
3. Pause holds open position & cash unchanged even when signal flips.
4. Kill-switch flattens immediately to Cash and blocks subsequent Long entries.
5. Kill-Criterion #7 spread monitoring (PASS normal spread vs KILL huge spread).
6. API timeout/failure logs structured error cleanly without corrupting state.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.paper_engine import (
    activate_kill_switch,
    get_paper_spread_audit,
    get_paper_trades,
    get_portfolio_state,
    get_signal_logs,
    get_system_events,
    init_paper_db,
    reset_kill_switch,
    run_paper_cycle,
    set_paused,
)


def _mock_market(uptrend: bool = True) -> pd.DataFrame:
    n = 120
    ot = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC").as_unit("ns")
    if uptrend:
        close = np.concatenate([np.full(60, 100.0), np.linspace(100.0, 140.0, 60)])
    else:
        close = np.concatenate([np.full(60, 140.0), np.linspace(140.0, 90.0, 60)])
    return pd.DataFrame(
        {
            "open_time_utc": ot,
            "decision_time_utc": (ot + pd.Timedelta(days=1)).as_unit("ns"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume_base": np.full(n, 1000.0),
            "quote_vol": close * 1000.0,
            "n_trades": np.full(n, 10000),
            "taker_buy_base_vol": np.full(n, 500.0),
            "taker_buy_quote_vol": close * 500.0,
        }
    )


def _mock_ticker(mid: float = 140.0, spread_bps: float = 1.0) -> dict:
    half = mid * (spread_bps / 20_000.0)
    return {
        "symbol": "BTCUSDT",
        "bid": mid - half,
        "ask": mid + half,
        "mid": mid,
        "spread_bps": spread_bps,
        "half_spread_bps": spread_bps / 2.0,
        "fetched_at_utc": "2024-05-01T00:05:00+00:00",
    }


def test_initial_state_and_buy_execution(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    init_paper_db(db)
    s0 = get_portfolio_state(db)
    assert s0["cash_eur"] == 10_000.0
    assert s0["btc_qty"] == 0.0
    assert s0["status_mode"] == "RUNNING"

    res = run_paper_cycle(db_path=db, market_df=_mock_market(uptrend=True), book_ticker=_mock_ticker(140.0, 2.0))
    assert res["action"] == "BUY"
    assert res["state"]["btc_qty"] > 0.0
    assert res["state"]["cash_eur"] == pytest.approx(0.0, abs=0.05)
    # 10,000 EUR allocated with 15 bps one-way cost -> equity ~= 10000 / 1.0015
    assert res["state"]["equity_eur"] == pytest.approx(10_000.0 / 1.0015, abs=0.25)

    trades = get_paper_trades(db)
    assert len(trades) == 1
    assert trades.loc[0, "side"] == "BUY"
    assert trades.loc[0, "live_spread_bps"] == 2.0

    logs = get_signal_logs(db)
    assert len(logs) == 1
    assert logs.loc[0, "action"] == "BUY"


def test_pause_holds_position_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    run_paper_cycle(db_path=db, market_df=_mock_market(uptrend=True), book_ticker=_mock_ticker(140.0, 1.0))
    before = get_portfolio_state(db)

    set_paused(True, reason="maintenance", db_path=db)
    assert get_portfolio_state(db)["status_mode"] == "PAUSED"

    # Market flips to downtrend -> MUST NOT sell while paused!
    res = run_paper_cycle(db_path=db, market_df=_mock_market(uptrend=False), book_ticker=_mock_ticker(90.0, 1.0))
    assert res["action"] == "PAUSED_SKIP"
    after = get_portfolio_state(db)
    assert after["btc_qty"] == before["btc_qty"]
    assert after["cash_eur"] == before["cash_eur"]
    assert len(get_paper_trades(db)) == 1


def test_kill_switch_flattens_and_blocks_entries(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    run_paper_cycle(db_path=db, market_df=_mock_market(uptrend=True), book_ticker=_mock_ticker(140.0, 1.0))
    assert get_portfolio_state(db)["btc_qty"] > 0.0

    ks = activate_kill_switch(reason="emergency test", live_price=140.0, live_spread_bps=1.0, db_path=db)
    assert ks["state"]["status_mode"] == "KILL-SWITCH ACTIVE"
    assert ks["state"]["btc_qty"] == 0.0
    assert ks["flattened_trade"]["side"] == "SELL"
    assert "KILL_SWITCH_FLATTEN" in ks["flattened_trade"]["reason"]

    # Subsequent strong Long signal MUST be blocked!
    res_blocked = run_paper_cycle(db_path=db, market_df=_mock_market(uptrend=True), book_ticker=_mock_ticker(150.0, 1.0))
    assert res_blocked["action"] == "BLOCKED_KILL"
    assert get_portfolio_state(db)["btc_qty"] == 0.0

    # Wrong reset phrase rejected.
    with pytest.raises(ValueError):
        reset_kill_switch("wrong", db_path=db)

    # Valid reset unlocks.
    reset_kill_switch("RESET KILL SWITCH", db_path=db)
    assert get_portfolio_state(db)["status_mode"] == "RUNNING"


def test_spread_audit_kill_criterion_7(tmp_path: Path) -> None:
    db_ok = tmp_path / "ok.db"
    run_paper_cycle(db_path=db_ok, market_df=_mock_market(True), book_ticker=_mock_ticker(140.0, 2.0), dry_run=True)
    audit_ok = get_paper_spread_audit(db_ok)
    assert audit_ok["status"] == "PASS"
    assert audit_ok["avg_cost_ratio_vs_assumption"] < 2.0

    db_bad = tmp_path / "bad.db"
    # A_30 assumes 15 bps one-way (10 fee + 5 slip). Spread of 50 bps -> half_spread=25 bps -> live 1w=35 bps (> 2x 15 bps)!
    run_paper_cycle(db_path=db_bad, market_df=_mock_market(True), book_ticker=_mock_ticker(140.0, 50.0), dry_run=True)
    audit_bad = get_paper_spread_audit(db_bad)
    assert audit_bad["status"] == "KILL"
    assert audit_bad["avg_cost_ratio_vs_assumption"] > 2.0


def test_book_ticker_timeout_logged_without_state_corruption(tmp_path: Path) -> None:
    db = tmp_path / "err.db"
    with patch("src.paper_engine.fetch_live_book_ticker", side_effect=TimeoutError("simulated timeout")):
        res = run_paper_cycle(db_path=db, market_df=_mock_market(True), book_ticker=None, dry_run=True)
    assert res["ticker_error"] == "simulated timeout"
    assert get_portfolio_state(db)["cash_eur"] == 10_000.0
    events = get_system_events(db)
    assert (events["level"] == "ERROR").any()
