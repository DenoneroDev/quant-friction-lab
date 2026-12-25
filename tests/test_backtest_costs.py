"""Phase 2 tests: exact hand-calculated cost math at 30 & 60 bps RT,
drifted-weight mechanics, rebalancing band, No-Close-Fill proof, B0/B1, and R1 hysteresis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import apply_rebalance_band, run_backtest
from src.config import COST_SCENARIOS
from src.strategies import (
    strategy_b0_buy_and_hold,
    strategy_b1_cash,
    strategy_r1_regime_trend,
)


def _make_ohlc(opens: list[float], closes: list[float] | None = None) -> pd.DataFrame:
    n = len(opens)
    if closes is None:
        closes = [o * 1.001 for o in opens]
    open_times = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC").as_unit("ns")
    return pd.DataFrame(
        {
            "open_time_utc": open_times,
            "decision_time_utc": (open_times + pd.Timedelta(days=1)).as_unit("ns"),
            "open": [float(x) for x in opens],
            "high": [float(max(o, c)) * 1.01 for o, c in zip(opens, closes)],
            "low": [float(min(o, c)) * 0.99 for o, c in zip(opens, closes)],
            "close": [float(x) for x in closes],
        }
    )


@pytest.mark.parametrize("cost_key,one_way", [("A_30", 0.0015), ("B_60", 0.0030)])
def test_hand_calculated_single_trade_costs(cost_key: str, one_way: float) -> None:
    """Exact hand-calculation proof for 1 roundtrip trade at 30 bps and 60 bps RT.

    opens:   [99, 100, 110, 110, 120]
    signals: [1,   1,   0,   0,   0]
    - Bar 0 (decision at close[0]): w=1 -> fills at open[1]=100, holds to open[2]=110 (+10%).
      delta_w=1.0, cost=one_way. E1 = 10000 * (1 + 0.10 - one_way).
    - Bar 1 (decision at close[1]): w=1 -> already drifted to 1.0, holds open[2]=110 -> open[3]=110 (0%).
      delta_w=0.0, cost=0. E2 = E1.
    - Bar 2 (decision at close[2]): w=0 -> exits at open[3]=110, holds cash to open[4]=120.
      delta_w=1.0, cost=one_way. E3 = E2 * (1 - one_way).
    """
    df = _make_ohlc(opens=[99.0, 100.0, 110.0, 110.0, 120.0])
    w = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0])

    res = run_backtest(df, w, COST_SCENARIOS[cost_key], strategy_id="hand_test", initial_capital=10_000.0)
    curve = res.equity_curve

    e1_expected = 10_000.0 * (1.0 + 0.10 - one_way)
    e2_expected = e1_expected
    e3_expected = e2_expected * (1.0 - one_way)

    assert len(curve) == 3
    assert curve.loc[0, "equity_eur"] == pytest.approx(e1_expected, rel=1e-12)
    assert curve.loc[1, "equity_eur"] == pytest.approx(e2_expected, rel=1e-12)
    assert curve.loc[2, "equity_eur"] == pytest.approx(e3_expected, rel=1e-12)
    assert curve.loc[0, "delta_w"] == pytest.approx(1.0, abs=1e-12)
    assert curve.loc[1, "delta_w"] == pytest.approx(0.0, abs=1e-12)
    assert curve.loc[2, "delta_w"] == pytest.approx(1.0, abs=1e-12)

    assert res.metrics["n_completed_trades"] == 1
    assert len(res.trades) == 1
    assert not bool(res.trades.loc[0, "is_open"])
    assert res.trades.loc[0, "entry_price"] == pytest.approx(100.0, abs=1e-6)
    assert res.trades.loc[0, "exit_price"] == pytest.approx(110.0, abs=1e-6)
    assert res.trades.loc[0, "net_pnl_eur"] == pytest.approx(e3_expected - 10_000.0, abs=0.02)


def test_drifted_weight_and_rebalance_band() -> None:
    """Verify w_drifted = w * (1+r) / (1 + w*r) and band suppression."""
    # Start w=0.5, asset rallies +20% on bar 0 -> drifted weight before bar 1 = 0.6 / 1.1.
    df = _make_ohlc(opens=[100.0, 100.0, 120.0, 120.0, 120.0])
    w = pd.Series([0.5, 0.5, 0.5, 0.0, 0.0])
    expected_drifted = (0.5 * 1.2) / (1.0 + 0.5 * 0.2)

    res_no_band = run_backtest(df, w, COST_SCENARIOS["A_30"], rebalance_band=0.0)
    assert res_no_band.equity_curve.loc[1, "drifted_weight_before"] == pytest.approx(expected_drifted, rel=1e-12)
    assert res_no_band.equity_curve.loc[1, "delta_w"] == pytest.approx(abs(0.5 - expected_drifted), rel=1e-12)

    # With band=0.10, |0.5 - 0.54545| = 0.04545 <= 0.10 -> NO rebalance trade!
    res_band = run_backtest(df, w, COST_SCENARIOS["A_30"], rebalance_band=0.10)
    assert res_band.equity_curve.loc[1, "drifted_weight_before"] == pytest.approx(expected_drifted, rel=1e-12)
    assert res_band.equity_curve.loc[1, "delta_w"] == pytest.approx(0.0, abs=1e-12)
    assert res_band.equity_curve.loc[1, "executed_weight"] == pytest.approx(expected_drifted, rel=1e-12)

    # Full exit to 0.0 is forced even when drifted weight < band.
    assert apply_rebalance_band(0.0, 0.05, band=0.10, force_zero_exit=True) == 0.0


def test_no_close_fill_invariant() -> None:
    """Changing Close_t must NOT affect realized period return when weights & Open_{t+1..t+2} are fixed."""
    df_a = _make_ohlc(opens=[100.0, 102.0, 105.0, 108.0], closes=[99.0, 101.0, 104.0, 107.0])
    df_b = _make_ohlc(opens=[100.0, 102.0, 105.0, 108.0], closes=[500.0, 1.0, 999.0, 2.0])
    w = pd.Series([1.0, 1.0, 0.0, 0.0])

    res_a = run_backtest(df_a, w, COST_SCENARIOS["B_60"])
    res_b = run_backtest(df_b, w, COST_SCENARIOS["B_60"])

    np.testing.assert_allclose(
        res_a.equity_curve["equity_eur"].to_numpy(),
        res_b.equity_curve["equity_eur"].to_numpy(),
        atol=1e-12,
    )


def test_b0_and_b1_benchmarks() -> None:
    df = _make_ohlc(opens=[100.0, 100.0, 150.0, 120.0])
    res_b0 = run_backtest(df, strategy_b0_buy_and_hold(df), COST_SCENARIOS["A_30"], strategy_id="B0")
    res_b1 = run_backtest(df, strategy_b1_cash(df), COST_SCENARIOS["A_30"], strategy_id="B1")

    # B0 pays taker entry fee exactly once (bar 0).
    assert res_b0.equity_curve["delta_w"].iloc[0] == pytest.approx(1.0)
    assert res_b0.equity_curve["delta_w"].iloc[1:].sum() == pytest.approx(0.0)
    expected_b0 = 10_000.0 * (1.0 + 0.50 - 0.0015) * (1.0 - 0.20)
    assert res_b0.metrics["final_equity_eur"] == pytest.approx(expected_b0, abs=0.02)

    # B1 stays flat with 0 return, 0 DD, 0 trades, 0 fees.
    assert res_b1.metrics["total_return_pct"] == 0.0
    assert res_b1.metrics["max_drawdown_pct"] == 0.0
    assert res_b1.metrics["n_completed_trades"] == 0
    assert res_b1.metrics["total_cost_eur"] == 0.0


def test_r1_hysteresis_suppresses_whipsaw() -> None:
    # Flat baseline at 100 for 50 bars, then oscillate within ±0.5% around 100 -> must NOT enter!
    closes = [100.0] * 50 + [100.4, 99.6, 100.5, 99.5, 100.3, 99.7] + [105.0, 100.2, 95.0]
    df = _make_ohlc(opens=closes, closes=closes)
    w = strategy_r1_regime_trend(df, sma_window=50, hysteresis=0.01)

    # During small oscillation bars 50..55, stays strictly 0.0.
    assert (w.iloc[:56] == 0.0).all()
    # Strong breakout above 1.01 * SMA triggers entry.
    assert w.iloc[56] == 1.0
    # Slight dip above 0.99 * SMA keeps Long.
    assert w.iloc[57] == 1.0
    # Drop below 0.99 * SMA triggers exit.
    assert w.iloc[58] == 0.0
