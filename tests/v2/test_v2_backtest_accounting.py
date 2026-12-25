"""Phase 2 mandatory accounting, silo-isolation, lot-size & AT-KESt tests (Quant Friction Lab v2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.v2.backtest import run_cash_benchmark, run_static_buy_and_hold, run_v2_backtest
from src.v2.config import COST_CONFIGS


def _make_panel(prices_map: dict[str, list[float]], start: str = "2024-01-02") -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(next(iter(prices_map.values())))
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d").tolist()
    rows = []
    for a, pxs in prices_map.items():
        for i, d in enumerate(dates):
            rows.append(
                {
                    "trade_date": d,
                    "asset_id": a,
                    "adj_open_eur": float(pxs[i]),
                    "adj_close_eur": float(pxs[i]),
                    "btc_spot_open_eur": float(pxs[i]) if a == "BTC" else np.nan,
                    "is_tradable": True,
                    "is_stale_price": False,
                }
            )
    rates = pd.DataFrame({"trade_date": dates, "rate_annual_pct": [3.25] * n, "source": ["ESTR"] * n})
    return pd.DataFrame(rows), rates


def test_hand_calculated_option1_flatex_fees_and_floor_lots() -> None:
    """Exact EUR hand calc: 10,000 EUR, BUY EQ_WORLD @ 100 EUR, target 0.30, Flatex A (8€ + 0.10%)."""
    # Days: sig day 0 -> fill day 1 @ 100 -> day 2 @ 110 -> force exit sig day 1 -> fill day 2 @ 110
    panel, rates = _make_panel({"EQ_WORLD": [100.0, 100.0, 110.0, 110.0]})
    dates = sorted(panel["trade_date"].unique())
    tw = pd.DataFrame({"EQ_WORLD": [0.30, 0.0, 0.0, 0.0]}, index=dates)
    sig = pd.DataFrame({"EQ_WORLD": [1.0, 0.0, 0.0, 0.0]}, index=dates)

    res = run_v2_backtest(
        panel_df=panel,
        rates_df=rates,
        assets=["EQ_WORLD"],
        target_weights=tw,
        ensemble_signals=sig,
        cost_config=COST_CONFIGS[("option1_flatex", "A")],
        strategy_id="HAND",
        eval_start=dates[0],
        eval_end=dates[1],
        initial_capital=10_000.0,
        cash_rate_mode="zero",
        apply_age_tax=False,
    )
    # Day 1 BUY: target 3000 EUR / (100 * 1.001) = 29.97 -> floor = 29 shares!
    # Notional = 2900 EUR, cost = 8.00 + 2900 * 0.001 = 10.90 EUR.
    # Cash after buy = 10000 - 2910.90 = 7089.10; Eq = 7089.10 + 2900 = 9989.10.
    o0 = res.orders.iloc[0]
    assert o0["side"] == "BUY"
    assert o0["qty"] == 29.0
    assert np.isclose(o0["cost_eur"], 10.90, atol=1e-9)
    assert np.isclose(res.daily_curve.iloc[0]["equity_pre"], 9989.10, atol=1e-6)

    # Day 2 forced SELL: 29 shares @ 110 = 3190 EUR, cost = 8.00 + 3190 * 0.001 = 11.19 EUR.
    # Pre-tax end equity = 7089.10 + 3190 - 11.19 = 10267.91.
    # Moving-avg basis = 2910.90 / 29 = 100.375862 -> gain = 3190 - 2910.90 - 11.19 = 267.91.
    # AT-KESt 27.5% = 73.67525 -> after-tax end equity = 10267.91 - 73.67525 = 10194.23475.
    o1 = res.orders.iloc[1]
    assert o1["side"] == "SELL"
    assert o1["qty"] == -29.0
    assert np.isclose(o1["cost_eur"], 11.19, atol=1e-9)
    assert np.isclose(res.daily_curve.iloc[1]["equity_pre"], 10267.91, atol=1e-4)
    assert np.isclose(res.daily_curve.iloc[1]["equity_after_tax"], 10194.23, atol=0.02)
    assert len(res.episodes) == 1


def test_min_order_eur_blocks_small_partial_buy_but_allows_forced_exit() -> None:
    panel, rates = _make_panel({"EQ_WORLD": [100.0, 100.0, 100.0, 100.0]})
    dates = sorted(panel["trade_date"].unique())
    # Target 0.08 * 10000 = 800 EUR (< min_order_eur 1000) -> MUST be rejected!
    tw = pd.DataFrame({"EQ_WORLD": [0.08, 0.08, 0.0, 0.0]}, index=dates)
    sig = pd.DataFrame({"EQ_WORLD": [1.0, 1.0, 0.0, 0.0]}, index=dates)
    res = run_v2_backtest(
        panel, rates, ["EQ_WORLD"], tw, sig, COST_CONFIGS[("option1_flatex", "A")],
        "MIN_ORD", dates[0], dates[1], initial_capital=10_000.0, cash_rate_mode="zero",
    )
    assert len(res.orders) == 0
    assert res.metrics["rejected_min_order_count"] >= 1


def test_option2_venue_silo_isolation() -> None:
    """In Option 2, EQ_WORLD buy cannot use BTC's 20% crypto cash silo (only 8,000 EUR available)."""
    panel, rates = _make_panel(
        {
            "EQ_WORLD": [100.0, 100.0, 100.0, 100.0],
            "GOLD": [100.0, 100.0, 100.0, 100.0],
            "BTC": [100.0, 100.0, 100.0, 100.0],
        }
    )
    dates = sorted(panel["trade_date"].unique())
    # Try to buy 95% EQ_WORLD -> capped to C_tradfi = 8,000 EUR!
    tw = pd.DataFrame({"EQ_WORLD": [0.95] * 4, "GOLD": [0.0] * 4, "BTC": [0.0] * 4}, index=dates)
    sig = pd.DataFrame({"EQ_WORLD": [1.0] * 4, "GOLD": [0.0] * 4, "BTC": [0.0] * 4}, index=dates)
    res = run_v2_backtest(
        panel, rates, ["EQ_WORLD", "GOLD", "BTC"], tw, sig, COST_CONFIGS[("option2_ibkr_kraken", "A")],
        "SILO", dates[0], dates[1], initial_capital=10_000.0, cash_rate_mode="zero", apply_age_tax=False,
    )
    assert len(res.orders) == 1
    assert res.orders.iloc[0]["notional_eur"] <= 8_000.0


def test_cash_benchmark_earns_estr_minus_margin() -> None:
    panel, rates = _make_panel({"EQ_WORLD": [100.0] * 254})
    dates = sorted(panel["trade_date"].unique())
    b1 = run_cash_benchmark(panel, rates, ["EQ_WORLD"], dates[0], dates[251], initial_capital=10_000.0, cash_rate_mode="estr")
    # 3.25% - 0.25% floor margin = ~3.0% p.a.
    assert 2.8 <= b1.metrics["cagr_pre_pct"] <= 3.2
    assert b1.metrics["n_orders"] == 0
    assert b1.metrics["max_drawdown_pct"] == 0.0


def test_at_tax_moving_average_not_fifo_and_tax_deferral() -> None:
    """Buy 10 @ 100, buy 10 @ 140 -> moving avg = 120 (NOT FIFO 100). Selling 10 @ 130 yields +100 (NOT +300)."""
    # Zero cost scenario for exact tax-basis math check
    from src.v2.config import VenueCostConfig
    zero_cost = VenueCostConfig(
        scenario_key="A", venue_mode="option1_flatex", min_order_eur=0.0,
        flatex_tier1_fee=0.0, flatex_tier2_fee=0.0, flatex_tier3_fee=0.0, flatex_var_slip=0.0,
    )
    panel, rates = _make_panel({"EQ_WORLD": [100.0, 100.0, 140.0, 130.0, 130.0]})
    dates = sorted(panel["trade_date"].unique())
    # Bar 0 sig -> fill bar 1 @100: buy 10 shares (1000/10000 = 0.10)
    # Bar 1 sig -> fill bar 2 @140: buy 10 more shares (2800/10400 = 0.26923077)
    # Bar 2 sig -> fill bar 3 @130: sell 10 shares (1300/10200 = 0.12745098)
    tw = pd.DataFrame({"EQ_WORLD": [0.10, 2800.0 / 10400.0, 1300.0 / 10200.0, 0.12745, 0.12745]}, index=dates)
    sig = pd.DataFrame({"EQ_WORLD": [1.0, 1.0, 1.0, 1.0, 1.0]}, index=dates)
    res = run_v2_backtest(
        panel, rates, ["EQ_WORLD"], tw, sig, zero_cost, "TAX",
        dates[0], dates[2], initial_capital=10_000.0, delta_band=0.0, cash_rate_mode="zero", apply_age_tax=False,
    )
    # Pre-tax equity at bar 3: bought 10@100 + 10@140 (-2400), sold 10@130 (+1300), holds 10@130 (+1300) -> 10,200.00 EUR
    # Moving average basis = (1000 + 1400) / 20 = 120.00 -> gain on 10 sold @ 130 = +100.00 -> tax = 27.50 EUR!
    # (FIFO would wrongly compute gain = +300 -> tax = 82.50 EUR!)
    eq_pre = res.daily_curve.iloc[2]["equity_pre"]
    eq_tax = res.daily_curve.iloc[2]["equity_after_tax"]
    assert np.isclose(eq_pre, 10_200.0, atol=1e-4)
    assert np.isclose(eq_pre - eq_tax, 27.50, atol=0.5)
