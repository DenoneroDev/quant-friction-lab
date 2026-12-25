"""Tab 6: Paper-Trading-Log, Execution-Audit, Exports & System-Logs."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.paper_engine import (
    get_paper_spread_audit,
    get_paper_trades,
    get_signal_logs,
    get_system_events,
)
from src.test_runner import load_last_pytest


def render_paper_logs() -> None:
    st.markdown("## 🧾 Paper-Trading-Log, Execution-Audit & System-Logs")

    signals = get_signal_logs(limit=500)
    trades = get_paper_trades(limit=500)
    events = get_system_events(limit=500)
    spread_audit = get_paper_spread_audit()

    # Live Spread vs Backtest Assumption (Kill #7)
    st.markdown("### Kill-Kriterium #7: Live-Spread vs. Backtest-Kostenannahme")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Status (#7)", spread_audit["status"])
    s2.metric("Messungen", str(spread_audit["n_observations"]))
    s3.metric(
        "Ø Live Bid/Ask Spread",
        f"{spread_audit['avg_live_spread_bps']:.4f} bps" if spread_audit["avg_live_spread_bps"] is not None else "—",
    )
    s4.metric(
        "Ø Live 1-Way vs Annahme",
        f"{spread_audit['avg_cost_ratio_vs_assumption']:.2f}×" if spread_audit["avg_cost_ratio_vs_assumption"] is not None else "—",
        "Limit: ≤ 2.0×",
    )

    if not signals.empty:
        valid_sp = signals.dropna(subset=["live_one_way_bps", "assumed_one_way_bps"]).sort_values("id")
        if not valid_sp.empty:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=valid_sp["run_time_utc"], y=valid_sp["live_one_way_bps"], name="Live 1-Way (Fee + ½ Spread) bps", marker_color="#38bdf8"))
            fig.add_trace(go.Scatter(x=valid_sp["run_time_utc"], y=valid_sp["assumed_one_way_bps"], name="Backtest-Annahme 1-Way bps", line=dict(color="#facc15", dash="dash")))
            fig.add_trace(go.Scatter(x=valid_sp["run_time_utc"], y=valid_sp["assumed_one_way_bps"] * 2.0, name="2× Kill-Schwelle bps", line=dict(color="#ef4444", dash="dot")))
            fig.update_layout(template="plotly_dark", height=280, yaxis_title="bps (one-way)")
            st.plotly_chart(fig, use_container_width=True)

    # Tables & Exports
    st.markdown("### Virtuelle Paper-Trades")
    if trades.empty:
        st.info("Noch keine ausgeführten virtuellen Paper-Trades (Dry-Runs verändern das Portfolio nicht).")
    else:
        st.dataframe(trades, use_container_width=True, hide_index=True)

    st.markdown("### Tägliche Signal-Entscheidungen")
    if signals.empty:
        st.info("Noch keine Signal-Logs vorhanden.")
    else:
        st.dataframe(signals, use_container_width=True, hide_index=True)

    # Export buttons
    e1, e2, e3, e4 = st.columns(4)
    e1.download_button(
        "⬇️ Trades (CSV)",
        data=trades.to_csv(index=False).encode("utf-8"),
        file_name="qfl_paper_trades.csv",
        mime="text/csv",
        use_container_width=True,
    )
    e2.download_button(
        "⬇️ Signale (CSV)",
        data=signals.to_csv(index=False).encode("utf-8"),
        file_name="qfl_signal_logs.csv",
        mime="text/csv",
        use_container_width=True,
    )
    e3.download_button(
        "⬇️ Signale (JSON)",
        data=signals.to_json(orient="records", indent=2).encode("utf-8"),
        file_name="qfl_signal_logs.json",
        mime="application/json",
        use_container_width=True,
    )
    e4.download_button(
        "⬇️ System-Events (JSON)",
        data=events.to_json(orient="records", indent=2).encode("utf-8"),
        file_name="qfl_system_events.json",
        mime="application/json",
        use_container_width=True,
    )

    st.markdown("### Strukturierte System- & Fehler-Logs")
    if not events.empty:
        lvl_filter = st.multiselect("Log-Level Filter", ["INFO", "WARNING", "ERROR", "CRITICAL"], default=["INFO", "WARNING", "ERROR", "CRITICAL"])
        ev_view = events[events["level"].isin(lvl_filter)]
        st.dataframe(ev_view, use_container_width=True, hide_index=True)

    st.markdown("### Letzte `pytest`-Ergebnisse")
    lp = load_last_pytest()
    if lp:
        badge = "PASS" if lp["passed"] else "FAIL"
        st.write(f"**Status:** `{badge}` · **Zeit:** `{lp['timestamp_utc']}` · **Zusammenfassung:** `{lp['summary_line']}`")
        st.code(lp["output"], language="text")
    else:
        st.caption("Noch kein persistierter pytest-Lauf. Starte ihn im Overwatch-Tab oder per CLI.")
