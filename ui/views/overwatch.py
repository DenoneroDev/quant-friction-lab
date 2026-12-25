"""Tab 1: Overwatch & Live-Status (Command Center & Controls)."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from src.config import (
    COST_SCENARIOS,
    PAPER_CANDIDATES,
    PAPER_COST_SCENARIO_KEYS,
    STRATEGY_LABELS,
)
from src.fetch_data import load_data_quality, sync_all_data
from src.paper_engine import (
    LIVE_EXECUTION_ENABLED,
    activate_kill_switch,
    get_paper_spread_audit,
    get_portfolio_state,
    reset_kill_switch,
    run_paper_cycle,
    set_active_candidate,
    set_cost_scenario,
    set_paused,
)
from src.pipeline import load_dev_reports
from src.test_runner import load_last_pytest, run_pytest_suite


def _status_badge_html(mode: str) -> str:
    colors = {
        "RUNNING": ("#0f5132", "#75e6a4", "● RUNNING"),
        "PAUSED": ("#664d03", "#ffd466", "❚❚ PAUSED"),
        "KILL-SWITCH ACTIVE": ("#842029", "#ff8a95", "■ KILL-SWITCH ACTIVE"),
    }
    bg, fg, label = colors.get(mode, ("#333", "#eee", mode))
    return (
        f'<span style="background:{bg};color:{fg};padding:4px 12px;'
        f'border-radius:999px;font-weight:700;font-size:0.85rem;letter-spacing:0.03em;">{label}</span>'
    )


def render_overwatch() -> None:
    st.markdown("## 🎯 Overwatch & Live-Status (Command Center)")
    st.caption(
        "Read-Only öffentliche Marktdaten (kein Echtgeld, keine Exchange-API-Keys). "
        f"Live-Order-Execution: {'AKTIVIERT' if LIVE_EXECUTION_ENABLED else 'DEAKTIVIERT (Stub-only)'}."
    )

    state = get_portfolio_state()
    spread_audit = get_paper_spread_audit()
    quality = load_data_quality()
    dev_reports = load_dev_reports()
    summary = dev_reports.get("summary") or {}

    # Top status banner
    st.markdown(
        f"**System-Status:** {_status_badge_html(state['status_mode'])} &nbsp;&nbsp; "
        f"**Aktiver Kandidat:** `{state['active_candidate']}` &nbsp;&nbsp; "
        f"**Kosten-Szenario:** `{COST_SCENARIOS[state['cost_scenario']].label}`",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Row 1: System Health
    st.markdown("### System-Health")
    h1, h2, h3, h4, h5 = st.columns(5)

    last_candle = quality.get("track_a", {}).get("end_utc", "—") if quality else "—"
    age_label = "—"
    if last_candle != "—":
        dt_last = pd.Timestamp(last_candle)
        hours_ago = (datetime.now(timezone.utc) - dt_last.to_pydatetime()).total_seconds() / 3600.0
        age_label = f"vor {hours_ago:.1f} h"

    h1.metric("Letzte Kerze (UTC)", last_candle[:16].replace("T", " ") if last_candle != "—" else "—", age_label)
    last_run = state.get("last_run_utc")
    h2.metric("Letzter Paper-Run", last_run[:16].replace("T", " ") if last_run else "Noch keiner", state.get("last_signal_action") or "—")

    w_t = float(state.get("last_target_weight") or 0.0)
    w_label = "Long (100%)" if w_t >= 0.99 else (f"Teil-Long ({w_t*100:.0f}%)" if w_t > 0.01 else "Flat / Cash (0%)")
    h3.metric("Zielgewicht w_t", w_label, f"Aktuell: {state['current_weight']*100:.1f}%")

    live_spread = state.get("last_spread_bps")
    assumed_1w = COST_SCENARIOS[state["cost_scenario"]].one_way * 10_000.0
    h4.metric(
        "Live Bid/Ask Spread",
        f"{live_spread:.3f} bps" if live_spread is not None else "—",
        f"Annahme 1-Way: {assumed_1w:.1f} bps",
    )
    h5.metric(
        "Kill-Kriterium #7",
        spread_audit["status"],
        f"Ratio: {spread_audit['avg_cost_ratio_vs_assumption']:.2f}×" if spread_audit.get("avg_cost_ratio_vs_assumption") is not None else "Keine Messung",
    )

    # Row 2: 10,000 EUR Paper Portfolio KPIs
    st.markdown("### Virtuelles Paper-Portfolio (10.000 € Startkapital)")
    p1, p2, p3, p4, p5, p6, p7 = st.columns(7)
    p1.metric("Equity (€)", f"{state['equity_eur']:,.2f} €", f"{state['pnl_eur']:+,.2f} €")
    p2.metric("PnL (%)", f"{state['pnl_pct']:+.2f} %")
    p3.metric("Drawdown", f"{state['drawdown_pct']:.2f} %")
    p4.metric("Offene Position", f"{state['btc_qty']:.5f} BTC", f"{state['position_value_eur']:,.2f} €")
    p5.metric("Trades", f"{state['trade_count']}")
    p6.metric("Kum. Fees", f"{state['cumulative_fees_eur']:,.2f} €")

    bt_cagr = None
    active_cid = state["active_candidate"]
    active_cost = state["cost_scenario"]
    if summary and active_cid in summary.get("strategies", {}):
        bt_map = summary["strategies"][active_cid]
        if active_cost in bt_map:
            bt_cagr = bt_map[active_cost]["metrics"].get("cagr_pct")
    if bt_cagr is not None:
        dev_delta = state["pnl_pct"] - bt_cagr
        p7.metric("Paper vs. BT CAGR", f"{dev_delta:+.2f} pp", f"BT F1-3: {bt_cagr:+.1f}%")
    else:
        p7.metric("Paper vs. BT CAGR", "—")

    st.markdown("---")

    # Controls
    st.markdown("### Steuerung (Controls)")
    c_left, c_mid, c_right = st.columns([1.2, 1.2, 1.3])

    with c_left:
        st.markdown("#### Strategie & Kosten")
        cur_idx = PAPER_CANDIDATES.index(state["active_candidate"]) if state["active_candidate"] in PAPER_CANDIDATES else 0
        sel_cand = st.selectbox(
            "Aktiver Paper-Kandidat (eingefroren)",
            options=PAPER_CANDIDATES,
            index=cur_idx,
            format_func=lambda k: STRATEGY_LABELS.get(k, k),
        )
        cur_c_idx = PAPER_COST_SCENARIO_KEYS.index(state["cost_scenario"]) if state["cost_scenario"] in PAPER_COST_SCENARIO_KEYS else 0
        sel_cost = st.selectbox(
            "Kosten-Szenario",
            options=PAPER_COST_SCENARIO_KEYS,
            index=cur_c_idx,
            format_func=lambda k: COST_SCENARIOS[k].label,
        )
        if st.button("Konfiguration übernehmen", use_container_width=True):
            set_active_candidate(sel_cand)
            set_cost_scenario(sel_cost)
            st.success(f"Aktiv: {sel_cand} @ {COST_SCENARIOS[sel_cost].label}")
            st.rerun()

    with c_mid:
        st.markdown("#### Aktionen")
        if st.button("🔄 Daten jetzt aktualisieren", use_container_width=True):
            with st.spinner("Synchronisiere Spot 1D/4H, Perp 1D & Funding 8H..."):
                try:
                    q = sync_all_data(include_4h=True)
                    st.success(
                        f"Sync OK: {q['track_a']['rows']} 1D-Bars (Qualität OK: {q['all_checks_passed']})"
                    )
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Daten-Sync fehlgeschlagen: {exc}")

        if st.button("▶️ Paper-Cycle jetzt (Dry-Run) ausführen", use_container_width=True):
            with st.spinner("Hole Live-Spread & berechne kausales Signal..."):
                try:
                    res = run_paper_cycle(dry_run=True)
                    st.success(
                        f"Dry-Run: **{res['action']}** | w_t={res['target_weight']:.2f} | "
                        f"Spread={res['live_spread_bps']} bps | {res['reason']}"
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Paper-Cycle fehlgeschlagen: {exc}")

        if st.button("🧪 Alle Tests (pytest) ausführen", use_container_width=True):
            with st.spinner("Führe pytest tests/ aus..."):
                tres = run_pytest_suite()
                if tres["passed"]:
                    st.success(f"pytest GRÜN: {tres['summary_line']}")
                else:
                    st.error(f"pytest FEHLGESCHLAGEN: {tres['summary_line']}")

    with c_right:
        st.markdown("#### Sicherheit: Pause & Kill-Switch")
        if state["paused"] == 0:
            if st.button("⏸️ Pause aktivieren", use_container_width=True):
                set_paused(True, reason="UI Pause")
                st.warning("Paper-Trading pausiert — Positionen bleiben unverändert.")
                st.rerun()
        else:
            if st.button("▶️ Resume (Fortsetzen)", use_container_width=True, type="primary"):
                set_paused(False, reason="UI Resume")
                st.success("Paper-Trading fortgesetzt.")
                st.rerun()

        if state["kill_switch"] == 0:
            ks_reason = st.text_input("Grund (optional)", value="Manueller Not-Aus", key="ks_reason_input")
            if st.button("🛑 KILL-SWITCH AKTIVIEREN (Flat erzwingen)", use_container_width=True, type="primary"):
                res_ks = activate_kill_switch(reason=ks_reason)
                st.error("Kill-Switch AKTIVIERT! Neue Trades gesperrt & Position auf Cash gesetzt.")
                if res_ks.get("flattened_trade"):
                    st.write(f"Geschlossen: {res_ks['flattened_trade']}")
                st.rerun()
        else:
            st.error("Kill-Switch ist AKTIV. Neue Käufe werden strikt blockiert.")
            unlock_txt = st.text_input("Zum Entsperren eingeben: RESET KILL SWITCH", key="ks_unlock_txt")
            if st.button("Kill-Switch zurücksetzen", use_container_width=True):
                try:
                    reset_kill_switch(unlock_txt)
                    st.success("Kill-Switch zurückgesetzt.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    # Last pytest status preview
    last_pytest = load_last_pytest()
    if last_pytest:
        with st.expander(f"Letztes pytest-Ergebnis ({last_pytest['timestamp_utc'][:19]} UTC): {last_pytest['summary_line']}"):
            st.code(last_pytest["output"], language="text")
