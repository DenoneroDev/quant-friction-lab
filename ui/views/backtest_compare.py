"""Tab 3: Backtest- & Strategie-Vergleich (Folds 1–3, 2022–2024)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import COST_SCENARIO_ORDER, COST_SCENARIOS, STRATEGY_LABELS
from src.pipeline import load_dev_reports


def render_backtest_compare() -> None:
    st.markdown("## 📊 Backtest- & Strategie-Vergleich (Folds 1–3: 2022–2024)")
    reports = load_dev_reports()
    summary = reports.get("summary")
    eq_all = reports.get("equity_curves")
    sens = reports.get("sensitivity") or {}

    if not summary:
        st.warning("Noch keine Folds 1–3 Artefakte unter `data/reports/`. Führe `python -m src.pipeline` aus.")
        return

    st.caption(
        f"Evaluationsfenster: **{summary['eval_window']['start']} bis {summary['eval_window']['end_exclusive']}** (exkl.) · "
        f"Fold 4 (2025+) strikt ausgeschlossen · Beste Regel-Referenz (Kill #4): **`{summary['best_rule_benchmark']}`**"
    )

    c1, c2, c3 = st.columns([1.4, 2.2, 1.0])
    cost_key = c1.selectbox(
        "Kosten-Szenario",
        options=COST_SCENARIO_ORDER,
        index=0,
        format_func=lambda k: COST_SCENARIOS[k].label,
    )
    strat_order = summary["strategy_order"]
    default_sel = [s for s in ["B0", "R1", "R2", "ML-LogReg-A", "ML-LightGBM-A", "ML-LogReg-B", "ML-LightGBM-B"] if s in strat_order]
    selected = c2.multiselect(
        "Strategien anzeigen",
        options=strat_order,
        default=default_sel,
        format_func=lambda k: STRATEGY_LABELS.get(k, k),
    )
    scale_mode = c3.radio("Equity-Skala", ["Linear", "Log"], horizontal=True)

    # Side-by-side comparison table
    rows = []
    for sid in strat_order:
        m = summary["strategies"][sid][cost_key]["metrics"]
        ka = summary["kill_audit"][sid]
        rows.append(
            {
                "Strategie": sid,
                "CAGR %": m["cagr_pct"],
                "Vol %": m["ann_vol_pct"],
                "Sharpe": m["sharpe"],
                "Sortino": m["sortino"],
                "MaxDD %": m["max_drawdown_pct"],
                "Calmar": m["calmar"],
                "Trades": m["n_completed_trades"],
                "Exp €/Trade": m["net_expectancy_eur"],
                "PF": m["profit_factor"],
                "Fee-Drag % p.a.": m["fee_drag_pct_pa"],
                "Time-in-Mkt %": m["time_in_market_pct"],
                "Kill-Audit": ka["overall_status"],
            }
        )
    st.markdown(f"### Side-by-Side Kennzahlen ({COST_SCENARIOS[cost_key].label})")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Ablation Table: Dataset A vs Dataset B
    st.markdown("### Ablations-Test: Dataset A (Spot-only) vs. Dataset B (+ Derivate)")
    st.dataframe(pd.DataFrame(summary["ablation_a_vs_b"]), use_container_width=True, hide_index=True)

    # Interactive Equity Curve + Underwater Drawdown + Exposure
    if eq_all is not None and not eq_all.empty and selected:
        sub_eq = eq_all[(eq_all["cost_key"] == cost_key) & (eq_all["strategy_id"].isin(selected))].copy()

        fig_eq = go.Figure()
        fig_dd = go.Figure()
        fig_exp = go.Figure()
        for sid in selected:
            s_df = sub_eq[sub_eq["strategy_id"] == sid]
            if s_df.empty:
                continue
            fig_eq.add_trace(go.Scatter(x=s_df["exec_open_time_utc"], y=s_df["equity_eur"], name=sid, mode="lines"))
            fig_dd.add_trace(go.Scatter(x=s_df["exec_open_time_utc"], y=s_df["drawdown"] * 100.0, name=sid, mode="lines", fill="tozeroy" if sid == "B0" else None))
            fig_exp.add_trace(go.Scatter(x=s_df["exec_open_time_utc"], y=s_df["executed_weight"] * 100.0, name=sid, mode="lines", line=dict(shape="hv")))

        fig_eq.update_layout(
            title=f"Equity-Kurve (10.000 € Start, {COST_SCENARIOS[cost_key].roundtrip_bps:.0f} bps RT)",
            template="plotly_dark",
            yaxis_type="log" if scale_mode == "Log" else "linear",
            yaxis_title="Equity (€)",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        )
        fig_dd.update_layout(
            title="Underwater Drawdown (%)",
            template="plotly_dark",
            yaxis_title="Drawdown (%)",
            height=260,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        )
        fig_exp.update_layout(
            title="Exposure / Positionsgewicht w_t (%)",
            template="plotly_dark",
            yaxis_title="Gewicht (%)",
            yaxis_range=[-5, 105],
            height=240,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        )
        st.plotly_chart(fig_eq, use_container_width=True)
        col_a, col_b = st.columns(2)
        col_a.plotly_chart(fig_dd, use_container_width=True)
        col_b.plotly_chart(fig_exp, use_container_width=True)

    # Monthly Heatmap & Annual Regime Table
    st.markdown("### Regime-Breakdown & Monats-Heatmap (2022 Crash · 2023 Chop · 2024 Bull)")
    hm_strat = st.selectbox("Strategie für Heatmap & Jahresdetails", options=strat_order, index=strat_order.index("ML-LogReg-A") if "ML-LogReg-A" in strat_order else 0)
    reg = summary["strategies"][hm_strat][cost_key]["regime_metrics"]
    reg_rows = [{"Jahr": y, "CAGR %": d["cagr_pct"], "Sharpe": d["sharpe"], "Sortino": d["sortino"], "MaxDD %": d["max_drawdown_pct"], "Trades": d["n_completed_trades"], "Time-in-Mkt %": d["time_in_market_pct"]} for y, d in reg.items()]
    c_reg, c_hm = st.columns([1.1, 1.5])
    c_reg.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)

    monthly = summary["strategies"][hm_strat][cost_key]["monthly_returns"]
    if monthly:
        mdf = pd.DataFrame(monthly)
        piv = mdf.pivot(index="year", columns="month", values="return_pct").reindex(columns=list(range(1, 13)))
        piv.columns = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
        fig_hm = px.imshow(
            piv,
            text_auto=".1f",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0.0,
            aspect="auto",
            title=f"Monatsrenditen % — {hm_strat} ({COST_SCENARIOS[cost_key].roundtrip_bps:.0f} bps RT)",
        )
        fig_hm.update_layout(template="plotly_dark", height=250)
        c_hm.plotly_chart(fig_hm, use_container_width=True)

    # Complete Cost Stress-Test Matrix (30–120 bps RT)
    st.markdown("### Kosten-Stresstest-Matrix (30 / 45 / 60 / 90 / 120 bps RT)")
    stress_rows = []
    chart_records = []
    for sid in strat_order:
        if sid == "B1":
            continue
        r = {"Strategie": sid}
        for ck in COST_SCENARIO_ORDER:
            bps = int(COST_SCENARIOS[ck].roundtrip_bps)
            m = summary["strategies"][sid][ck]["metrics"]
            r[f"Sharpe {bps}bp"] = m["sharpe"]
            r[f"CAGR {bps}bp %"] = m["cagr_pct"]
            chart_records.append({"Strategie": sid, "RT_bps": bps, "Sharpe": m["sharpe"], "CAGR_pct": m["cagr_pct"]})
        stress_rows.append(r)
    st.dataframe(pd.DataFrame(stress_rows), use_container_width=True, hide_index=True)

    cdf = pd.DataFrame(chart_records)
    sc1, sc2 = st.columns(2)
    f_sh = px.line(cdf, x="RT_bps", y="Sharpe", color="Strategie", markers=True, title="OOS Sharpe über Roundtrip-Kosten (bps)")
    f_sh.add_hline(y=0, line_dash="dash", line_color="red")
    f_sh.add_vline(x=60, line_dash="dot", line_color="yellow", annotation_text="Kill-Hürde 60 bps")
    f_sh.update_layout(template="plotly_dark", height=320)
    sc1.plotly_chart(f_sh, use_container_width=True)

    f_cg = px.line(cdf, x="RT_bps", y="CAGR_pct", color="Strategie", markers=True, title="OOS CAGR % über Roundtrip-Kosten (bps)")
    f_cg.add_hline(y=0, line_dash="dash", line_color="red")
    f_cg.add_vline(x=60, line_dash="dot", line_color="yellow", annotation_text="Kill-Hürde 60 bps")
    f_cg.update_layout(template="plotly_dark", height=320)
    sc2.plotly_chart(f_cg, use_container_width=True)

    # Sensitivity Check (±20% plateau)
    if sens:
        st.markdown("### Sensitivitäts-Check (±20 % Parameter-Plateau)")
        cols = st.columns(2)
        for i, (_key, block) in enumerate(sens.items()):
            sdf = pd.DataFrame(block["rows"])
            fig_s = go.Figure()
            fig_s.add_trace(go.Bar(x=sdf["param_value"].astype(str), y=sdf["sharpe_30"], name="Sharpe 30 bps", marker_color="#38bdf8"))
            fig_s.add_trace(go.Bar(x=sdf["param_value"].astype(str), y=sdf["sharpe_60"], name="Sharpe 60 bps", marker_color="#f59e0b"))
            fig_s.update_layout(
                title=block["label"],
                barmode="group",
                template="plotly_dark",
                height=290,
                xaxis_title=block["param_name"],
                yaxis_title="OOS Sharpe",
            )
            cols[i % 2].plotly_chart(fig_s, use_container_width=True)
