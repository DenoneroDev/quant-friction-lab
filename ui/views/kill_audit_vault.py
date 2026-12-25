"""Tab 5: Kill-Kriterien-Board (7 Criteria) & Fold-4 Holdout Vault."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.audit import evaluate_kill_criteria
from src.config import (
    FOLD4_DAILY_PATH,
    FOLD4_TRADES_PATH,
    HOLDOUT_CONFIRMATION_PHRASE,
    PAPER_CANDIDATES,
    STRATEGY_LABELS,
)
from src.paper_engine import get_paper_spread_audit
from src.pipeline import load_dev_reports, run_fold4_holdout_evaluation
from src.validation import HoldoutAlreadyExecutedError, HoldoutLockedError, HoldoutVault


def _color_status(val: str) -> str:
    if val == "PASS":
        return "background-color: rgba(34,197,94,0.22); color: #86efac; font-weight: 700;"
    if val == "KILL":
        return "background-color: rgba(239,68,68,0.24); color: #fca5a5; font-weight: 700;"
    if val == "PENDING":
        return "background-color: rgba(250,204,21,0.20); color: #fde047; font-weight: 700;"
    return "color: #94a3b8;"


def render_kill_audit_vault() -> None:
    st.markdown("## 🚦 Kill-Kriterien-Board & Fold-4-Holdout-Tresor")
    reports = load_dev_reports()
    summary = reports.get("summary")
    spread_audit = get_paper_spread_audit()

    if not summary:
        st.warning("Noch keine Folds 1–3 Artefakte unter `data/reports/`.")
        return

    # Recompute live Kill #7 status merged with persisted Folds 1–3 audit
    b0_30 = summary["strategies"]["B0"]["A_30"]["metrics"]
    best_rule_id = summary["best_rule_benchmark"]
    rule_30 = summary["strategies"][best_rule_id]["A_30"]["metrics"]
    rule_60 = summary["strategies"][best_rule_id]["B_60"]["metrics"]
    rule_reg_30 = summary["strategies"][best_rule_id]["A_30"]["regime_metrics"]
    lookahead_ok = bool(summary["lookahead_audit"]["passed"])

    # Overview matrix across all strategies
    st.markdown("### Gesamt-Ampel über alle Strategien (Folds 1–3 + Live-Spread #7)")
    overview_rows = []
    live_audits = {}
    for sid in summary["strategy_order"]:
        m30 = summary["strategies"][sid]["A_30"]["metrics"]
        m60 = summary["strategies"][sid]["B_60"]["metrics"]
        c_reg = summary["strategies"][sid]["A_30"]["regime_metrics"]
        wins = sum(1 for y in ("2022", "2023", "2024") if float(c_reg.get(y, {}).get("sharpe", -999)) > float(rule_reg_30.get(y, {}).get("sharpe", 999)))
        res = evaluate_kill_criteria(
            candidate_id=sid,
            metrics_30=m30,
            metrics_60=m60,
            b0_metrics_30=b0_30,
            rule_metrics_30=rule_30,
            rule_metrics_60=rule_60,
            is_ml=sid.startswith("ML-"),
            fold_sharpe_wins_vs_best_rule=wins if sid.startswith("ML-") else None,
            lookahead_passed=lookahead_ok,
            paper_spread_audit=spread_audit,
        )
        live_audits[sid] = res
        row = {"Strategie": sid, "Gesamt": res["overall_status"]}
        for c in res["criteria"]:
            row[f"#{c['id']}"] = c["status"]
        overview_rows.append(row)

    ov_df = pd.DataFrame(overview_rows)
    st.dataframe(ov_df.style.map(_color_status, subset=["Gesamt", "#1", "#2", "#3", "#4", "#5", "#6", "#7"]), use_container_width=True, hide_index=True)

    # Detailed breakdown for selected candidate
    sel_sid = st.selectbox("Detail-Audit anzeigen für:", options=summary["strategy_order"], index=summary["strategy_order"].index("ML-LogReg-A") if "ML-LogReg-A" in summary["strategy_order"] else 0)
    det = live_audits[sel_sid]
    det_df = pd.DataFrame(
        [
            {
                "#": c["id"],
                "Kriterium": c["name"],
                "Ampel": c["status"],
                "Ist-Wert": c["actual"],
                "Schwellenwert": c["threshold"],
                "Hinweis": c["detail"],
            }
            for c in det["criteria"]
        ]
    )
    st.dataframe(det_df.style.map(_color_status, subset=["Ampel"]), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Fold-4 Holdout Vault
    st.markdown("### 🔐 Fold-4-Holdout-Tresor (`2025-01-01` – heute)")
    vault = HoldoutVault()
    v_status = vault.get_status()

    if v_status["locked"]:
        st.success(f"**Status: `{v_status['status_label']}`** — Fold 4 wurde noch **0×** ausgewertet.")
        st.warning(
            "⚠️ **Wissenschaftliche Warnung:** Der Fold-4-Holdout (`2025-01-01` – heute) darf genau **EINMAL** "
            "für **genau einen eingefrorenen Kandidaten** ausgeführt werden. Danach sind keinerlei Parameter- oder Feature-Änderungen mehr zulässig!"
        )
        freeze_cid = st.selectbox(
            "Kandidat zum Einfrieren wählen",
            options=PAPER_CANDIDATES,
            index=PAPER_CANDIDATES.index("ML-LogReg-A") if "ML-LogReg-A" in PAPER_CANDIDATES else 0,
            format_func=lambda k: STRATEGY_LABELS.get(k, k),
        )
        confirm_text = st.text_input(
            f"Zum Entsperren exakt eingeben: `{HOLDOUT_CONFIRMATION_PHRASE}`",
            key="fold4_confirm_phrase",
        )
        if st.button("🔓 Final Holdout 1x ausführen (UNWIDERRUFLICH)", type="primary"):
            try:
                res = run_fold4_holdout_evaluation(
                    candidate_id=freeze_cid,
                    confirmation_phrase=confirm_text,
                    confirmed_by="dashboard_user",
                    vault=vault,
                )
                st.success(f"Fold 4 einmalig ausgewertet für `{freeze_cid}`!")
                st.json(res)
                st.rerun()
            except (HoldoutLockedError, HoldoutAlreadyExecutedError) as exc:
                st.error(str(exc))
    else:
        st.error(
            f"**Status: `{v_status['status_label']}`** — Bereits ausgewertet für **`{v_status['frozen_candidate']}`** "
            f"am `{v_status['executed_at_utc']}`. Weitere Ausführungen sind technisch gesperrt!"
        )
        if v_status.get("result"):
            res = v_status["result"]
            st.markdown("#### Eingefrorenes Fold-4-Ergebnis (Kandidat vs. B0)")
            comp_rows = []
            for ck in ("A_30", "B_60", "B_90", "B_120"):
                cm = res["candidate"].get(ck, {})
                bm = res["b0"].get(ck, {})
                comp_rows.append(
                    {
                        "Kosten": ck,
                        f"{res['candidate_id']} CAGR %": cm.get("cagr_pct"),
                        f"{res['candidate_id']} Sharpe": cm.get("sharpe"),
                        f"{res['candidate_id']} MaxDD %": cm.get("max_drawdown_pct"),
                        "B0 CAGR %": bm.get("cagr_pct"),
                        "B0 Sharpe": bm.get("sharpe"),
                        "B0 MaxDD %": bm.get("max_drawdown_pct"),
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            if FOLD4_DAILY_PATH.exists():
                f4_daily = pd.read_parquet(FOLD4_DAILY_PATH)
                fig_f4 = go.Figure()
                fig_f4.add_trace(go.Scatter(x=f4_daily["exec_open_time_utc"], y=f4_daily["equity_eur"], name=f"{res['candidate_id']} (30 bps)", line=dict(color="#22c55e", width=2)))
                fig_f4.add_trace(go.Scatter(x=f4_daily["exec_open_time_utc"], y=f4_daily["equity_eur_60"], name=f"{res['candidate_id']} (60 bps)", line=dict(color="#f59e0b", width=1.6, dash="dash")))
                fig_f4.add_trace(go.Scatter(x=f4_daily["exec_open_time_utc"], y=f4_daily["b0_equity_30"], name="B0 Buy & Hold (30 bps)", line=dict(color="#94a3b8", width=1.5)))
                fig_f4.update_layout(
                    title=f"Fold-4 Equity-Kurve ({res['candidate_id']} vs. B0, 10.000 € Start)",
                    template="plotly_dark",
                    yaxis_title="Equity (€)",
                    height=340,
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
                )
                st.plotly_chart(fig_f4, use_container_width=True)

            if FOLD4_TRADES_PATH.exists():
                f4_trades = pd.read_parquet(FOLD4_TRADES_PATH)
                if not f4_trades.empty:
                    ck_sel = st.radio("Fold-4 Trades Kostenstufe", ["A_30", "B_60"], horizontal=True, key="f4_trade_ck")
                    st.dataframe(f4_trades[f4_trades["cost_key"] == ck_sel], use_container_width=True, hide_index=True)

    with st.expander(f"Unveränderliches Holdout-Zugriffslog (`data/audit/holdout_access.jsonl`, {v_status['access_count']} Einträge)"):
        if v_status["access_history"]:
            st.dataframe(pd.DataFrame(v_status["access_history"]), use_container_width=True, hide_index=True)
        else:
            st.write("Noch keine Zugriffsversuche protokolliert (Tresor unberührt).")
