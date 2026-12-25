"""Tab 4: ML-Diagnose & Erklärbarkeit (Probabilities, Calibration, Per-Fold Attribution, Purge Timeline)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pipeline import load_dev_reports


def render_ml_diagnostics() -> None:
    st.markdown("## 🧠 ML-Diagnose & Erklärbarkeit (Walk-Forward Folds 1–3)")
    reports = load_dev_reports()
    diag = reports.get("ml_diagnostics")
    preds_all = reports.get("ml_predictions")

    if not diag or preds_all is None or preds_all.empty:
        st.warning("Noch keine ML-Diagnose-Artefakte vorhanden. Führe `python -m src.pipeline` aus.")
        return

    model_ids = list(diag["models"].keys())
    selected_model = st.selectbox("ML-Modell auswählen", options=model_ids, index=0)
    m_info = diag["models"][selected_model]
    p_df = preds_all[preds_all["model_id"] == selected_model].copy()
    p_df["decision_time_utc"] = pd.to_datetime(p_df["decision_time_utc"], utc=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Modell-Typ", m_info["model_type"].upper())
    k2.metric("Dataset", f"Track {m_info['dataset']}")
    k3.metric("Brier-Score (R1=1)", f"{m_info['combined_brier_r1']:.4f}" if m_info["combined_brier_r1"] is not None else "—")
    k4.metric("Schwelle τ", f"{m_info['tau']:.2f}")

    # 1. Probabilities p_t over time + tau line + forward outcome markers
    fig_p = go.Figure()
    r1_mask = p_df["r1_signal"] > 0.5
    fig_p.add_trace(
        go.Scatter(
            x=p_df["decision_time_utc"],
            y=p_df["p_pred"],
            mode="lines",
            name="p_t (geschätzt)",
            line=dict(color="#38bdf8", width=1.6),
        )
    )
    pos = p_df[r1_mask & (p_df["y_true"] == 1.0)]
    neg = p_df[r1_mask & (p_df["y_true"] == 0.0)]
    fig_p.add_trace(go.Scatter(x=pos["decision_time_utc"], y=pos["p_pred"], mode="markers", name="R1=1 & y_t=1 (Erfolg)", marker=dict(color="#22c55e", size=6, opacity=0.7)))
    fig_p.add_trace(go.Scatter(x=neg["decision_time_utc"], y=neg["p_pred"], mode="markers", name="R1=1 & y_t=0 (Fehlschlag)", marker=dict(color="#ef4444", size=6, opacity=0.7)))
    fig_p.add_hline(y=m_info["tau"], line_dash="dash", line_color="#facc15", annotation_text=f"τ = {m_info['tau']:.2f}")
    fig_p.update_layout(
        title=f"Meta-Labeling Wahrscheinlichkeiten p_t & Forward-Outcomes y_t ({selected_model})",
        template="plotly_dark",
        yaxis_title="Wahrscheinlichkeit p_t",
        yaxis_range=[0, 1],
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    st.plotly_chart(fig_p, use_container_width=True)

    # 2. Calibration plot + Feature attribution per Fold
    col_cal, col_attr = st.columns([1.0, 1.35])

    with col_cal:
        st.markdown("### Kalibrierung (Reliability Curve, R1=1)")
        cal = m_info.get("calibration_r1") or []
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfekt kalibriert", line=dict(dash="dash", color="#94a3b8")))
        if cal:
            cdf = pd.DataFrame(cal)
            fig_cal.add_trace(
                go.Scatter(
                    x=cdf["mean_pred"],
                    y=cdf["empirical_rate"],
                    mode="lines+markers",
                    name=f"{selected_model} (Brier={m_info['combined_brier_r1']})",
                    text=[f"n={c}" for c in cdf["count"]],
                    marker=dict(size=10, color="#38bdf8"),
                )
            )
            st.plotly_chart(fig_cal.update_layout(template="plotly_dark", xaxis_title="Ø Vorhergesagte p_t", yaxis_title="Tatsächliche Trefferquote", height=360), use_container_width=True)
            st.dataframe(cdf, use_container_width=True, hide_index=True)
        else:
            st.info("Keine Kalibrierungs-Bins verfügbar.")

    with col_attr:
        title_attr = "Signierte L2-LogReg-Koeffizienten pro Fold" if m_info["model_type"] == "logreg" else "Normierte LightGBM Gain-Importance pro Fold"
        st.markdown(f"### {title_attr}")
        fig_attr = go.Figure()
        for f in m_info["folds"]:
            attr = f.get("feature_attribution", {})
            fig_attr.add_trace(
                go.Bar(
                    name=f"{f['name']} ({f['regime'][:4]})",
                    x=list(attr.keys()),
                    y=list(attr.values()),
                )
            )
        fig_attr.update_layout(
            barmode="group",
            template="plotly_dark",
            height=380,
            yaxis_title="Koeffizient (std.)" if m_info["model_type"] == "logreg" else "Rel. Gain-Importance",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        )
        st.plotly_chart(fig_attr, use_container_width=True)

        # Per-fold stats table
        f_rows = [
            {
                "Fold": f["name"],
                "Regime": f["regime"],
                "Train (R1=1)": f["train_samples"],
                "Pos-Rate Train": f["train_pos_rate"],
                "OOS R1-Tage": f.get("oos_r1_days"),
                "OOS Aktiv": f.get("oos_active_days"),
                "Brier (R1=1)": f.get("brier_r1"),
            }
            for f in m_info["folds"]
        ]
        st.dataframe(pd.DataFrame(f_rows), use_container_width=True, hide_index=True)

    # 3. Walk-Forward Folds Timeline incl. 15-day Purge/Embargo zones
    st.markdown("### Walk-Forward-Folds & 15-Tage-Purge/Embargo-Sperrzonen")
    timeline = diag.get("folds_timeline", [])
    fig_tl = go.Figure()
    for row in timeline:
        y_lbl = row["name"]
        train_start = row["train_start_a"] if m_info["dataset"] == "A" else row["train_start_b"]
        purge_start = row["purge_start"]
        oos_start = row["oos_start"]
        oos_end = row["oos_end"] or "2026-12-25"

        # Duration in milliseconds via numeric date deltas
        d_tr = (pd.Timestamp(purge_start) - pd.Timestamp(train_start)).days
        d_pu = (pd.Timestamp(oos_start) - pd.Timestamp(purge_start)).days
        d_oo = (pd.Timestamp(oos_end) - pd.Timestamp(oos_start)).days

        fig_tl.add_trace(go.Bar(name="Train" if row["fold_id"] == 1 else "", showlegend=row["fold_id"] == 1, y=[y_lbl], x=[d_tr], base=[pd.Timestamp(train_start).timestamp() * 1000], orientation="h", marker_color="#3b82f6"))
        fig_tl.add_trace(go.Bar(name="Purge/Embargo (15d)" if row["fold_id"] == 1 else "", showlegend=row["fold_id"] == 1, y=[y_lbl], x=[d_pu], base=[pd.Timestamp(purge_start).timestamp() * 1000], orientation="h", marker_color="#facc15"))
        fig_tl.add_trace(go.Bar(
            name=("Holdout (GESPERRT)" if row["is_holdout"] else "OOS Test") if row["fold_id"] in (1, 4) else "",
            showlegend=row["fold_id"] in (1, 4),
            y=[y_lbl],
            x=[d_oo],
            base=[pd.Timestamp(oos_start).timestamp() * 1000],
            orientation="h",
            marker_color="#ef4444" if row["is_holdout"] else "#22c55e",
        ))

    # Plotly horizontal bar with epoch ms requires scaling width x in ms!
    fig_tl.data = []
    ms_day = 86_400_000.0
    for row in timeline:
        y_lbl = row["name"]
        train_start = row["train_start_a"] if m_info["dataset"] == "A" else row["train_start_b"]
        purge_start = row["purge_start"]
        oos_start = row["oos_start"]
        oos_end = row["oos_end"] or "2026-12-25"
        t0 = pd.Timestamp(train_start, tz="UTC")
        p0 = pd.Timestamp(purge_start, tz="UTC")
        o0 = pd.Timestamp(oos_start, tz="UTC")
        o1 = pd.Timestamp(oos_end, tz="UTC")

        fig_tl.add_trace(go.Bar(name="Train" if row["fold_id"] == 1 else "", showlegend=row["fold_id"] == 1, y=[y_lbl], x=[(p0 - t0).days * ms_day], base=[t0.timestamp() * 1000], orientation="h", marker_color="#3b82f6", hovertext=f"Train: {train_start} → {purge_start}"))
        fig_tl.add_trace(go.Bar(name="Purge/Embargo (15d)" if row["fold_id"] == 1 else "", showlegend=row["fold_id"] == 1, y=[y_lbl], x=[(o0 - p0).days * ms_day], base=[p0.timestamp() * 1000], orientation="h", marker_color="#facc15", hovertext=f"Purge 15d: {purge_start} → {oos_start}"))
        fig_tl.add_trace(go.Bar(
            name=("Fold 4 Holdout" if row["is_holdout"] else "OOS Test") if row["fold_id"] in (1, 4) else "",
            showlegend=row["fold_id"] in (1, 4),
            y=[y_lbl],
            x=[(o1 - o0).days * ms_day],
            base=[o0.timestamp() * 1000],
            orientation="h",
            marker_color="#ef4444" if row["is_holdout"] else "#22c55e",
            hovertext=f"{'HOLDOUT' if row['is_holdout'] else 'OOS'}: {oos_start} → {oos_end}",
        ))

    fig_tl.update_layout(
        barmode="stack",
        template="plotly_dark",
        height=290,
        xaxis_type="date",
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig_tl, use_container_width=True)
