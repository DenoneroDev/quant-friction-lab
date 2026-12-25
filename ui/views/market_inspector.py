"""Tab 2: Markt-, Signal- & Feature-Inspector (Candlestick, 10 Core Features, Promo & Data Quality)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (
    FEATURE_METADATA,
    FEATURES_DATASET_B,
    PROMO_END_UTC,
    PROMO_START_UTC,
    R1_HYSTERESIS,
)
from src.features import compute_features
from src.fetch_data import load_data_quality, load_merged_1d, load_spot_4h
from src.strategies import strategy_r1_regime_trend
from src.validation import HoldoutVault


@st.cache_data(ttl=300)
def _load_market_and_features(interval: str, dev_only: bool) -> pd.DataFrame:
    if interval == "4h":
        df = load_spot_4h(dev_only=dev_only)
    else:
        df = load_merged_1d(dev_only=dev_only)
    feats = compute_features(df)
    r1 = strategy_r1_regime_trend(df)
    out = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    out["r1_weight"] = r1.to_numpy()
    return out


def render_market_inspector() -> None:
    st.markdown("## 📈 Markt-, Signal- & Feature-Inspector")

    vault_status = HoldoutVault().get_status()
    dev_only = vault_status["locked"]
    if dev_only:
        st.info(
            "🔒 **Holdout-Tresor aktiv:** Dieser Inspector zeigt standardmäßig nur Daten bis **`2024-12-31`** "
            "(Folds 1–3 / Research-Historie), damit vor dem einmaligen Fold-4-Abschlusstest kein visuelles Spicken stattfindet."
        )

    c1, c2, c3 = st.columns([1, 2, 2])
    interval = c1.radio("Timeframe", ["1d", "4h"], horizontal=True, format_func=lambda x: "1D (MVP Primär)" if x == "1d" else "4h (Spot-Inspektion)")
    df = _load_market_and_features(interval, dev_only=dev_only)

    min_d = df["decision_time_utc"].min().date()
    max_d = df["decision_time_utc"].max().date()
    default_start = max(min_d, pd.Timestamp("2022-01-01").date())
    date_range = c2.date_input("Zeitraum", value=(default_start, max_d), min_value=min_d, max_value=max_d)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = default_start, max_d

    overlays = c3.multiselect(
        "Preis-Overlays",
        options=["SMA 50 ±1%", "SMA 100 ±1%", "EMA 20", "EMA 50", "EMA 100", "In-Market Shading", "Entry/Exit Marker"],
        default=["SMA 50 ±1%", "In-Market Shading", "Entry/Exit Marker"],
    )

    available_feats = [f for f in FEATURES_DATASET_B if f in df.columns and df[f].notna().any()]
    selected_feats = st.multiselect(
        "Kern-Features als synchronisierte Subplots (max. 4 empfohlen)",
        options=available_feats,
        default=[f for f in ["rv_20", "taker_buy_imbalance_5d", "funding_zscore_30d"] if f in available_feats],
    )

    mask = (df["decision_time_utc"].dt.date >= start_d) & (df["decision_time_utc"].dt.date <= end_d)
    view_df = df.loc[mask].copy().reset_index(drop=True)

    if view_df.empty:
        st.warning("Keine Daten im gewählten Zeitraum.")
        return

    n_sub = len(selected_feats)
    total_rows = 1 + n_sub
    row_heights = [0.50] + [0.50 / max(n_sub, 1)] * n_sub if n_sub > 0 else [1.0]
    titles = [f"BTCUSDT Spot ({interval.upper()})"] + [f"{f} — {FEATURE_METADATA.get(f, {}).get('group', '')}" for f in selected_feats]

    fig = make_subplots(
        rows=total_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=row_heights,
        subplot_titles=titles,
    )

    x = view_df["decision_time_utc"]
    fig.add_trace(
        go.Candlestick(
            x=x,
            open=view_df["open"],
            high=view_df["high"],
            low=view_df["low"],
            close=view_df["close"],
            name="BTCUSDT",
            increasing_line_color="#22c55e",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    if "SMA 50 ±1%" in overlays:
        fig.add_trace(go.Scatter(x=x, y=view_df["sma_50"], name="SMA 50", line=dict(color="#38bdf8", width=1.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=view_df["sma_50"] * (1 + R1_HYSTERESIS), name="SMA50 +1%", line=dict(color="#38bdf8", width=0.8, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=view_df["sma_50"] * (1 - R1_HYSTERESIS), name="SMA50 -1%", line=dict(color="#38bdf8", width=0.8, dash="dot")), row=1, col=1)
    if "SMA 100 ±1%" in overlays:
        fig.add_trace(go.Scatter(x=x, y=view_df["sma_100"], name="SMA 100", line=dict(color="#a78bfa", width=1.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=view_df["sma_100"] * (1 + R1_HYSTERESIS), name="SMA100 +1%", line=dict(color="#a78bfa", width=0.8, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=view_df["sma_100"] * (1 - R1_HYSTERESIS), name="SMA100 -1%", line=dict(color="#a78bfa", width=0.8, dash="dot")), row=1, col=1)
    if "EMA 20" in overlays:
        fig.add_trace(go.Scatter(x=x, y=view_df["ema_20"], name="EMA 20", line=dict(color="#f59e0b", width=1.2)), row=1, col=1)
    if "EMA 50" in overlays:
        fig.add_trace(go.Scatter(x=x, y=view_df["ema_50"], name="EMA 50", line=dict(color="#fb923c", width=1.2)), row=1, col=1)
    if "EMA 100" in overlays:
        fig.add_trace(go.Scatter(x=x, y=view_df["ema_100"], name="EMA 100", line=dict(color="#f43f5e", width=1.2)), row=1, col=1)

    if "In-Market Shading" in overlays:
        w = view_df["r1_weight"].to_numpy()
        in_seg = False
        seg_start = None
        for i in range(len(view_df)):
            if not in_seg and w[i] > 0.5:
                in_seg = True
                seg_start = x.iloc[i]
            elif in_seg and w[i] <= 0.5:
                fig.add_vrect(x0=seg_start, x1=x.iloc[i], fillcolor="rgba(34,197,94,0.10)", line_width=0, layer="below", row=1, col=1)
                in_seg = False
        if in_seg and seg_start is not None:
            fig.add_vrect(x0=seg_start, x1=x.iloc[-1], fillcolor="rgba(34,197,94,0.10)", line_width=0, layer="below", row=1, col=1)

    if "Entry/Exit Marker" in overlays:
        prev_w = view_df["r1_weight"].shift(1).fillna(0.0)
        entries = view_df[(prev_w <= 0.5) & (view_df["r1_weight"] > 0.5)]
        exits = view_df[(prev_w > 0.5) & (view_df["r1_weight"] <= 0.5)]
        fig.add_trace(
            go.Scatter(
                x=entries["decision_time_utc"], y=entries["low"] * 0.97,
                mode="markers", name="R1 Entry",
                marker=dict(symbol="triangle-up", size=11, color="#22c55e"),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=exits["decision_time_utc"], y=exits["high"] * 1.03,
                mode="markers", name="R1 Exit",
                marker=dict(symbol="triangle-down", size=11, color="#ef4444"),
            ),
            row=1, col=1,
        )

    # Feature Subplots + Binance 0%-Fee Promo Highlight
    promo_overlaps = (view_df["decision_time_utc"].max() >= PROMO_START_UTC) and (view_df["decision_time_utc"].min() <= PROMO_END_UTC)
    for idx, feat in enumerate(selected_feats, start=2):
        color = "#38bdf8" if idx % 2 == 0 else "#f59e0b"
        if feat in ("taker_buy_imbalance_5d", "vol_zscore_20d", "funding_zscore_30d"):
            fig.add_trace(go.Bar(x=x, y=view_df[feat], name=feat, marker_color=color, opacity=0.75), row=idx, col=1)
        else:
            fig.add_trace(go.Scatter(x=x, y=view_df[feat], name=feat, line=dict(color=color, width=1.4)), row=idx, col=1)

        if promo_overlaps and feat in ("taker_buy_imbalance_5d", "vol_zscore_20d"):
            fig.add_vrect(
                x0=max(view_df["decision_time_utc"].min(), PROMO_START_UTC),
                x1=min(view_df["decision_time_utc"].max(), PROMO_END_UTC),
                fillcolor="rgba(250, 204, 21, 0.16)",
                line=dict(color="rgba(250, 204, 21, 0.7)", width=1, dash="dash"),
                annotation_text="Binance 0-%-Fee Promo (Jul 2022–Mär 2023)",
                annotation_position="top left",
                row=idx, col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        height=460 + 200 * n_sub,
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Feature dictionary quick reference
    with st.expander("📖 Katalog der 10 Kern-Features & ökonomische Hypothesen"):
        meta_rows = [{"Feature": k, **v} for k, v in FEATURE_METADATA.items()]
        st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)

    # Data Quality & Alignment Proof Box
    st.markdown("### Datenqualität, Coverage & 08:00-UTC-Funding-Alignment-Stichprobe")
    quality = load_data_quality()
    if not quality:
        st.warning("Noch kein Datenqualitäts-Bericht (`data/processed/data_quality.json`) vorhanden.")
        return

    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Qualitäts-Check", "PASS" if quality["all_checks_passed"] else "FAIL")
    q2.metric("ms→µs Übergang (2025)", "OK" if quality.get("ms_us_transition_ok") else "CHECK")
    q3.metric("Duplikate", str(quality["duplicate_decision_times"]))
    q4.metric("Lücken 1D / 4H", f"{quality['gaps_1d_count']} / {quality['gaps_4h_count']}")
    q5.metric("Causal Violations", str(quality["causal_perp_violations"] + quality["causal_funding_violations"]))

    cov_df = pd.DataFrame(
        [
            {"Track": "Track A (Spot 1D)", **quality["track_a"]},
            {"Track": "Track B (Spot + Perp/Funding)", **{k: v for k, v in quality["track_b"].items() if k in ("start_utc", "end_utc", "rows")}},
        ]
    )
    st.dataframe(cov_df, use_container_width=True, hide_index=True)

    proof = quality.get("funding_alignment_proof", {})
    if proof:
        st.caption(proof.get("description", ""))
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("**8h-Funding-Events (Original `available_time_utc`)**")
            st.dataframe(pd.DataFrame(proof.get("funding_events", [])), use_container_width=True, hide_index=True)
        with p_col2:
            st.markdown("**Zugeordnete Daily-Decision-Bars (`merge_asof backward`)**")
            st.dataframe(pd.DataFrame(proof.get("daily_decision_bars", [])), use_container_width=True, hide_index=True)

    if quality.get("gaps_4h_sample"):
        with st.expander(f"Protokollierte Börsen-Lücken / Downtimes (4h: {quality['gaps_4h_count']})"):
            st.dataframe(pd.DataFrame(quality["gaps_4h_sample"]), use_container_width=True, hide_index=True)
