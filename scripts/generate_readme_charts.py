"""Generate reproducible publication-ready PNG charts for README.md.

Reads ONLY real computed artifacts from `data/reports/` (v1) and
`data/v2/reports/` (v2). Holdout data (2025+) is never touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "charts"

# High-contrast light-card palette (crisp in both GitHub light and dark themes)
BG = "#FFFFFF"
TEXT = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
BORDER = "#CBD5E1"

COLORS = {
    "B0a": "#0F766E",       # Teal (Passive Static B&H)
    "B0b": "#2563EB",       # Blue (Passive Vol-Matched B&H + €STR)
    "B1": "#64748B",        # Slate (Cash €STR)
    "M1": "#F59E0B",        # Amber
    "M2": "#DC2626",        # Red
    "M3": "#7C3AED",        # Violet
    "v1-R2": "#EA580C",     # Orange
    "B0": "#334155",        # Charcoal (BTC B&H)
    "R1": "#0EA5E9",        # Sky
    "R2": "#2563EB",        # Blue
    "ML-LogReg-A": "#059669",   # Emerald
    "ML-LogReg-B": "#D97706",   # Amber dark
    "ML-LightGBM-A": "#DC2626", # Red
    "ML-LightGBM-B": "#9333EA", # Purple
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.9,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "legend.frameon": True,
            "legend.facecolor": "#F8FAFC",
            "legend.edgecolor": BORDER,
            "legend.fontsize": 9,
        }
    )


def _de_num(val: float, decimals: int = 1) -> str:
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _eur(val: float) -> str:
    return f"{val:,.0f} €".replace(",", ".")


def _drawdown_pct(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity / peak - 1.0) * 100.0


def _polish_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="-", alpha=0.9)
    ax.set_axisbelow(True)


def _annotate_right_labels(
    ax: plt.Axes,
    items: list[tuple[float, str, str]],
    x_pos: pd.Timestamp,
    min_gap_frac: float = 0.055,
    log_scale: bool = False,
) -> None:
    """Place non-overlapping right-side endpoint labels."""
    if not items:
        return
    ymin, ymax = ax.get_ylim()
    if log_scale:
        to_u = lambda v: np.log10(max(v, 1.0))
        from_u = lambda u: 10.0 ** u
    else:
        to_u = lambda v: v
        from_u = lambda u: u

    u_min, u_max = to_u(ymin), to_u(ymax)
    min_gap = (u_max - u_min) * min_gap_frac

    sorted_items = sorted(items, key=lambda t: t[0])
    placed_u: list[float] = []
    for y_val, label, color in sorted_items:
        u = to_u(y_val)
        if placed_u and u - placed_u[-1] < min_gap:
            u = placed_u[-1] + min_gap
        placed_u.append(u)

    # Pull back down if top overflowed
    if placed_u and placed_u[-1] > u_max - 0.02 * (u_max - u_min):
        shift = placed_u[-1] - (u_max - 0.02 * (u_max - u_min))
        placed_u = [u - shift for u in placed_u]

    for (y_val, label, color), u in zip(sorted_items, placed_u):
        y_text = from_u(u)
        ax.annotate(
            label,
            xy=(x_pos, y_val),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=color,
            annotation_clip=False,
        ) if abs(u - to_u(y_val)) < min_gap * 0.15 else ax.annotate(
            label,
            xy=(x_pos, y_val),
            xytext=(x_pos + pd.Timedelta(days=120), y_text),
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.55),
            annotation_clip=False,
        )


def chart_01_v2_track1(v2_sum: dict, t1: pd.DataFrame) -> Path:
    sub = t1[t1["scenario"] == "A"].copy()
    sub["exec_date"] = pd.to_datetime(sub["exec_date"])
    m_map = v2_sum["track1_us_proxy"]["strategies"]["A"]

    order = [
        ("B0a", "B0a · Passiv 50/50 SPY+GLD", 2.4, "-"),
        ("B0b", "B0b · Vol-Matched B&H + €STR", 2.3, "-"),
        ("M1", "M1 · Aktiv Trend (H=60)", 1.7, "-"),
        ("M2", "M2 · Aktiv Ensemble (20/60/120)", 1.9, "-"),
        ("B1", "B1 · €STR Cash", 1.5, "--"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.2, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.05]}
    )
    fig.subplots_adjust(hspace=0.12, right=0.77, top=0.87, bottom=0.09)

    end_labels = []
    last_date = sub["exec_date"].max()
    for sid, label, lw, ls in order:
        df = sub[sub["strategy_id"] == sid].sort_values("exec_date")
        c = COLORS[sid]
        ax1.plot(df["exec_date"], df["equity_after_tax"], color=c, lw=lw, ls=ls, label=label)
        dd_pre = _drawdown_pct(df["equity_pre"])
        if sid in ("B0a", "B0b", "M1", "M2"):
            ax2.plot(df["exec_date"], dd_pre, color=c, lw=1.6 if sid != "M2" else 1.8, ls=ls, label=sid)
            if sid == "B0b":
                ax2.fill_between(df["exec_date"], dd_pre, 0, color=c, alpha=0.08)

        mm = m_map[sid]["metrics"]
        end_val = float(df["equity_after_tax"].iloc[-1])
        end_labels.append(
            (end_val, f"{sid}: {_eur(end_val)} (+{_de_num(mm['cagr_after_tax_pct'])} %/J)", c)
        )

    ax1.axhline(10000, color="#94A3B8", lw=0.8, ls=":", zorder=1)
    ax1.set_yscale("log")
    ax1.set_ylim(6800, 108000)
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: _eur(x)))
    ax1.set_yticks([10000, 15000, 20000, 30000, 50000, 75000, 100000])
    ax1.set_ylabel("Depotwert nach laufender AT-KESt (Log-Skala)")
    ax1.legend(loc="upper left", ncol=2, frameon=True)
    _polish_ax(ax1)
    _annotate_right_labels(ax1, end_labels, last_date, min_gap_frac=0.075, log_scale=True)

    # Highlight crisis periods lightly
    for start, end, tag in [
        ("2008-01-01", "2009-03-31", "Finanzkrise\n2008"),
        ("2020-02-15", "2020-04-15", "COVID"),
        ("2022-01-01", "2022-12-31", "2022\nZinswende"),
    ]:
        ax1.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#CBD5E1", alpha=0.22, zorder=0)
        ax2.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#CBD5E1", alpha=0.22, zorder=0)
        ax1.text(
            pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2,
            8050,
            tag,
            ha="center",
            va="top",
            fontsize=7.3,
            color="#64748B",
        )

    ax2.set_ylim(-26, 1.5)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_ylabel("Drawdown (vor Steuer)")
    ax2.set_xlabel("Handelsjahr (Track 1: SPY + GLD in EUR, Option 1 Flatex AT, 10.000 € Start)")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _polish_ax(ax2)

    # Right-side MaxDD callout box on ax2
    dd_lines = [
        f"MaxDD vor Steuer (2005–2024):",
        f"  B0b (Passiv + €STR): {_de_num(m_map['B0b']['metrics']['max_drawdown_pct'])} %",
        f"  M1  (Aktiv H=60):    {_de_num(m_map['M1']['metrics']['max_drawdown_pct'])} %",
        f"  M2  (Aktiv Ens.):    {_de_num(m_map['M2']['metrics']['max_drawdown_pct'])} %",
        f"  B0a (Passiv 50/50):  {_de_num(m_map['B0a']['metrics']['max_drawdown_pct'])} %",
    ]
    ax2.text(
        1.02,
        0.5,
        "\n".join(dd_lines),
        transform=ax2.transAxes,
        va="center",
        ha="left",
        fontsize=8.2,
        color=TEXT,
        family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FAFC", edgecolor=BORDER),
    )

    fig.suptitle(
        "20 Jahre Realitätstest (2005–2024): Passiv schlägt aktives Trend-Trading nach Kosten & AT-KESt",
        x=0.04,
        y=0.965,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.922,
        "Szenario A (Flatex AT, 8 € Fix + Spread, 27,5 % KESt gleitender Durchschnittspreis) · M2 zahlt 9.007 € Gebühren (45,3 Orders/Jahr) vs. 107 € bei B0b.",
        fontsize=9.5,
        color=MUTED,
    )
    out = OUT_DIR / "01_v2_20yr_track1_equity_dd.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_02_v2_friction_scaling(v2_sum: dict) -> Path:
    t1m = v2_sum["track1_us_proxy"]["strategies"]["A"]
    t2m = v2_sum["track2_eur"]["strategies"]["A"]
    scaling = v2_sum["capital_and_venue_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.26, top=0.81, bottom=0.17)

    # Left panel: Pre-Tax vs After-Tax CAGR vs Annual Cost Drag (Scenario A)
    items = [
        ("B0a\n(T1 Passiv)", t1m["B0a"]["metrics"]),
        ("B0b\n(T1 Vol-M.)", t1m["B0b"]["metrics"]),
        ("M1\n(T1 H=60)", t1m["M1"]["metrics"]),
        ("M2\n(T1 Ens.)", t1m["M2"]["metrics"]),
        ("M3\n(T2 1/3³)", t2m["M3"]["metrics"]),
    ]
    labels = [it[0] for it in items]
    pre = [it[1]["cagr_pre_pct"] for it in items]
    aft = [it[1]["cagr_after_tax_pct"] for it in items]
    drag = [it[1]["total_cost_drag_pct_pa"] for it in items]
    fix_d = [it[1]["fix_fee_drag_pct_pa"] for it in items]

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax1.bar(x - w, pre, width=w, color="#0EA5E9", label="CAGR vor Steuer (% p.a.)")
    b2 = ax1.bar(x, aft, width=w, color="#0F766E", label="CAGR nach AT-KESt (% p.a.)")
    b3 = ax1.bar(x + w, drag, width=w, color="#DC2626", label="Jährl. Kosten-Drag (% p.a.)")
    ax1.bar(x + w, fix_d, width=w, color="#991B1B", hatch="//", edgecolor="#FFFFFF", lw=0.3, label="davon Fixgebühren-Drag")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.35 or bars is b3:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.22,
                    f"{_de_num(h, 1)}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color=TEXT,
                    fontweight="bold" if bars is b2 else "normal",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 14.3)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_title("Rendite vs. Kosten- & KESt-Erosion (10.000 €, Szenario A)", loc="left", pad=10)
    ax1.legend(loc="upper right", fontsize=8.1)
    _polish_ax(ax1)

    ax1.annotate(
        "M2 (T1): 45,3 Orders/J\n= 9.007 € Gebühren!",
        xy=(3 + w, drag[3]),
        xytext=(2.35, 8.8),
        fontsize=8.0,
        fontweight="bold",
        color="#991B1B",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
    )

    # Right panel: Capital & Venue Scaling (Track 2, 2018-2024, Excess-Sharpe Scenario A)
    caps = ["10000", "25000", "50000"]
    cap_labels = ["10.000 €", "25.000 €", "50.000 €"]
    cx = np.arange(len(caps))

    series = [
        ("option2_ibkr_kraken", "M3", "IBKR + Kraken · M3 (1/3³)", COLORS["M3"], "-", "o"),
        ("option2_ibkr_kraken", "M2", "IBKR + Kraken · M2 (Ens.)", COLORS["B0b"], "--", "s"),
        ("option1_flatex", "M3", "Flatex AT · M3 (1/3³)", COLORS["M1"], "-", "^"),
        ("option1_flatex", "M2", "Flatex AT · M2 (Ens.)", COLORS["M2"], "--", "D"),
    ]
    for venue, st_id, lbl, col, ls, mk in series:
        ys = [scaling[venue][c][st_id]["A"]["excess_sharpe"] for c in caps]
        ax2.plot(cx, ys, color=col, ls=ls, marker=mk, ms=7, lw=2.1, label=lbl)
        ax2.text(cx[-1] + 0.08, ys[-1], _de_num(ys[-1], 2), va="center", fontsize=8.0, color=col, fontweight="bold")

    b0b_sh = t2m["B0b"]["metrics"]["excess_sharpe"]
    ax2.axhline(b0b_sh, color=COLORS["B0a"], lw=2.0, ls=":", zorder=1)
    ax2.text(
        0.02,
        b0b_sh + 0.028,
        f"Passiv B0b Benchmark (Excess-Sharpe = {_de_num(b0b_sh, 3)})",
        fontsize=8.3,
        fontweight="bold",
        color=COLORS["B0a"],
    )

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cap_labels, fontsize=9.3)
    ax2.set_xlim(-0.25, 2.38)
    ax2.set_ylim(0.10, 1.15)
    ax2.set_ylabel("Excess-Sharpe ggü. €STR (Szenario A)")
    ax2.set_title("Broker- & Kapital-Skalierung (Track 2, 2018–2024)", loc="left", pad=10)
    ax2.legend(loc="lower right", fontsize=8.0)
    _polish_ax(ax2)

    fig.suptitle(
        "Warum aktive Retail-Strategien ausbluten: Fixgebühren, Steuern & fehlender Vorteil selbst bei 50.000 €",
        x=0.04,
        y=0.955,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.90,
        "Selbst bei 50.000 € auf IBKR + Kraken Pro (ohne E1kv-Steueraufwand einzurechnen) erreicht kein aktives Modell den passiven B0b-Sharpe von 0,999.",
        fontsize=9.3,
        color=MUTED,
    )
    out = OUT_DIR / "02_v2_friction_tax_scaling.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_03_v1_btc(v1_sum: dict, eq1: pd.DataFrame) -> Path:
    sub = eq1[eq1["cost_key"] == "A_30"].copy()
    sub["dt"] = pd.to_datetime(sub["exec_open_time_utc"])
    if sub["dt"].dt.tz is not None:
        sub["dt"] = sub["dt"].dt.tz_convert(None)

    order = [
        ("B0", "B0 · BTC Buy & Hold", 2.0, "--"),
        ("R1", "R1 · Trend SMA50", 1.7, "-"),
        ("R2", "R2 · Vol-Target 30%", 2.0, "-"),
        ("ML-LogReg-A", "ML-LogReg-A (Spot-only)", 2.4, "-"),
        ("ML-LogReg-B", "ML-LogReg-B (+Derivate)", 1.7, "-"),
        ("ML-LightGBM-A", "ML-LightGBM-A (Spot-only)", 1.8, "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.2, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.05]}
    )
    fig.subplots_adjust(hspace=0.12, right=0.77, top=0.87, bottom=0.09)

    promo_start = pd.Timestamp("2022-07-08")
    promo_end = pd.Timestamp("2023-03-22")
    ax1.axvspan(promo_start, promo_end, color="#FEF3C7", alpha=0.55, zorder=0)
    ax2.axvspan(promo_start, promo_end, color="#FEF3C7", alpha=0.55, zorder=0)
    ax1.text(
        promo_start + (promo_end - promo_start) / 2,
        20800,
        "Binance 0-%-Fee-Promo\n(Volumen verzerrt!)",
        ha="center",
        va="top",
        fontsize=7.6,
        color="#92400E",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#FCD34D", alpha=0.9),
    )

    last_dt = sub["dt"].max()
    end_labels = []
    for sid, lbl, lw, ls in order:
        df = sub[sub["strategy_id"] == sid].sort_values("dt")
        c = COLORS[sid]
        ax1.plot(df["dt"], df["equity_eur"], color=c, lw=lw, ls=ls, label=lbl)
        if sid in ("B0", "R2", "ML-LogReg-A", "ML-LightGBM-A"):
            ax2.plot(df["dt"], df["drawdown"] * 100.0, color=c, lw=1.7 if sid != "B0" else 1.5, ls=ls)
            if sid == "B0":
                ax2.fill_between(df["dt"], df["drawdown"] * 100.0, 0, color=c, alpha=0.08)
        m = v1_sum["strategies"][sid]["A_30"]["metrics"]
        end_labels.append((float(df["equity_eur"].iloc[-1]), f"{sid}: {_eur(m['final_equity_eur'])} (Sh {_de_num(m['sharpe'], 2)})", c))

    ax1.axhline(10000, color="#94A3B8", lw=0.8, ls=":", zorder=1)
    ax1.set_ylim(2800, 29000)
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: _eur(x)))
    ax1.set_ylabel("Portfolio-Wert (10.000 € Start, vor Steuer)")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.4)
    _polish_ax(ax1)
    _annotate_right_labels(ax1, end_labels, last_dt, min_gap_frac=0.072, log_scale=False)

    ax2.set_ylim(-74, 2)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Out-of-Sample Folds 1–3 (2022–2024) · Fold 4 (2025+) bleibt gesperrt")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _polish_ax(ax2)

    dd_box = [
        "Max Drawdown (30 bps RT):",
        f"  ML-LogReg-A:   {_de_num(v1_sum['strategies']['ML-LogReg-A']['A_30']['metrics']['max_drawdown_pct'])} %",
        f"  R2 (Vol-Tgt):  {_de_num(v1_sum['strategies']['R2']['A_30']['metrics']['max_drawdown_pct'])} %",
        f"  LightGBM-A:    {_de_num(v1_sum['strategies']['ML-LightGBM-A']['A_30']['metrics']['max_drawdown_pct'])} %",
        f"  B0 (BTC B&H):  {_de_num(v1_sum['strategies']['B0']['A_30']['metrics']['max_drawdown_pct'])} %",
    ]
    ax2.text(
        1.02,
        0.5,
        "\n".join(dd_box),
        transform=ax2.transAxes,
        va="center",
        ha="left",
        fontsize=8.2,
        family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FAFC", edgecolor=BORDER),
    )

    fig.suptitle(
        "Generation 1 (BTC-Only, 2022–2024, 30 bps RT): Trendfilter dämpft Crash — komplexes ML kollabiert",
        x=0.04,
        y=0.965,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.922,
        "Walk-Forward OOS (15d Purge/Embargo, T+1 Open Execution). Derivate-Features (ML-LogReg-B) und LightGBM verschlechtern das Ergebnis drastisch.",
        fontsize=9.4,
        color=MUTED,
    )
    out = OUT_DIR / "03_v1_btc_equity_dd.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_04_v1_ml_reality(v1_sum: dict, ml: dict, sens: dict) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 5.0))
    fig.subplots_adjust(wspace=0.28, top=0.79, bottom=0.17)

    # Panel A: ROC-AUC per Fold + Combined vs Coin Flip (0.50)
    models = ["ML-LogReg-A", "ML-LogReg-B", "ML-LightGBM-A", "ML-LightGBM-B"]
    short = ["LogReg-A\n(Spot)", "LogReg-B\n(+Deriv.)", "LightGBM-A\n(Spot)", "LightGBM-B\n(+Deriv.)"]
    x = np.arange(len(models))
    w = 0.19
    f1 = [ml["models"][m]["folds"][0]["roc_auc_r1"] for m in models]
    f2 = [ml["models"][m]["folds"][1]["roc_auc_r1"] for m in models]
    f3 = [ml["models"][m]["folds"][2]["roc_auc_r1"] for m in models]
    comb = [ml["models"][m]["combined_roc_auc_r1"] for m in models]

    ax1.bar(x - 1.5 * w, f1, w, color="#93C5FD", label="Fold 1 (2022)")
    ax1.bar(x - 0.5 * w, f2, w, color="#60A5FA", label="Fold 2 (2023)")
    ax1.bar(x + 0.5 * w, f3, w, color="#3B82F6", label="Fold 3 (2024)")
    bc = ax1.bar(x + 1.5 * w, comb, w, color="#0F172A", label="Gesamt OOS")
    for bar in bc:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, _de_num(h, 2), ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax1.axhline(0.50, color="#DC2626", lw=1.7, ls="--", label="Münzwurf (0,50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.3)
    ax1.set_ylim(0.27, 0.90)
    ax1.set_ylabel("OOS ROC-AUC (R1-Aktive Tage)")
    ax1.set_title("A) Prognosekraft vs. Münzwurf", loc="left", pad=10)
    ax1.legend(loc="upper left", fontsize=7.2, ncol=2)
    _polish_ax(ax1)
    ax1.text(
        0.02,
        0.025,
        "LogReg-A: Brier 0,253 (vs. 0,250 Zufall)\nWin-Rate: 50,0 % (LightGBM: 31,1 %)",
        transform=ax1.transAxes,
        fontsize=7.1,
        color=TEXT,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFFFF", edgecolor=BORDER, alpha=0.92),
    )

    # Panel B: Cost Stress Decay (Sharpe across 30 -> 120 bps RT)
    cost_keys = ["A_30", "A_45", "B_60", "B_90", "B_120"]
    cost_bps = [30, 45, 60, 90, 120]
    for sid, lbl, ls in [
        ("ML-LogReg-A", "ML-LogReg-A", "-"),
        ("R2", "R2 (Vol-Target)", "-"),
        ("B0", "B0 (BTC B&H)", "--"),
        ("ML-LogReg-B", "ML-LogReg-B (+Deriv.)", "-"),
        ("ML-LightGBM-A", "ML-LightGBM-A", "-"),
    ]:
        ys = [v1_sum["strategies"][sid][ck]["metrics"]["sharpe"] for ck in cost_keys]
        ax2.plot(cost_bps, ys, marker="o", ms=5.5, lw=2.0, ls=ls, color=COLORS[sid], label=lbl)

    ax2.axhline(0.0, color="#64748B", lw=1.0, ls=":")
    ax2.set_xticks(cost_bps)
    ax2.set_xticklabels([f"{b}" for b in cost_bps])
    ax2.set_xlabel("Roundtrip-Handelskosten (bps)")
    ax2.set_ylabel("Sharpe Ratio (Folds 1–3)")
    ax2.set_ylim(-1.60, 1.50)
    ax2.set_title("B) Kosten-Stresstest (30–120 bps RT)", loc="left", pad=10)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=7.1, framealpha=0.95)
    _polish_ax(ax2)

    # Panel C: Sensitivity Cliff (tau_ML-LogReg-A) vs Stable Plateau (R2 sigma_target)
    tau_rows = sens["tau_ML-LogReg-A"]["rows"]
    r2_rows = sens["r2_sigma_target_pct"]["rows"]
    rel_x = np.arange(5)
    rel_labels = ["-20 % / -0,10", "-10 % / -0,05", "Default", "+10 % / +0,05", "+20 % / +0,10"]

    tau_sh60 = [r["sharpe_60"] for r in tau_rows]
    r2_sh60 = [r["sharpe_60"] for r in r2_rows]

    ax3.plot(rel_x, tau_sh60, marker="s", ms=6.8, lw=2.2, color=COLORS["ML-LogReg-A"], label="ML-LogReg-A (τ = 0,45–0,65)")
    ax3.plot(rel_x, r2_sh60, marker="o", ms=6.8, lw=2.2, color=COLORS["R2"], label="R2 Regel (σ = 24–36 %)")
    ax3.axvspan(1.85, 2.15, color="#E2E8F0", alpha=0.65, zorder=0)

    for i, (ty, ry) in enumerate(zip(tau_sh60, r2_sh60)):
        if i == 3:
            ax3.text(i, ty - 0.10, _de_num(ty, 2), ha="center", fontsize=7.4, color=COLORS["ML-LogReg-A"], fontweight="bold")
            ax3.text(i, ry + 0.05, _de_num(ry, 2), ha="center", fontsize=7.4, color=COLORS["R2"], fontweight="bold")
        else:
            ax3.text(i, ty - 0.07 if ty < ry else ty + 0.05, _de_num(ty, 2), ha="center", fontsize=7.4, color=COLORS["ML-LogReg-A"], fontweight="bold")
            ax3.text(i, ry + 0.05 if ry >= ty else ry - 0.07, _de_num(ry, 2), ha="center", fontsize=7.4, color=COLORS["R2"], fontweight="bold")

    ax3.set_xticks(rel_x)
    ax3.set_xticklabels(["-2", "-1", "Default\n(τ=0,55 | σ=30%)", "+1", "+2"], fontsize=7.8)
    ax3.set_ylim(0.35, 1.38)
    ax3.set_ylabel("Sharpe Ratio @ 60 bps RT")
    ax3.set_xlabel("Parameter-Variation um Default")
    ax3.set_title("C) Parameter-Klippe (ML) vs. Plateau (R2)", loc="left", pad=10)
    ax3.legend(loc="lower center", fontsize=7.6)
    _polish_ax(ax3)

    fig.suptitle(
        "ML-Realitätscheck (v1, 2022–2024): Schwaches Signal, fragile Schwelle & negatives Derivate-Delta",
        x=0.04,
        y=0.955,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.895,
        "Während ML-LogReg-A bei Default τ=0,55 glänzt (Sharpe 1,19 @ 60 bps), fällt es bei τ=0,65 auf 0,52 (−56 %). R2 bleibt über ±20 % nahezu flach (1,02–1,05).",
        fontsize=9.2,
        color=MUTED,
    )
    out = OUT_DIR / "04_v1_ml_reality_check.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_05_v2_track2_tail_corr(v2_sum: dict, t2: pd.DataFrame) -> Path:
    sub = t2[t2["scenario"] == "A"].copy()
    sub["exec_date"] = pd.to_datetime(sub["exec_date"])
    m_map = v2_sum["track2_eur"]["strategies"]["A"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.55, 0.92]})
    fig.subplots_adjust(wspace=0.45, top=0.80, bottom=0.14)

    order = [
        ("v1-R2", "v1-R2 (BTC-only Erbe)", 1.9, "--"),
        ("B0a", "B0a · Passiv 40/40/20", 2.4, "-"),
        ("B0b", "B0b · Vol-Matched + €STR", 2.2, "-"),
        ("M3", "M3 · Aktiv 1/3–1/3–1/3", 1.8, "-"),
        ("M1", "M1 · Aktiv H=60", 1.6, "-"),
        ("M2", "M2 · Aktiv Ens. (BTC 8,6 % inv.)", 2.0, "-"),
    ]
    last_dt = sub["exec_date"].max()
    end_labels = []
    for sid, lbl, lw, ls in order:
        df = sub[sub["strategy_id"] == sid].sort_values("exec_date")
        c = COLORS[sid]
        ax1.plot(df["exec_date"], df["equity_after_tax"], color=c, lw=lw, ls=ls, label=lbl)
        end_v = float(df["equity_after_tax"].iloc[-1])
        end_labels.append((end_v, f"{sid}: {_eur(end_v)}", c))

    ax1.axhline(10000, color="#94A3B8", lw=0.8, ls=":", zorder=1)
    ax1.set_ylim(7800, 38500)
    ax1.set_xlim(pd.Timestamp("2017-10-01"), pd.Timestamp("2025-05-01"))
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: _eur(x)))
    ax1.set_ylabel("Depotwert nach laufender AT-KESt (EUR)")
    ax1.set_xlabel("Track 2: EUNL.DE + EWG2.SG + VBTC.DE/BTC-Proxy (Option 1 Flatex AT)")
    ax1.xaxis.set_major_locator(mdates.YearLocator(1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.set_title("Reale EUR-Produkte (2018–2024, Szenario A)", loc="left", pad=10)
    ax1.legend(loc="upper left", fontsize=7.9, ncol=2)
    _polish_ax(ax1)
    _annotate_right_labels(ax1, end_labels, last_dt, min_gap_frac=0.068, log_scale=False)

    # Right panel: 3x3 Stress-Tail Correlation Heatmap (Worst 10% EQ_WORLD weeks)
    corr_dict = m_map["B0a"]["stress_tail_corr"]
    assets = ["EQ_WORLD", "GOLD", "BTC"]
    disp = ["EQ_WORLD\n(EUNL.DE)", "GOLD\n(EWG2.SG)", "BTC\n(VBTC.DE)"]
    mat = np.array([[corr_dict[r][c] for c in assets] for r in assets], dtype=float)

    im = ax2.imshow(mat, vmin=-0.2, vmax=1.0, cmap="YlOrRd", aspect="equal")
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels(disp, fontsize=8.4)
    ax2.set_yticklabels(disp, fontsize=8.4)
    ax2.set_title("Krisen-Korrelation (Worst 10 % Wochen)", loc="left", pad=10)

    for i in range(3):
        for j in range(3):
            v = mat[i, j]
            txt_col = "#FFFFFF" if v >= 0.72 else TEXT
            ax2.text(j, i, f"{_de_num(v, 3)}", ha="center", va="center", fontsize=11.5, fontweight="bold", color=txt_col)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Korrelation ρ", fontsize=8.5, color=MUTED)
    ax2.text(
        0.5,
        -0.25,
        "In starken Aktien-Abverkäufen springt EQ↔GOLD auf +0,644\nund EQ↔BTC auf +0,416 — Diversifikation erodiert im Schock.",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=7.9,
        color=MUTED,
    )

    fig.suptitle(
        "Track 2 (2018–2024): Vol-Sizing hungert BTC aus — und Diversifikation schwächelt in Krisen",
        x=0.04,
        y=0.955,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.895,
        "Unter M2 (b_BTC = 20 %, σ_target = 12 %, min_weight = 5 %) war BTC nur 8,6 % der Zeit investiert (+227 € PnL vs. +11.289 € bei passivem B0a).",
        fontsize=9.2,
        color=MUTED,
    )
    out = OUT_DIR / "05_v2_track2_eur_and_tail_corr.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()

    v1_sum = json.loads((ROOT / "data/reports/dev_summary_folds_1_3.json").read_text())
    ml = json.loads((ROOT / "data/reports/dev_ml_diagnostics.json").read_text())
    sens = json.loads((ROOT / "data/reports/dev_sensitivity.json").read_text())
    eq1 = pd.read_parquet(ROOT / "data/reports/dev_equity_curves.parquet")

    v2_sum = json.loads((ROOT / "data/v2/reports/v2_dev_summary.json").read_text())
    t1 = pd.read_parquet(ROOT / "data/v2/reports/v2_track1_curves.parquet")
    t2 = pd.read_parquet(ROOT / "data/v2/reports/v2_track2_curves.parquet")

    paths = [
        chart_01_v2_track1(v2_sum, t1),
        chart_02_v2_friction_scaling(v2_sum),
        chart_03_v1_btc(v1_sum, eq1),
        chart_04_v1_ml_reality(v1_sum, ml, sens),
        chart_05_v2_track2_tail_corr(v2_sum, t2),
    ]
    for p in paths:
        print(f"Generated: {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
