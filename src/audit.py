"""Automated evaluation of all 7 hard Kill-Criteria from docs/04_backtest_and_validation.md."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def evaluate_kill_criteria(
    candidate_id: str,
    metrics_30: Dict[str, Any],
    metrics_60: Dict[str, Any],
    b0_metrics_30: Dict[str, Any],
    rule_metrics_30: Optional[Dict[str, Any]] = None,
    rule_metrics_60: Optional[Dict[str, Any]] = None,
    is_ml: bool = False,
    fold_sharpe_wins_vs_best_rule: Optional[int] = None,
    lookahead_passed: bool = True,
    paper_spread_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all 7 hard numeric Kill-Criteria.

    One single KILL on any mandatory criterion marks the candidate overall_status = 'KILL'.
    """
    criteria: List[Dict[str, Any]] = []

    # #1 Negative Expectancy: Net expectancy per trade <= 0 OR OOS CAGR (30 bps) <= 0%.
    exp_eur = float(metrics_30.get("net_expectancy_eur", 0.0))
    cagr_30 = float(metrics_30.get("cagr_pct", 0.0))
    c1_pass = (exp_eur > 0.0) and (cagr_30 > 0.0)
    criteria.append(
        {
            "id": 1,
            "name": "Negativer Erwartungswert",
            "status": "PASS" if c1_pass else "KILL",
            "actual": f"Exp={exp_eur:+.2f} €, CAGR={cagr_30:+.2f}%",
            "threshold": "Exp > 0 € UND CAGR (30 bps) > 0 %",
            "detail": "OOS Net-Expectancy pro abgeschlossenem Trade & CAGR bei 30 bps RT.",
        }
    )

    # #2 Cost Fragility: At 60 bps RT, Sharpe <= 0 OR drops > 50% vs 30 bps.
    sh_30 = float(metrics_30.get("sharpe", 0.0))
    sh_60 = float(metrics_60.get("sharpe", 0.0))
    drop_pct = ((sh_30 - sh_60) / sh_30 * 100.0) if sh_30 > 0 else 100.0
    c2_pass = (sh_60 > 0.0) and (sh_30 > 0.0) and (drop_pct <= 50.0)
    criteria.append(
        {
            "id": 2,
            "name": "Kosten-Fragilität (60 bps RT)",
            "status": "PASS" if c2_pass else "KILL",
            "actual": f"Sharpe 30={sh_30:.3f} → 60={sh_60:.3f} (Drop={drop_pct:.1f}%)",
            "threshold": "Sharpe(60 bps) > 0 UND Einbruch ≤ 50 %",
            "detail": "2× Basiskosten (= konservatives EU-/Kraken-Szenario B).",
        }
    )

    # #3 No Risk Advantage vs Buy & Hold (B0):
    # Must satisfy EITHER:
    #   (A) Sharpe >= B0 + 0.20 (or >= 1.2 * B0 when B0 > 0) AND |MaxDD| <= 0.75 * |B0 MaxDD|
    #   OR
    #   (B) |MaxDD| <= 0.60 * |B0 MaxDD| AND Calmar > B0 Calmar
    b0_sh = float(b0_metrics_30.get("sharpe", 0.0))
    b0_dd = abs(float(b0_metrics_30.get("max_drawdown_pct", 0.0)))
    b0_calmar = float(b0_metrics_30.get("calmar", 0.0))
    c_dd = abs(float(metrics_30.get("max_drawdown_pct", 0.0)))
    c_calmar = float(metrics_30.get("calmar", 0.0))

    dd_reduction_pct = ((b0_dd - c_dd) / b0_dd * 100.0) if b0_dd > 1e-9 else 0.0
    sharpe_edge = sh_30 - b0_sh
    cond_a = ((sharpe_edge >= 0.20) or (b0_sh > 0 and sh_30 >= 1.2 * b0_sh)) and (dd_reduction_pct >= 25.0)
    cond_b = (dd_reduction_pct >= 40.0) and (c_calmar > b0_calmar)
    c3_pass = cond_a or cond_b
    criteria.append(
        {
            "id": 3,
            "name": "Risiko-Vorteil vs. Buy & Hold (B0)",
            "status": "PASS" if c3_pass else "KILL",
            "actual": (
                f"ΔSharpe={sharpe_edge:+.3f}, DD-Red={dd_reduction_pct:.1f}% "
                f"(MaxDD {c_dd:.1f}% vs B0 {b0_dd:.1f}%), Calmar {c_calmar:.2f} vs {b0_calmar:.2f}"
            ),
            "threshold": "(ΔSharpe ≥ +0.20/1.2× & DD-Red ≥ 25%) ODER (DD-Red ≥ 40% & Calmar > B0)",
            "detail": f"Bedingung A={cond_a}, Bedingung B={cond_b}.",
        }
    )

    # #4 Missing ML Value-Add (only applies to ML models; N/A for pure rules).
    if not is_ml:
        criteria.append(
            {
                "id": 4,
                "name": "ML-Mehrwert ggü. R1/R2",
                "status": "N/A",
                "actual": "Reine Regel-Strategie",
                "threshold": "Nur für ML-Modelle",
                "detail": "Basis-Regel dient selbst als Vergleichsmesslatte für Stufe 2.",
            }
        )
    else:
        r_sh_30 = float((rule_metrics_30 or {}).get("sharpe", 0.0))
        r_sh_60 = float((rule_metrics_60 or {}).get("sharpe", 0.0))
        wins = fold_sharpe_wins_vs_best_rule if fold_sharpe_wins_vs_best_rule is not None else 0
        # Consistent outperformance: beats best rule on combined Sharpe at 30 AND 60 bps AND >= 2/3 folds.
        c4_pass = (sh_30 > r_sh_30) and (sh_60 > r_sh_60) and (wins >= 2)
        criteria.append(
            {
                "id": 4,
                "name": "ML-Mehrwert ggü. bester Regel (R1/R2)",
                "status": "PASS" if c4_pass else "KILL",
                "actual": f"Sharpe 30/60: {sh_30:.3f}/{sh_60:.3f} vs Regel {r_sh_30:.3f}/{r_sh_60:.3f}, Fold-Siege={wins}/3",
                "threshold": "Besser als beste Regel bei 30 & 60 bps UND ≥ 2/3 Folds",
                "detail": "Ohne konsistenten OOS-Mehrwert nach Kosten wird ML verworfen.",
            }
        )

    # #5 Statistical Significance: >= 20 completed OOS trades AND <= 50% profit from single trade.
    n_trades = int(metrics_30.get("n_completed_trades", 0))
    n_1d_trades = int(metrics_30.get("n_1d_trades", 0))
    n_le_3d_trades = int(metrics_30.get("n_le_3d_trades", 0))
    median_holding_days = float(metrics_30.get("median_holding_days", 0.0))
    max_share = float(metrics_30.get("max_single_trade_profit_share_pct", 100.0))
    c5_pass = (n_trades >= 20) and (max_share <= 50.0)
    criteria.append(
        {
            "id": 5,
            "name": "Statistische Signifikanz & Konzentration",
            "status": "PASS" if c5_pass else "KILL",
            "actual": (
                f"Trades={n_trades} (1T={n_1d_trades}, ≤3T={n_le_3d_trades}, "
                f"Med={median_holding_days:.1f}T), Top-Trade-Anteil={max_share:.1f}%"
            ),
            "threshold": "≥ 20 Trades UND Top-Trade ≤ 50 % Gesamtgewinn",
            "detail": "Schützt vor Einzel-Treffer-Glück bei kleiner Stichprobe.",
            "n_1d_trades": n_1d_trades,
            "n_le_3d_trades": n_le_3d_trades,
            "median_holding_days": median_holding_days,
        }
    )

    # #6 Lookahead test.
    criteria.append(
        {
            "id": 6,
            "name": "Lookahead-Test (Truncate-and-Compare)",
            "status": "PASS" if lookahead_passed else "KILL",
            "actual": "PASS (atol=1e-12)" if lookahead_passed else "FAIL",
            "threshold": "0 Abweichungen bei atol=1e-12",
            "detail": "Sofortiger Stopp aller Backtests bei Fehlschlag.",
        }
    )

    # #7 Paper-Reality-Gap: live execution cost vs backtest assumption <= 2x.
    if paper_spread_audit and paper_spread_audit.get("n_observations", 0) > 0:
        ratio = float(paper_spread_audit.get("avg_cost_ratio_vs_assumption", 0.0))
        status_7 = "PASS" if ratio <= 2.0 else "KILL"
        actual_7 = (
            f"Live Ø {paper_spread_audit.get('avg_live_one_way_bps', 0.0):.2f} bps vs "
            f"Annahme {paper_spread_audit.get('assumed_one_way_bps', 0.0):.2f} bps ({ratio:.2f}×)"
        )
    else:
        status_7 = "PENDING"
        actual_7 = "Noch keine Live-Spread-Messungen im Paper-State"
    criteria.append(
        {
            "id": 7,
            "name": "Paper-Reality-Gap (Live-Spread vs. Annahme)",
            "status": status_7,
            "actual": actual_7,
            "threshold": "Live-Kosten ≤ 2.0× Backtest-Annahme",
            "detail": "Überwacht über Live-Bid/Ask-Snapshots im Paper-Trading.",
        }
    )

    hard_fails = [c["id"] for c in criteria if c["status"] == "KILL"]
    overall = "PASS" if len(hard_fails) == 0 else "KILL"

    return {
        "candidate_id": candidate_id,
        "overall_status": overall,
        "failed_criteria_ids": hard_fails,
        "pass_count": sum(1 for c in criteria if c["status"] == "PASS"),
        "kill_count": len(hard_fails),
        "criteria": criteria,
    }
