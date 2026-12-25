"""Automated evaluation of all 8 hard Kill-Criteria for Quant Friction Lab v2 (docs/v2/04).

Eliminates the v1 trade-count paradox: uses independent asset regime episodes
(S > 0 -> S == 0) instead of raw fill counts, compares against both €STR cash (B1)
and Vol-Matched Buy & Hold (B0b), enforces AT-KESt tax-deferral reality, and
measures 1D-OAT signal-parameter plateau strictly excluding `sigma_target`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def evaluate_v2_kill_criteria(
    candidate_id: str,
    t1_a: Optional[Dict[str, Any]],
    t1_b: Optional[Dict[str, Any]],
    t1_b0a_a: Optional[Dict[str, Any]],
    t1_b0b_a: Optional[Dict[str, Any]],
    t1_oat: Optional[Dict[str, Any]],
    t2_a: Dict[str, Any],
    t2_b: Dict[str, Any],
    t2_b0a_a: Dict[str, Any],
    t2_b0b_a: Dict[str, Any],
    t2_oat: Optional[Dict[str, Any]],
    lookahead_passed: bool = True,
    alignment_passed: bool = True,
    silo_test_passed: bool = True,
    paper_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all 8 hard v2 Kill-Criteria. One single KILL => overall KILL."""
    criteria: List[Dict[str, Any]] = []
    has_t1 = t1_a is not None and t1_b is not None and t1_b0a_a is not None and t1_b0b_a is not None

    # #1 True Excess Return over €STR cash after Scenario A costs
    t2_exc_cagr = float(t2_a.get("excess_cagr_pct", 0.0))
    t2_exc_sh = float(t2_a.get("excess_sharpe", 0.0))
    if has_t1:
        t1_exc_cagr = float(t1_a["excess_cagr_pct"])
        t1_exc_sh = float(t1_a["excess_sharpe"])
        c1_pass = (t1_exc_cagr > 0.0 and t1_exc_sh > 0.20) and (t2_exc_cagr > 0.0 and t2_exc_sh > 0.20)
        act1 = f"T1: ExCAGR={t1_exc_cagr:+.2f}%, ExSh={t1_exc_sh:.3f} | T2: ExCAGR={t2_exc_cagr:+.2f}%, ExSh={t2_exc_sh:.3f}"
    else:
        c1_pass = (t2_exc_cagr > 0.0 and t2_exc_sh > 0.20)
        act1 = f"T2: ExCAGR={t2_exc_cagr:+.2f}%, ExSh={t2_exc_sh:.3f} (T1 n/a)"
    criteria.append(
        {
            "id": 1,
            "name": "Echter Excess-Return ggü. €STR (Szenario A)",
            "status": "PASS" if c1_pass else "KILL",
            "actual": act1,
            "threshold": "Excess-CAGR > 0% UND Excess-Sharpe > 0.20 (T1 & T2)",
        }
    )

    # #2 Cost & 10k fixed-fee robustness (Scenario B: 2x stress)
    def _check_c2(ma: Dict[str, Any], mb: Dict[str, Any]) -> tuple[bool, float, float, float]:
        sh_a = float(ma.get("excess_sharpe", 0.0))
        sh_b = float(mb.get("excess_sharpe", 0.0))
        drop = ((sh_a - sh_b) / sh_a * 100.0) if sh_a > 1e-12 else 100.0
        drag = float(mb.get("total_cost_drag_pct_pa", 99.0))
        ok = (sh_b > 0.0) and (drop <= 40.0) and (drag <= 1.5)
        return ok, sh_b, drop, drag

    ok2_t2, shb2, drp2, drg2 = _check_c2(t2_a, t2_b)
    if has_t1:
        ok2_t1, shb1, drp1, drg1 = _check_c2(t1_a, t1_b)
        c2_pass = ok2_t1 and ok2_t2
        act2 = f"T1: ShB={shb1:.3f} (Drop {drp1:.1f}%, Drag {drg1:.2f}%) | T2: ShB={shb2:.3f} (Drop {drp2:.1f}%, Drag {drg2:.2f}%)"
    else:
        c2_pass = ok2_t2
        act2 = f"T2: ShB={shb2:.3f} (Drop {drp2:.1f}%, Drag {drg2:.2f}%)"
    criteria.append(
        {
            "id": 2,
            "name": "Kosten- & 10k-Fixgebühren-Robustheit (Szenario B)",
            "status": "PASS" if c2_pass else "KILL",
            "actual": act2,
            "threshold": "ExSh(B) > 0, Drop ≤ 40%, Cost-Drag ≤ 1.5% p.a.",
        }
    )

    # #3 True Drawdown Advantage vs B0a AND Vol-Matched B0b
    def _check_c3(m: Dict[str, Any], b0a: Dict[str, Any], b0b: Dict[str, Any]) -> tuple[bool, str]:
        dd_m = abs(float(m.get("max_drawdown_pct", 0.0)))
        dd_a = abs(float(b0a.get("max_drawdown_pct", 0.0)))
        dd_b = abs(float(b0b.get("max_drawdown_pct", 0.0)))
        cal_m = float(m.get("calmar", 0.0))
        cal_b = float(b0b.get("calmar", 0.0))
        ok_a = dd_m <= 0.80 * dd_a
        ok_b = (dd_m < dd_b) or (cal_m > cal_b)
        return (ok_a and ok_b), f"DD {dd_m:.1f}% vs B0a {dd_a:.1f}% / B0b {dd_b:.1f}%, Cal {cal_m:.2f} vs {cal_b:.2f}"

    ok3_t2, s3_t2 = _check_c3(t2_a, t2_b0a_a, t2_b0b_a)
    if has_t1:
        ok3_t1, s3_t1 = _check_c3(t1_a, t1_b0a_a, t1_b0b_a)
        c3_pass = ok3_t1 and ok3_t2
        act3 = f"T1: {s3_t1} | T2: {s3_t2}"
    else:
        c3_pass = ok3_t2
        act3 = f"T2: {s3_t2}"
    criteria.append(
        {
            "id": 3,
            "name": "Echter Drawdown-Vorteil ggü. B0a & Vol-Matched B0b",
            "status": "PASS" if c3_pass else "KILL",
            "actual": act3,
            "threshold": "|DD| ≤ 0.80×|B0a| UND (|DD|<|B0b| ODER Calmar>B0b)",
        }
    )

    # #4 Signal-parameter OAT plateau robustness (Scenario B; sigma_target EXCLUDED!)
    def _check_c4(oat: Optional[Dict[str, Any]]) -> tuple[Optional[bool], str]:
        if oat is None:
            return None, "n/a"
        ps = oat["plateau_summary"]
        w_sh = float(ps["worst_neighbor_excess_sharpe_B"])
        drop = float(ps["drop_pct_from_default"])
        ok = (drop <= 35.0) and (w_sh >= 0.15)
        return ok, f"Worst={w_sh:.3f} (Drop {drop:.1f}% vs Def {ps['default_excess_sharpe_B']:.3f})"

    ok4_t2, s4_t2 = _check_c4(t2_oat)
    ok4_t1, s4_t1 = _check_c4(t1_oat)
    if ok4_t2 is None and ok4_t1 is None:
        criteria.append({"id": 4, "name": "Signal-Plateau-Robustheit (1D-OAT @ B)", "status": "N/A", "actual": "Benchmark/Legacy", "threshold": "Drop ≤ 35% & Worst ≥ 0.15"})
    else:
        checks = [x for x in (ok4_t1, ok4_t2) if x is not None]
        c4_pass = all(checks)
        criteria.append(
            {
                "id": 4,
                "name": "Signal-Plateau-Robustheit (1D-OAT @ B, ohne σ)",
                "status": "PASS" if c4_pass else "KILL",
                "actual": f"T1: {s4_t1} | T2: {s4_t2}",
                "threshold": "Drop ≤ 35% UND Worst-Neighbor ExSh(B) ≥ 0.15",
            }
        )

    # #5 Sample size (independent asset episodes) & anti-concentration
    t2_ep = int(t2_a.get("n_episodes", 0))
    t2_top_ep = float(t2_a.get("max_single_episode_share_pct", 100.0))
    t2_top_as = float(t2_a.get("max_single_asset_share_pct", 100.0))
    if has_t1:
        t1_ep = int(t1_a.get("n_episodes", 0))
        t1_top_ep = float(t1_a.get("max_single_episode_share_pct", 100.0))
        t1_top_as = float(t1_a.get("max_single_asset_share_pct", 100.0))
        c5_pass = (t1_ep >= 15) and (t1_top_ep <= 50.0) and (t1_top_as <= 80.0) and (t2_top_ep <= 50.0)
        act5 = f"T1: Ep={t1_ep}, TopEp={t1_top_ep:.1f}%, TopAsset={t1_top_as:.1f}% | T2: Ep={t2_ep}, TopEp={t2_top_ep:.1f}%, TopAsset={t2_top_as:.1f}%"
    else:
        c5_pass = (t2_ep >= 10) and (t2_top_ep <= 50.0)
        act5 = f"T2: Ep={t2_ep}, TopEp={t2_top_ep:.1f}%, TopAsset={t2_top_as:.1f}% (T1 n/a)"
    criteria.append(
        {
            "id": 5,
            "name": "Stichprobe (Episoden) & Anti-Konzentration",
            "status": "PASS" if c5_pass else "KILL",
            "actual": act5,
            "threshold": "T1 Ep ≥ 15, TopEp ≤ 50% (T1&T2), TopAsset ≤ 80% (T1)",
        }
    )

    # #6 AT-KESt after-tax resilience vs tax-deferred B0b (Track 1 long horizon 15y+)
    if has_t1:
        cagr_m_tx = float(t1_a["cagr_after_tax_pct"])
        cagr_b_tx = float(t1_b0b_a["cagr_after_tax_pct"])
        dd_m = abs(float(t1_a["max_drawdown_pct"]))
        dd_b = abs(float(t1_b0b_a["max_drawdown_pct"]))
        gap = cagr_b_tx - cagr_m_tx
        dd_red = ((dd_b - dd_m) / dd_b * 100.0) if dd_b > 1e-9 else 0.0
        c6_pass = not (gap > 1.5 and dd_red < 20.0)
        act6 = f"T1 Tax-CAGR {cagr_m_tx:+.2f}% vs B0b {cagr_b_tx:+.2f}% (Lag {gap:+.2f} pp, DD-Red {dd_red:.1f}%)"
        status6 = "PASS" if c6_pass else "KILL"
    else:
        status6 = "N/A"
        act6 = "Track 1 (<15J für BTC-only) nicht anwendbar"
    criteria.append(
        {
            "id": 6,
            "name": "AT-KESt-Nachsteuer-Beständigkeit (27,5 %, Durchschn.preis)",
            "status": status6,
            "actual": act6,
            "threshold": "Verlust ggü. B0b nach KESt ≤ 1.5 pp p.a. ODER DD-Red ≥ 20%",
        }
    )

    # #7 Anti-lookahead, CET/CEST alignment & silo integrity
    c7_pass = bool(lookahead_passed and alignment_passed and silo_test_passed)
    criteria.append(
        {
            "id": 7,
            "name": "Anti-Lookahead & Datenintegrität",
            "status": "PASS" if c7_pass else "KILL",
            "actual": f"Lookahead={lookahead_passed}, Alignment={alignment_passed}, Silo={silo_test_passed}",
            "threshold": "Alle Tests PASS (atol=1e-12)",
        }
    )

    # #8 Live-Paper Operations & Spread Gate (Phase 5)
    if paper_audit and paper_audit.get("n_days", 0) > 0:
        ratio = float(paper_audit.get("spread_cost_ratio", 0.0))
        drift = float(paper_audit.get("max_drift_pct", 0.0))
        stale_errs = int(paper_audit.get("unhandled_stale_runs", 0))
        c8_pass = (ratio <= 2.0) and (drift <= 0.5) and (stale_errs <= 2)
        status8 = "PASS" if c8_pass else "KILL"
        act8 = f"CostRatio={ratio:.2f}x, Drift={drift:.2f}%, StaleErrs={stale_errs}"
    else:
        status8 = "PENDING"
        act8 = "Phase 5 (60–90T Paper-Audit) noch nicht gestartet"
    criteria.append(
        {
            "id": 8,
            "name": "Live-Paper Operations- & Spread-Gate",
            "status": status8,
            "actual": act8,
            "threshold": "Kosten ≤ 2.0× A, Drift ≤ 0.5%, StaleErr ≤ 2",
        }
    )

    fails = [c["id"] for c in criteria if c["status"] == "KILL"]
    return {
        "candidate_id": candidate_id,
        "overall_status": "PASS" if not fails else "KILL",
        "failed_criteria_ids": fails,
        "pass_count": sum(1 for c in criteria if c["status"] == "PASS"),
        "kill_count": len(fails),
        "criteria": criteria,
    }


def select_holdout_candidate(
    kill_audits: Dict[str, Dict[str, Any]],
    oat_t1: Dict[str, Dict[str, Any]],
    oat_t2: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Pre-registered holdout selection rule (docs/v2/04 Section 6)."""
    simplicity_order = ["M1", "M2", "M3"]
    survivors = [cid for cid in simplicity_order if cid in kill_audits and kill_audits[cid]["overall_status"] == "PASS"]
    if not survivors:
        return {
            "selected_candidate": None,
            "decision": "NO-GO",
            "reason": "Keiner von M1/M2/M3 hat alle Kill-Kriterien #1–#7 bestanden — Holdout nicht verbrauchen, bei passivem B0a/B0b bleiben.",
            "survivors": [],
        }

    scores: Dict[str, float] = {}
    for cid in survivors:
        w1 = float(oat_t1[cid]["plateau_summary"]["worst_neighbor_excess_sharpe_B"])
        w2 = float(oat_t2[cid]["plateau_summary"]["worst_neighbor_excess_sharpe_B"])
        scores[cid] = round((w1 + w2) / 2.0, 4)

    best_score = max(scores.values())
    # Simplicity tie-breaker within ±0.03: M1 before M2 before M3
    winner = next(cid for cid in simplicity_order if cid in scores and scores[cid] >= best_score - 0.03)
    return {
        "selected_candidate": winner,
        "decision": "GO_FOR_ONE_SHOT_HOLDOUT",
        "scores_avg_worst_neighbor_exsh_B": scores,
        "survivors": survivors,
        "reason": f"Höchster durchschnittlicher Worst-Neighbor Excess-Sharpe @ B (Tie-Break ±0.03 → Einfachheit).",
    }
