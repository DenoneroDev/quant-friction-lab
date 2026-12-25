"""Phase 3 mandatory validation, Kill-Criteria & HoldoutVaultV2 tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.v2.audit import evaluate_v2_kill_criteria, select_holdout_candidate
from src.v2.config import HOLDOUT_CONFIRM_PHRASE
from src.v2.validation import HoldoutVaultV2


def test_holdout_vault_v2_one_shot_and_append_only_log(tmp_path: Path) -> None:
    audit_log = tmp_path / "v2_holdout_access.jsonl"
    res_path = tmp_path / "v2_holdout_result.json"
    hv = HoldoutVaultV2(audit_path=audit_log, result_path=res_path)

    assert not hv.get_status()["unlocked"]

    # Wrong phrase rejected and logged
    with pytest.raises(ValueError):
        hv.execute_once("M2", "WRONG", lambda c: {"ok": True})
    assert not hv.get_status()["unlocked"]

    # Valid phrase runs exactly once
    out = hv.execute_once("M2", HOLDOUT_CONFIRM_PHRASE, lambda c: {"candidate": c, "ok": True})
    assert out["ok"] is True
    assert hv.get_status()["unlocked"]
    assert res_path.exists()

    # Second run permanently blocked
    with pytest.raises(RuntimeError):
        hv.execute_once("M1", HOLDOUT_CONFIRM_PHRASE, lambda c: {"ok": False})

    lines = audit_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # REJECTED_PHRASE, EXECUTED, BLOCKED_SECOND_RUN


def test_kill_criteria_v2_pass_and_kill_paths() -> None:
    base_good = {
        "excess_cagr_pct": 4.5,
        "excess_sharpe": 0.65,
        "total_cost_drag_pct_pa": 0.45,
        "max_drawdown_pct": -14.0,
        "calmar": 0.55,
        "n_episodes": 22,
        "max_single_episode_share_pct": 25.0,
        "max_single_asset_share_pct": 62.0,
        "cagr_after_tax_pct": 5.2,
    }
    base_b = {"excess_sharpe": 0.55, "total_cost_drag_pct_pa": 0.85}
    b0a = {"max_drawdown_pct": -28.0, "calmar": 0.35}
    b0b = {"max_drawdown_pct": -18.0, "calmar": 0.40, "cagr_after_tax_pct": 5.0}
    oat_good = {"plateau_summary": {"default_excess_sharpe_B": 0.55, "worst_neighbor_excess_sharpe_B": 0.42, "drop_pct_from_default": 23.6, "sigma_target_excluded_from_plateau": True}}

    res_pass = evaluate_v2_kill_criteria(
        "M2", base_good, base_b, b0a, b0b, oat_good,
        base_good, base_b, b0a, b0b, oat_good,
    )
    assert res_pass["overall_status"] == "PASS"
    assert res_pass["failed_criteria_ids"] == []

    # Trigger kills on #1..#7
    bad = dict(base_good, excess_cagr_pct=-0.5, excess_sharpe=0.10, max_drawdown_pct=-26.0, calmar=0.1, n_episodes=8, max_single_episode_share_pct=70.0, max_single_asset_share_pct=92.0, cagr_after_tax_pct=1.0)
    bad_b = {"excess_sharpe": -0.05, "total_cost_drag_pct_pa": 2.1}
    oat_bad = {"plateau_summary": {"default_excess_sharpe_B": 0.55, "worst_neighbor_excess_sharpe_B": 0.10, "drop_pct_from_default": 81.8, "sigma_target_excluded_from_plateau": True}}
    res_kill = evaluate_v2_kill_criteria(
        "M2", bad, bad_b, b0a, b0b, oat_bad,
        bad, bad_b, b0a, b0b, oat_bad,
        lookahead_passed=False,
    )
    assert res_kill["overall_status"] == "KILL"
    assert res_kill["failed_criteria_ids"] == [1, 2, 3, 4, 5, 6, 7]


def test_select_holdout_candidate_simplicity_tiebreak_and_nogo() -> None:
    ka_all_fail = {
        "M1": {"overall_status": "KILL"},
        "M2": {"overall_status": "KILL"},
        "M3": {"overall_status": "KILL"},
    }
    assert select_holdout_candidate(ka_all_fail, {}, {})["selected_candidate"] is None

    ka_pass = {
        "M1": {"overall_status": "PASS"},
        "M2": {"overall_status": "PASS"},
        "M3": {"overall_status": "KILL"},
    }
    oat1 = {"M1": {"plateau_summary": {"worst_neighbor_excess_sharpe_B": 0.35}}, "M2": {"plateau_summary": {"worst_neighbor_excess_sharpe_B": 0.37}}}
    oat2 = {"M1": {"plateau_summary": {"worst_neighbor_excess_sharpe_B": 0.35}}, "M2": {"plateau_summary": {"worst_neighbor_excess_sharpe_B": 0.37}}}
    # Within ±0.03 tie-break -> simpler M1 wins!
    sel = select_holdout_candidate(ka_pass, oat1, oat2)
    assert sel["selected_candidate"] == "M1"
