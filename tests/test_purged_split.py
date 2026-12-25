"""Phase 3 mandatory test: Purged Expanding-Window Walk-Forward & Fold-4 Holdout Vault.

Asserts:
- Zero training sample has decision_time_utc or label_end_time_utc inside the
  15-day purge/embargo window or OOS window.
- Zero index overlap between train and OOS.
- HoldoutVault starts locked, rejects wrong confirmation phrase, executes strictly
  ONCE with the exact phrase, logs immutably to JSONL, and blocks repeat execution.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import HOLDOUT_CONFIRMATION_PHRASE, PURGE_EMBARGO_DAYS
from src.labeling import build_forward_label
from src.validation import (
    HoldoutAlreadyExecutedError,
    HoldoutLockedError,
    HoldoutVault,
    PurgedExpandingWalkForward,
    filter_dev_data,
)


def _synthetic_df(start: str = "2018-01-01", end: str = "2026-06-01") -> pd.DataFrame:
    ot = pd.date_range(start, end, freq="1D", tz="UTC").as_unit("ns")
    n = len(ot)
    rng = np.random.default_rng(42)
    close = 10000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, n)))
    return pd.DataFrame(
        {
            "open_time_utc": ot,
            "decision_time_utc": (ot + pd.Timedelta(days=1)).as_unit("ns"),
            "open": close * 0.999,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
        }
    )


@pytest.mark.parametrize("dataset", ["A", "B"])
def test_purged_dev_splits_have_zero_overlap(dataset: str) -> None:
    df_full = _synthetic_df()
    df_dev = filter_dev_data(df_full)
    # Dev ceiling strictly excludes 2025-01-01+.
    assert (df_dev["open_time_utc"] < pd.Timestamp("2025-01-01", tz="UTC")).all()

    labels = build_forward_label(df_dev, horizon_days=10, threshold=0.015)
    splitter = PurgedExpandingWalkForward(purge_days=PURGE_EMBARGO_DAYS)
    splits = splitter.get_dev_splits(df_dev, labels["label_end_time_utc"], dataset=dataset)
    assert len(splits) == 3

    for sp in splits:
        assert len(sp.train_indices) > 0
        assert len(sp.oos_indices) > 0
        assert not set(sp.train_indices).intersection(sp.oos_indices)

        tr_dt_max = df_dev.loc[sp.train_indices, "decision_time_utc"].max()
        tr_lbl_max = labels.loc[sp.train_indices, "label_end_time_utc"].max()
        oo_dt_min = df_dev.loc[sp.oos_indices, "decision_time_utc"].min()

        assert tr_dt_max < sp.purge_start_utc
        assert tr_lbl_max <= sp.purge_start_utc
        assert tr_lbl_max < sp.oos_start_utc
        assert (oo_dt_min - tr_lbl_max) >= pd.Timedelta(days=PURGE_EMBARGO_DAYS)


def test_fold4_split_purges_before_2025() -> None:
    df_full = _synthetic_df()
    labels = build_forward_label(df_full, horizon_days=10, threshold=0.015)
    sp = PurgedExpandingWalkForward(purge_days=15).get_holdout_split(df_full, labels["label_end_time_utc"], dataset="A")
    tr_lbl_max = labels.loc[sp.train_indices, "label_end_time_utc"].max()
    assert tr_lbl_max <= pd.Timestamp("2024-12-17 00:00:00", tz="UTC")
    assert df_full.loc[sp.oos_indices, "decision_time_utc"].min() >= pd.Timestamp("2025-01-01 00:00:00", tz="UTC")


def test_holdout_vault_one_shot_and_immutable_log(tmp_path: Path) -> None:
    audit_path = tmp_path / "holdout_access.jsonl"
    result_path = tmp_path / "fold4_result.json"
    vault = HoldoutVault(audit_path=audit_path, result_path=result_path)

    status0 = vault.get_status()
    assert status0["locked"] is True
    assert status0["already_executed"] is False
    assert status0["status_label"] == "GESPERRT"

    calls = 0

    def _dummy_runner(cid: str, ds: str):
        nonlocal calls
        calls += 1
        return {"candidate_id": cid, "dataset": ds, "candidate": {"A_30": {"sharpe": 0.9}, "B_60": {"sharpe": 0.7}}, "b0": {"A_30": {"sharpe": 0.8}}}

    # Wrong phrase -> rejected & logged.
    with pytest.raises(HoldoutLockedError):
        vault.execute_once("R1", "A", "wrong phrase", "tester", _dummy_runner)
    assert calls == 0
    assert vault.get_status()["locked"] is True

    # Correct phrase -> executes once & persists.
    res = vault.execute_once("R1", "A", HOLDOUT_CONFIRMATION_PHRASE, "tester", _dummy_runner)
    assert calls == 1
    assert res["candidate_id"] == "R1"
    assert vault.get_status()["already_executed"] is True
    assert vault.get_status()["status_label"] == "BEREITS AUSGEWERTET"

    # Second attempt -> strictly blocked & logged.
    with pytest.raises(HoldoutAlreadyExecutedError):
        vault.execute_once("R2", "A", HOLDOUT_CONFIRMATION_PHRASE, "tester", _dummy_runner)
    assert calls == 1

    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert [x["event"] for x in lines] == ["REJECTED_CONFIRMATION", "EXECUTED", "BLOCKED_ALREADY_EXECUTED"]
