"""Purged expanding-window walk-forward splitter and immutable Fold-4 Holdout Vault.

Strictly enforces:
- Development ceiling: `filter_dev_data()` strips everything with `open_time_utc >= 2025-01-01`.
- 15-day purge/embargo gap before every OOS fold start.
- Every training sample satisfies BOTH:
    decision_time_utc < (oos_start - 15 days)
    label_end_time_utc <= (oos_start - 15 days)
- Fold 4 (`2025-01-01` – latest) is locked behind `HoldoutVault`, which requires
  an explicit confirmation phrase, allows strictly ONE execution ever, and logs
  every access/attempt immutably to `data/audit/holdout_access.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.config import (
    DATASET_A_START,
    DATASET_B_START,
    FOLD_4_HOLDOUT,
    FOLD4_RESULT_PATH,
    FOLDS,
    FoldDefinition,
    HOLDOUT_AUDIT_PATH,
    HOLDOUT_CONFIRMATION_PHRASE,
    HOLDOUT_START_UTC,
    PURGE_EMBARGO_DAYS,
)


class HoldoutLockedError(PermissionError):
    """Raised when attempting to access Fold 4 without explicit unlock confirmation."""


class HoldoutAlreadyExecutedError(RuntimeError):
    """Raised when attempting to execute Fold 4 more than once."""


def filter_dev_data(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly remove Fold 4 holdout rows (`open_time_utc >= 2025-01-01 UTC`)."""
    open_t = pd.to_datetime(df["open_time_utc"], utc=True)
    return df[open_t < HOLDOUT_START_UTC].copy().reset_index(drop=True)


@dataclass(frozen=True)
class FoldSplit:
    fold_id: int
    name: str
    regime: str
    dataset: str
    train_start_utc: pd.Timestamp
    purge_start_utc: pd.Timestamp
    oos_start_utc: pd.Timestamp
    oos_end_utc: pd.Timestamp
    is_holdout: bool
    train_indices: List[int]
    oos_indices: List[int]


class PurgedExpandingWalkForward:
    """Expanding-window walk-forward generator with strict purge/embargo gap."""

    def __init__(self, purge_days: int = PURGE_EMBARGO_DAYS) -> None:
        self.purge_days = purge_days

    def _build_split(
        self,
        df: pd.DataFrame,
        label_end_time_utc: pd.Series,
        fold: FoldDefinition,
        dataset: str,
    ) -> FoldSplit:
        if dataset not in {"A", "B"}:
            raise ValueError(f"dataset must be 'A' or 'B', got {dataset}")

        train_start = pd.Timestamp(
            DATASET_A_START if dataset == "A" else DATASET_B_START, tz="UTC"
        )
        oos_start = pd.Timestamp(fold.oos_start, tz="UTC")
        oos_end = pd.Timestamp(fold.oos_end, tz="UTC")
        purge_start = oos_start - pd.Timedelta(days=self.purge_days)

        dt = pd.to_datetime(df["decision_time_utc"], utc=True).dt.as_unit("ns")
        lbl_end = pd.to_datetime(label_end_time_utc, utc=True).dt.as_unit("ns")

        # Strict purge: neither decision time nor label end may enter [purge_start, ...).
        train_mask = (
            (dt >= train_start)
            & (dt < purge_start)
            & lbl_end.notna()
            & (lbl_end <= purge_start)
        )
        oos_mask = (dt >= oos_start) & (dt < oos_end)

        train_idx = df.index[train_mask].tolist()
        oos_idx = df.index[oos_mask].tolist()

        # Runtime safety assertions on every generated split.
        if train_idx:
            max_lbl_end = lbl_end.loc[train_idx].max()
            if max_lbl_end > purge_start:
                raise AssertionError(
                    f"Purge violation in {fold.name}: max label_end={max_lbl_end} > purge_start={purge_start}"
                )
        if set(train_idx).intersection(oos_idx):
            raise AssertionError(f"Overlap between train and OOS indices in {fold.name}")

        return FoldSplit(
            fold_id=fold.fold_id,
            name=fold.name,
            regime=fold.regime,
            dataset=dataset,
            train_start_utc=train_start,
            purge_start_utc=purge_start,
            oos_start_utc=oos_start,
            oos_end_utc=oos_end,
            is_holdout=fold.is_holdout,
            train_indices=train_idx,
            oos_indices=oos_idx,
        )

    def get_dev_splits(
        self,
        df: pd.DataFrame,
        label_end_time_utc: pd.Series,
        dataset: str = "A",
    ) -> List[FoldSplit]:
        """Generate purged splits strictly for development Folds 1–3."""
        return [
            self._build_split(df, label_end_time_utc, fold, dataset)
            for fold in FOLDS
        ]

    def get_holdout_split(
        self,
        df: pd.DataFrame,
        label_end_time_utc: pd.Series,
        dataset: str = "A",
    ) -> FoldSplit:
        """Generate purged split for Fold 4 Final Holdout (use ONLY inside HoldoutVault!)."""
        return self._build_split(df, label_end_time_utc, FOLD_4_HOLDOUT, dataset)

    def describe_all_windows(self) -> List[Dict[str, Any]]:
        """Return timeline metadata for Folds 1–3 + locked Fold 4 (for UI plotting)."""
        rows = []
        for f in FOLDS + [FOLD_4_HOLDOUT]:
            oos_start = pd.Timestamp(f.oos_start, tz="UTC")
            purge_start = oos_start - pd.Timedelta(days=self.purge_days)
            rows.append(
                {
                    "fold_id": f.fold_id,
                    "name": f.name,
                    "regime": f.regime,
                    "train_start_a": DATASET_A_START,
                    "train_start_b": DATASET_B_START,
                    "purge_start": purge_start.strftime("%Y-%m-%d"),
                    "oos_start": f.oos_start,
                    "oos_end": None if f.is_holdout else f.oos_end,
                    "purge_days": self.purge_days,
                    "is_holdout": f.is_holdout,
                }
            )
        return rows


class HoldoutVault:
    """Enforces one-shot, explicitly confirmed, immutably logged access to Fold 4."""

    def __init__(
        self,
        audit_path: Path = HOLDOUT_AUDIT_PATH,
        result_path: Path = FOLD4_RESULT_PATH,
    ) -> None:
        self.audit_path = Path(audit_path)
        self.result_path = Path(result_path)

    def _append_event(self, payload: Dict[str, Any]) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_audit_log(self) -> List[Dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for line in self.audit_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries

    def get_status(self) -> Dict[str, Any]:
        entries = self.read_audit_log()
        executed = [e for e in entries if e.get("event") == "EXECUTED"]
        result = None
        if self.result_path.exists():
            try:
                result = json.loads(self.result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result = None

        already_executed = len(executed) > 0 or result is not None
        return {
            "locked": not already_executed,
            "already_executed": already_executed,
            "status_label": "BEREITS AUSGEWERTET" if already_executed else "GESPERRT",
            "frozen_candidate": executed[0].get("candidate_id") if executed else (result.get("candidate_id") if result else None),
            "executed_at_utc": executed[0].get("timestamp_utc") if executed else None,
            "access_count": len(entries),
            "access_history": entries,
            "result": result,
            "required_phrase": HOLDOUT_CONFIRMATION_PHRASE,
        }

    def execute_once(
        self,
        candidate_id: str,
        dataset: str,
        confirmation_phrase: str,
        confirmed_by: str,
        runner_fn: Callable[[str, str], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Execute Fold 4 evaluation strictly ONCE for one frozen candidate."""
        status = self.get_status()
        if status["already_executed"]:
            self._append_event(
                {
                    "event": "BLOCKED_ALREADY_EXECUTED",
                    "candidate_id": candidate_id,
                    "dataset": dataset,
                    "confirmed_by": confirmed_by,
                }
            )
            raise HoldoutAlreadyExecutedError(
                f"Fold 4 was already executed for candidate '{status['frozen_candidate']}'. Further evaluations are forbidden."
            )

        if confirmation_phrase.strip() != HOLDOUT_CONFIRMATION_PHRASE:
            self._append_event(
                {
                    "event": "REJECTED_CONFIRMATION",
                    "candidate_id": candidate_id,
                    "dataset": dataset,
                    "confirmed_by": confirmed_by,
                }
            )
            raise HoldoutLockedError(
                f"Invalid confirmation phrase. Type exactly '{HOLDOUT_CONFIRMATION_PHRASE}' to execute Fold 4 once."
            )

        result = runner_fn(candidate_id, dataset)
        digest = hashlib.sha256(
            json.dumps({"candidate_id": candidate_id, "dataset": dataset, "result": result}, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]

        self.result_path.parent.mkdir(parents=True, exist_ok=True)
        self.result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

        self._append_event(
            {
                "event": "EXECUTED",
                "candidate_id": candidate_id,
                "dataset": dataset,
                "confirmed_by": confirmed_by,
                "result_sha256_prefix": digest,
                "candidate_sharpe_30": result.get("candidate", {}).get("A_30", {}).get("sharpe"),
                "candidate_sharpe_60": result.get("candidate", {}).get("B_60", {}).get("sharpe"),
                "b0_sharpe_30": result.get("b0", {}).get("A_30", {}).get("sharpe"),
            }
        )
        return result
