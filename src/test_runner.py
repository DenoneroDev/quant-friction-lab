"""Reusable pytest runner for Quant Friction Lab UI & CLI that persists last_pytest.json."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict

from src.config import LAST_PYTEST_PATH, ROOT_DIR, ensure_directories


def run_pytest_suite(timeout_sec: int = 120) -> Dict[str, Any]:
    """Execute full pytest suite via current interpreter and persist result JSON."""
    ensure_directories()
    cmd = [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    summary_line = ""
    for line in reversed(output.splitlines()):
        if "passed" in line or "failed" in line or "error" in line:
            summary_line = line.strip()
            break
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0,
        "summary_line": summary_line,
        "output": output[-12000:],
    }
    LAST_PYTEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_last_pytest() -> Dict[str, Any] | None:
    if not LAST_PYTEST_PATH.exists():
        return None
    try:
        return json.loads(LAST_PYTEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
