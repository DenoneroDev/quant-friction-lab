"""Quant Friction Lab interactive local Overwatch & Control Dashboard (Streamlit + Plotly).

Strict architectural separation:
- Contains ZERO trading, feature, backtest, or ML math.
- Exclusively invokes functions from `src/` or renders persisted state/artifacts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
root_str = str(ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

# Ensure Streamlit's LocalSourcesWatcher tracks & reloads sibling `src/` modules
# and clear stale `src.*`/`ui.views.*` modules once if launched without PYTHONPATH.
_existing_pypath = [
    os.path.abspath(p)
    for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if p
]
if os.path.abspath(root_str) not in _existing_pypath:
    os.environ["PYTHONPATH"] = (
        f"{root_str}{os.pathsep}{os.environ['PYTHONPATH']}"
        if os.environ.get("PYTHONPATH")
        else root_str
    )
    for _mod_name in list(sys.modules):
        if (
            _mod_name == "src"
            or _mod_name.startswith("src.")
            or _mod_name == "ui.views"
            or _mod_name.startswith("ui.views.")
        ):
            sys.modules.pop(_mod_name, None)

import streamlit as st

from src.paper_engine import get_portfolio_state
from src.validation import HoldoutVault
from ui.views.backtest_compare import render_backtest_compare
from ui.views.kill_audit_vault import render_kill_audit_vault
from ui.views.market_inspector import render_market_inspector
from ui.views.ml_diagnostics import render_ml_diagnostics
from ui.views.overwatch import render_overwatch
from ui.views.paper_logs import render_paper_logs

st.set_page_config(
    page_title="Quant Friction Lab — Overwatch & Control",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    [data-testid="stMetricValue"] { font-size: 1.35rem; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "1. Overwatch & Live-Status",
    "2. Markt-, Signal- & Feature-Inspector",
    "3. Backtest- & Strategie-Vergleich",
    "4. ML-Diagnose & Erklärbarkeit",
    "5. Kill-Kriterien & Holdout-Tresor",
    "6. Paper-Logs & Execution-Audit",
]

TAB_QUERY_MAP = {
    "overwatch": 0,
    "inspector": 1,
    "backtest": 2,
    "ml": 3,
    "audit": 4,
    "logs": 5,
}

_tab_param = st.query_params.get("tab", "")
if isinstance(_tab_param, list):
    _tab_param = _tab_param[0] if _tab_param else ""
_default_page_idx = TAB_QUERY_MAP.get(str(_tab_param).strip().lower(), 0)

with st.sidebar:
    st.markdown("# ⚡ Quant Friction Lab")
    st.caption("Retail Quant Research · BTC Meta-Labeling & 20Y Multi-Asset Friction Audit")

    state = get_portfolio_state()
    vault_status = HoldoutVault().get_status()

    if state["status_mode"] == "KILL-SWITCH ACTIVE":
        st.error(f"■ {state['status_mode']}")
    elif state["status_mode"] == "PAUSED":
        st.warning(f"❚❚ {state['status_mode']}")
    else:
        st.success(f"● {state['status_mode']}")

    st.caption(f"Kandidat: **`{state['active_candidate']}`**")
    st.caption(f"Holdout Fold 4: **`{vault_status['status_label']}`**")
    st.markdown("---")

    page = st.radio("Navigation", PAGES, index=_default_page_idx, label_visibility="collapsed")

    st.markdown("---")
    st.caption(
        "🔒 **Read-Only Public API**\n\n"
        "Keine API-Keys · Kein Echtgeld · "
        "Folds 1–3 (`2022–2024`) Standard."
    )

if page == PAGES[0]:
    render_overwatch()
elif page == PAGES[1]:
    render_market_inspector()
elif page == PAGES[2]:
    render_backtest_compare()
elif page == PAGES[3]:
    render_ml_diagnostics()
elif page == PAGES[4]:
    render_kill_audit_vault()
elif page == PAGES[5]:
    render_paper_logs()
