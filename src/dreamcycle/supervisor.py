"""Circadian Supervisor: resilient 24/7 external state machine for Sleep/Wake.

The LLM does NOT decide when to sleep or wake up. This external supervisor
forces transitions: AWAKE -> DREAM -> AUDIT -> EVOLVE -> AWAKE.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .auditor import run_morning_audit
from .config import DreamConfig
from .dreamer import run_dream_session
from .evolution import export_next_generation


def _write_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def read_status(config: DreamConfig) -> str:
    """Return a human-readable Sleep Journal summary for `dreamcycle status`."""
    state_path = config.data_dir / "supervisor_state.json"
    if not state_path.exists():
        return "DreamCycle has not run yet. Start with `dreamcycle supervise` or `dreamcycle cycle`."

    state = json.loads(state_path.read_text(encoding="utf-8"))
    phase = state.get("phase", "UNKNOWN")
    cycle = state.get("cycle", 0)
    updated = state.get("updated_at", "?")
    last = state.get("last_summary") or {}
    evo = last.get("evolution") or {}
    err = state.get("last_error")

    lines = [
        f"=== DreamCycle Status ===",
        f"Phase           : {phase}",
        f"Completed Cycle : {cycle}",
        f"Last Updated    : {updated}",
    ]
    if last:
        lines.append(f"Last Dream Log  : {last.get('dream_log')}")
        lines.append(f"Morning Report  : {last.get('report')}")
    if evo:
        lines.append(
            f"Evolution       : active=gen_{evo.get('active_generation')} | "
            f"candidate=gen_{evo.get('candidate_generation')} | "
            f"verified_pairs={evo.get('findings_count')} | "
            f"gate={evo.get('eval_gate_status')}"
        )
    if err:
        lines.append(f"Last Error      : {err}")
    return "\n".join(lines)


def run_supervisor(
    config: DreamConfig,
    *,
    domain: str = "math",
    rounds: int = 3,
    awake_seconds: float = 0.0,
    max_cycles: int = 1,
    date_str: str | None = None,
    retry_backoff_seconds: float = 5.0,
) -> dict[str, Any]:
    """Run the external circadian loop for `max_cycles` (0 = infinite 24/7 daemon)."""
    config.ensure_dirs()
    state_path = config.data_dir / "supervisor_state.json"
    cycle = 0
    last_summary: dict[str, Any] = {}

    while max_cycles == 0 or cycle < max_cycles:
        cycle += 1
        base_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        cycle_key = base_date if max_cycles == 1 else f"{base_date}_c{cycle:03d}"

        try:
            # Phase 1: AWAKE
            _write_state(
                state_path,
                {
                    "phase": "AWAKE",
                    "cycle": cycle,
                    "model": config.dream_model,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "last_summary": last_summary,
                },
            )
            if awake_seconds > 0:
                time.sleep(awake_seconds)

            # Phase 2: FORCED SLEEP / DREAM
            _write_state(
                state_path,
                {
                    "phase": "DREAM",
                    "cycle": cycle,
                    "model": config.dream_model,
                    "temperature": config.dream_temperature,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "last_summary": last_summary,
                },
            )
            dream_path = run_dream_session(
                config, domain=domain, rounds=rounds, date_str=cycle_key
            )

            # Phase 3: FORCED WAKEUP / AUDIT
            _write_state(
                state_path,
                {
                    "phase": "AUDIT",
                    "cycle": cycle,
                    "auditor_model": config.auditor_model,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "last_summary": last_summary,
                },
            )
            report_path = run_morning_audit(config, date_str=cycle_key)

            # Phase 4: EVOLVE (stage DPO pairs; eval gate required before promotion)
            _write_state(
                state_path,
                {
                    "phase": "EVOLVE",
                    "cycle": cycle,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "last_summary": last_summary,
                },
            )
            evo = export_next_generation(config, date_str=cycle_key)

            last_summary = {
                "cycle": cycle,
                "cycle_key": cycle_key,
                "dream_log": str(dream_path),
                "report": str(report_path),
                "evolution": evo,
            }
            _write_state(
                state_path,
                {
                    "phase": "AWAKE",
                    "cycle": cycle,
                    "last_summary": last_summary,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        except Exception as exc:
            _write_state(
                state_path,
                {
                    "phase": "ERROR_RECOVERY",
                    "cycle": cycle,
                    "last_error": str(exc),
                    "last_summary": last_summary,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            if max_cycles != 0:
                raise
            time.sleep(retry_backoff_seconds)

    return last_summary
