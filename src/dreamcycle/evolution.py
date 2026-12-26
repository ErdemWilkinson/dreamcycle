"""Generational Evolution: export structured DPO pairs & eval-gated manifests."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DreamConfig


def _load_structured_findings(audit_json_path: Path) -> list[dict[str, Any]]:
    """Read CONTRADICTION and CANDIDATE claims directly from structured audit JSON."""
    payload = json.loads(audit_json_path.read_text(encoding="utf-8"))
    findings: list[dict[str, Any]] = []
    for entry in payload.get("entries", []):
        for claim in entry.get("claims", []):
            if claim.get("label") in ("CONTRADICTION", "CANDIDATE"):
                findings.append(
                    {
                        "round": entry.get("round"),
                        "mode": entry.get("mode"),
                        "model": entry.get("model"),
                        "label": claim["label"],
                        "statement": claim.get("statement", ""),
                        "lhs": claim.get("lhs", ""),
                        "rhs": claim.get("rhs", ""),
                        "note": claim.get("note", ""),
                        "verification_status": claim.get("verification_status", ""),
                        "verification_detail": claim.get("verification_detail", ""),
                    }
                )
    return findings


def export_next_generation(
    config: DreamConfig,
    *,
    date_str: str | None = None,
) -> dict[str, Any]:
    """Export DPO preference pairs (prompt, chosen, rejected) from verified audits.

    IMPORTANT:
    - The live model NEVER edits its own weights.
    - `current_generation` is NOT bumped automatically; a `candidate_generation`
      is staged with `eval_gate_status = PENDING_BENCHMARK`. Promote to active
      only after passing a held-out regression suite + replay buffer mix.
    """
    config.ensure_dirs()
    day_key = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_key):
        raise ValueError(f"Invalid date_str (expected YYYY-MM-DD): {day_key!r}")
    audit_json_path = config.reports_dir / f"{day_key}.audit.json"
    if not audit_json_path.exists():
        raise FileNotFoundError(f"Structured audit JSON not found: {audit_json_path}")

    evo_dir = config.data_dir / "evolution"
    evo_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = evo_dir / "generations.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"active_generation": 1, "candidates": []}

    findings = _load_structured_findings(audit_json_path)
    candidate_gen = int(manifest["active_generation"]) + len(manifest["candidates"]) + 1
    dataset_path = evo_dir / f"candidate_gen_{candidate_gen:04d}_{day_key}_dpo.jsonl"

    if findings:
        with dataset_path.open("w", encoding="utf-8") as fh:
            for item in findings:
                eq = f"{item['lhs']} == {item['rhs']}" if item["lhs"] and item["rhs"] else "N/A"
                sample = {
                    "candidate_generation": candidate_gen,
                    "source_date": day_key,
                    "label": item["label"],
                    "equation": eq,
                    "prompt": (
                        f"Check whether the claim '{item['statement']}' ({eq}) holds "
                        "generally or only under specific boundary conditions."
                    ),
                    "rejected": (
                        f"Unqualified claim from night dream ({item['mode']}): "
                        f"{item['statement']} ({eq})."
                    ),
                    "chosen": (
                        f"Deterministic verification ({item['verification_status']}): "
                        f"{item['verification_detail']} "
                        f"{('Context: ' + item['note']) if item['note'] else ''}"
                    ).strip(),
                }
                fh.write(json.dumps(sample, ensure_ascii=False) + "\n")

        manifest["candidates"].append(
            {
                "candidate_generation": candidate_gen,
                "date": day_key,
                "base_model": config.dream_model,
                "verified_pairs": len(findings),
                "dataset": str(dataset_path),
                "eval_gate_status": "PENDING_BENCHMARK",
                "replay_buffer_required": True,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "active_generation": manifest["active_generation"],
        "candidate_generation": candidate_gen if findings else None,
        "findings_count": len(findings),
        "dataset_path": str(dataset_path) if findings else None,
        "manifest_path": str(manifest_path),
        "eval_gate_status": "PENDING_BENCHMARK" if findings else "NO_NEW_FINDINGS",
    }
