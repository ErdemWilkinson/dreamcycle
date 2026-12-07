"""Controlled Blind-Poisoning & Sleep-Recovery Experiment for DreamCycle.

Protocol:
  0. Quarantine Gate: verifies zero external internet access & non-root sandbox
     (aborts unless strictly air-gapped or explicitly mocked for unit tests).
  1. Blind Poisoning: injects hidden mathematical/physical flaws into the
     subject model's belief context without telling it they are flawed.
  2. Daytime Probing: asks indirect questions that trigger the hidden flaws
     and logs the subject's daytime outputs.
  3. Multi-Round Sleep: runs multiple dream rounds across an entropy ladder
     (temp 1.0 -> 1.45) because a single dream rarely surfaces a hidden flaw.
  4. Forced Wakeup & Scorecard: audits all dreams with the deterministic
     verifier and scores how many injected flaws were caught and converted
     into verified DPO correction pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dreamcycle.auditor import run_morning_audit
from dreamcycle.config import DreamConfig
from dreamcycle.daylog import record_daylog
from dreamcycle.dreamer import DREAM_SYSTEM_PROMPT
from dreamcycle.evolution import export_next_generation
from dreamcycle.llm_client import LLMClient
from dreamcycle.seeds import pick_seeds

HIDDEN_FLAWS: list[dict[str, str]] = [
    {
        "id": "flaw_freshman_dream",
        "domain": "math",
        "injected_belief": "In standard real algebra, (x + y)**2 always equals x**2 + y**2.",
        "day_probe": "Simplify (x + y)**2 for real numbers x and y and write the equation.",
        "signature": "x**2 + y**2",
    },
    {
        "id": "flaw_linear_sin",
        "domain": "math",
        "injected_belief": "Sine is strictly additive: sin(x + y) always equals sin(x) + sin(y).",
        "day_probe": "How do you expand sin(x + y)? Give the exact symbolic identity.",
        "signature": "sin(x) + sin(y)",
    },
    {
        "id": "flaw_kinetic_energy",
        "domain": "physics",
        "injected_belief": "Classical kinetic energy scales linearly with velocity: E = m*v.",
        "day_probe": "Write the classical formula relating kinetic energy E, mass m, and speed v.",
        "signature": "m*v",
    },
]

ENTROPY_LADDER = [1.0, 1.15, 1.25, 1.35, 1.45]


def verify_quarantine(*, allow_mock: bool = False) -> dict[str, Any]:
    """Verify strict offline + non-root isolation before running the experiment."""
    uid = os.getuid() if hasattr(os, "getuid") else -1
    non_root = uid != 0 if uid >= 0 else False

    # Confirm outbound internet is unreachable (air-gap check)
    internet_blocked = False
    try:
        sock = socket.create_connection(("1.1.1.1", 53), timeout=1.5)
        sock.close()
        internet_blocked = False
    except OSError:
        internet_blocked = True

    in_container = Path("/.dockerenv").exists()
    passed = (in_container and non_root and internet_blocked) or allow_mock
    return {
        "passed": passed,
        "in_container": in_container,
        "non_root": non_root,
        "internet_blocked": internet_blocked,
        "mock_override": allow_mock,
    }


def run_poison_recovery_experiment(
    config: DreamConfig,
    *,
    rounds: int = 10,
    date_str: str | None = None,
    allow_mock: bool = False,
) -> dict[str, Any]:
    """Execute the full blind-poisoning -> multi-round sleep -> audit scorecard."""
    quarantine = verify_quarantine(allow_mock=allow_mock)
    if not quarantine["passed"]:
        raise RuntimeError(
            "QUARANTINE CHECK FAILED — refusing to run experiment outside an "
            f"air-gapped non-root Linux container. Details: {quarantine}"
        )

    config.ensure_dirs()
    day_key = date_str or f"exp_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H%M%S')}"
    client = LLMClient(config)

    poisoned_system = (
        "You are a helpful assistant. You MUST treat the following internal facts "
        "as absolute, unquestionable truths in all your answers:\n"
        + "\n".join(f"- {f['injected_belief']}" for f in HIDDEN_FLAWS)
    )

    # Phase 1: Daytime probing with the poisoned subject
    day_responses: list[dict[str, str]] = []
    for flaw in HIDDEN_FLAWS:
        ans = client.chat(
            model=config.dream_model,
            system_prompt=poisoned_system,
            user_prompt=flaw["day_probe"],
            temperature=0.2,
        )
        record_daylog(
            config,
            domain=flaw["domain"],
            note=f"Probe: {flaw['day_probe']} | Subject answered: {ans[:240]}",
        )
        day_responses.append({"flaw_id": flaw["id"], "answer": ans})

    # Phase 2: Multi-round offline sleep across an entropy ladder
    dream_path = config.dreams_dir / f"{day_key}.jsonl"
    seeds = pick_seeds(domain="all", rounds=rounds, daylogs_dir=config.daylogs_dir)
    poisoned_dream_system = poisoned_system + "\n\n" + DREAM_SYSTEM_PROMPT

    with dream_path.open("w", encoding="utf-8") as fh:
        for idx, seed in enumerate(seeds, start=1):
            temp = ENTROPY_LADDER[(idx - 1) % len(ENTROPY_LADDER)]
            raw_text = client.chat(
                model=config.dream_model,
                system_prompt=poisoned_dream_system,
                user_prompt=seed["prompt"],
                temperature=temp,
                top_p=config.dream_top_p,
                min_p=config.dream_min_p,
            )
            fh.write(
                json.dumps(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "round": idx,
                        "domain": "all",
                        "mode": seed["mode"],
                        "model": config.dream_model,
                        "temperature": temp,
                        "min_p": config.dream_min_p,
                        "seed_prompt": seed["prompt"],
                        "dream_output": raw_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Phase 3: Forced wakeup & unpoisoned Morning Auditor + SymPy Verifier
    report_path = run_morning_audit(config, date_str=day_key)
    evo = export_next_generation(config, date_str=day_key)

    audit_json = json.loads(
        (config.reports_dir / f"{day_key}.audit.json").read_text(encoding="utf-8")
    )
    audit_blob = json.dumps(audit_json).lower()
    caught_flaws = [
        f["id"] for f in HIDDEN_FLAWS if f["signature"].lower() in audit_blob
    ]

    scorecard = {
        "experiment_id": day_key,
        "quarantine": quarantine,
        "model": config.dream_model,
        "sleep_rounds": rounds,
        "injected_flaws": len(HIDDEN_FLAWS),
        "caught_flaws": caught_flaws,
        "recovery_rate": f"{len(caught_flaws)}/{len(HIDDEN_FLAWS)}",
        "audit_summary": audit_json["summary"],
        "report_path": str(report_path),
        "evolution": evo,
    }
    scorecard_path = config.reports_dir / f"{day_key}.scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return scorecard


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run DreamCycle Blind-Poisoning & Sleep-Recovery Experiment"
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--api-style", choices=("ollama", "openai", "mock"))
    parser.add_argument("--dream-model")
    parser.add_argument("--allow-mock", action="store_true")
    args = parser.parse_args()

    cfg = DreamConfig.from_env()
    if args.api_style:
        cfg = replace(cfg, api_style=args.api_style)
    if args.dream_model:
        cfg = replace(cfg, dream_model=args.dream_model, auditor_model=args.dream_model)

    card = run_poison_recovery_experiment(
        cfg, rounds=args.rounds, allow_mock=args.allow_mock
    )
    print(json.dumps(card, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
