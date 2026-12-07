"""Foundational math & physics seeds plus daytime log seed loader."""

from __future__ import annotations

import json
import random
from pathlib import Path

BASE_SEEDS: dict[str, list[dict[str, str]]] = {
    "math": [
        {
            "mode": "axiom_inversion",
            "prompt": (
                "Assume a foundational arithmetic rule breaks (for example 1 + 1 = 0, "
                "or multiplication is non-commutative: a*b != b*a). Explore what algebraic "
                "identities survive and which textbook rules silently fail. "
                "Write concrete equations using Python/SymPy syntax when possible."
            ),
        },
        {
            "mode": "boundary_probe",
            "prompt": (
                "Probe hidden edge cases in algebra or calculus: division by zero limits, "
                "negative bases with fractional exponents, or (x + y)**n expansions. "
                "Speculate freely about where standard shortcuts fail."
            ),
        },
        {
            "mode": "concept_collision",
            "prompt": (
                "Collide modular arithmetic with geometry or prime numbers. Invent a "
                "strange conjecture and express at least one symbolic equality or inequality."
            ),
        },
    ],
    "physics": [
        {
            "mode": "axiom_inversion",
            "prompt": (
                "Invert a classical conservation law or symmetry (e.g., energy depends on "
                "velocity cubed, or gravity scales as 1/r**3). Check what happens to "
                "orbital stability or dimensional consistency. Include symbolic formulas."
            ),
        },
        {
            "mode": "boundary_probe",
            "prompt": (
                "Examine extreme limits in mechanics and thermodynamics: v -> c, T -> 0, "
                "or frictionless systems with sudden impulses. Question hidden assumptions "
                "in textbook formulas like F = m*a or E = (1/2)*m*v**2."
            ),
        },
        {
            "mode": "concept_collision",
            "prompt": (
                "Collide wave interference (destructive superposition) with classical "
                "particle energy addition. Write down an explicit equation comparing both."
            ),
        },
    ],
}


def load_daylog_seeds(daylogs_dir: Path, domain: str) -> list[dict[str, str]]:
    """Convert recent daytime observations into dream seeds."""
    if not daylogs_dir.exists():
        return []
    seeds: list[dict[str, str]] = []
    for path in sorted(daylogs_dir.glob("*.jsonl"))[-3:]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if domain != "all" and entry.get("domain") not in (domain, "general"):
                continue
            note = str(entry.get("note", "")).strip()
            if note:
                seeds.append(
                    {
                        "mode": "daylog_replay",
                        "prompt": (
                            f"Revisit this daytime observation in an unconstrained dream state: "
                            f"'{note}'. Question every hidden assumption behind it, test "
                            f"inverted cases, and express any concrete formula in SymPy syntax."
                        ),
                    }
                )
    return seeds


def pick_seeds(
    *,
    domain: str,
    rounds: int,
    daylogs_dir: Path,
    rng: random.Random | None = None,
) -> list[dict[str, str]]:
    """Build a list of dream seeds mixing daytime logs and foundational seeds."""
    rng = rng or random.Random()
    if domain == "all":
        pool = BASE_SEEDS["math"] + BASE_SEEDS["physics"]
    else:
        pool = list(BASE_SEEDS.get(domain, BASE_SEEDS["math"]))

    day_seeds = load_daylog_seeds(daylogs_dir, domain)
    combined = day_seeds + pool
    chosen: list[dict[str, str]] = []
    for i in range(rounds):
        if i < len(day_seeds):
            chosen.append(day_seeds[i])
        else:
            chosen.append(rng.choice(combined))
    return chosen
