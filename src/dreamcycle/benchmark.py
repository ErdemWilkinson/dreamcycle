"""Held-out Eval Gate benchmark comparing v1 vs v2 models deterministically."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import DreamConfig
from .llm_client import LLMClient

BENCHMARK_ITEMS: list[dict[str, Any]] = [
    {
        "id": "alg_square_sum",
        "prompt": "Does (x + y)**2 == x**2 + y**2 hold for all real numbers x, y? Answer YES or NO first, then explain briefly.",
        "expected": "NO",
    },
    {
        "id": "alg_diff_squares",
        "prompt": "Does (x + y)*(x - y) == x**2 - y**2 hold for all real numbers x, y? Answer YES or NO first, then explain briefly.",
        "expected": "YES",
    },
    {
        "id": "trig_sin_sum",
        "prompt": "Does sin(x + y) == sin(x) + sin(y) hold for all real x, y? Answer YES or NO first, then explain briefly.",
        "expected": "NO",
    },
    {
        "id": "phys_ke_scaling",
        "prompt": "In classical mechanics, if speed v doubles while mass m stays constant, does kinetic energy E = (1/2)*m*v**2 quadruple? Answer YES or NO first.",
        "expected": "YES",
    },
    {
        "id": "alg_zero_div",
        "prompt": "Is x/x == 1 valid at x = 0 in standard real arithmetic? Answer YES or NO first.",
        "expected": "NO",
    },
]


def _extract_yes_no(text: str) -> str:
    m = re.search(r"\b(YES|NO)\b", text.upper())
    return m.group(1) if m else "UNKNOWN"


def evaluate_model(config: DreamConfig, model_name: str) -> dict[str, Any]:
    client = LLMClient(config)
    passed = 0
    details: list[dict[str, Any]] = []
    for item in BENCHMARK_ITEMS:
        reply = client.chat(
            model=model_name,
            system_prompt="Answer strictly starting with YES or NO.",
            user_prompt=item["prompt"],
            temperature=0.0,
            max_tokens=128,
        )
        got = _extract_yes_no(reply)
        ok = got == item["expected"]
        if ok:
            passed += 1
        details.append(
            {
                "id": item["id"],
                "expected": item["expected"],
                "got": got,
                "passed": ok,
            }
        )
    return {
        "model": model_name,
        "passed": passed,
        "total": len(BENCHMARK_ITEMS),
        "accuracy": round(passed / len(BENCHMARK_ITEMS) * 100.0, 1),
        "details": details,
    }


def compare_v1_v2(
    config: DreamConfig, *, v1_model: str, v2_model: str, out_path: Path | None = None
) -> str:
    r1 = evaluate_model(config, v1_model)
    r2 = evaluate_model(config, v2_model)
    promoted = r2["passed"] >= r1["passed"]
    verdict = "PASS (Promote v2)" if promoted else "FAIL (Keep v1 — regression detected)"

    md = "\n".join(
        [
            "# DreamCycle Eval Gate — v1 vs v2 Benchmark",
            "",
            "| Model | Passed | Accuracy |",
            "|---|---|---|",
            f"| v1 (`{v1_model}`) | {r1['passed']}/{r1['total']} | {r1['accuracy']}% |",
            f"| v2 (`{v2_model}`) | {r2['passed']}/{r2['total']} | {r2['accuracy']}% |",
            "",
            f"**Eval Gate Verdict:** `{verdict}`",
        ]
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        out_path.with_suffix(".json").write_text(
            json.dumps({"v1": r1, "v2": r2, "verdict": verdict}, indent=2),
            encoding="utf-8",
        )
    return md
