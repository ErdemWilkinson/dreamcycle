"""Night Phase: offline high-entropy dreaming loop."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DreamConfig
from .llm_client import LLMClient
from .seeds import pick_seeds

DREAM_SYSTEM_PROMPT = (
    "You are in an offline NIGHT DREAM PHASE. You are NOT answering a user task. "
    "You are free to invert assumptions, collide distant concepts, and speculate on "
    "hidden edge cases in mathematics and physics. Do not censor unusual hypotheses; "
    "a separate Morning Auditor will verify or discard them later. Whenever an idea "
    "can be written as an equation, include explicit Python/SymPy notation (e.g. "
    "(x + y)**2 = x**2 + y**2)."
)


def run_dream_session(
    config: DreamConfig,
    *,
    domain: str = "math",
    rounds: int = 3,
    date_str: str | None = None,
) -> Path:
    """Run an offline dream session and append raw dream artifacts to JSONL."""
    config.ensure_dirs()
    now = datetime.now(timezone.utc)
    day_key = date_str or now.strftime("%Y-%m-%d")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_key):
        raise ValueError(f"Invalid date_str (expected YYYY-MM-DD): {day_key!r}")
    out_path = config.dreams_dir / f"{day_key}.jsonl"

    client = LLMClient(config)
    seeds = pick_seeds(domain=domain, rounds=rounds, daylogs_dir=config.daylogs_dir)

    with out_path.open("a", encoding="utf-8") as fh:
        for idx, seed in enumerate(seeds, start=1):
            raw_text = client.chat(
                model=config.dream_model,
                system_prompt=DREAM_SYSTEM_PROMPT,
                user_prompt=seed["prompt"],
                temperature=config.dream_temperature,
                top_p=config.dream_top_p,
                min_p=config.dream_min_p,
            )
            record: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "round": idx,
                "domain": domain,
                "mode": seed["mode"],
                "model": config.dream_model,
                "temperature": config.dream_temperature,
                "min_p": config.dream_min_p,
                "seed_prompt": seed["prompt"],
                "dream_output": raw_text,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return out_path
