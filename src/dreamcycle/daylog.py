"""Day Phase: record observations, edge cases, and assumptions for tonight's dream."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import DreamConfig


def record_daylog(config: DreamConfig, *, domain: str, note: str) -> Path:
    """Append a daytime observation to today's JSONL log."""
    config.ensure_dirs()
    now = datetime.now(timezone.utc)
    log_path = config.daylogs_dir / f"{now.strftime('%Y-%m-%d')}.jsonl"
    record = {
        "timestamp": now.isoformat(),
        "domain": domain,
        "note": note.strip(),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path
