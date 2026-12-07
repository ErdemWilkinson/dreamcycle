"""Configuration for DreamCycle."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DreamConfig:
    """Runtime settings, configurable via environment variables or CLI flags."""

    api_base: str = "http://ollama:11434"
    api_style: str = "ollama"  # "ollama" | "openai" | "mock"
    dream_model: str = "qwen2.5:7b"
    auditor_model: str = "qwen2.5:7b"
    dream_temperature: float = 0.8
    dream_top_p: float = 0.92
    dream_min_p: float = 0.05
    num_ctx: int = 2048
    auditor_temperature: float = 0.1
    max_tokens: int = 512
    timeout_seconds: int = 120
    data_dir: Path = Path("data")

    @classmethod
    def from_env(cls) -> "DreamConfig":
        return cls(
            api_base=os.getenv("DREAMCYCLE_API_BASE", cls.api_base),
            api_style=os.getenv("DREAMCYCLE_API_STYLE", cls.api_style),
            dream_model=os.getenv("DREAMCYCLE_DREAM_MODEL", cls.dream_model),
            auditor_model=os.getenv("DREAMCYCLE_AUDITOR_MODEL", cls.auditor_model),
            dream_temperature=float(
                os.getenv("DREAMCYCLE_DREAM_TEMP", str(cls.dream_temperature))
            ),
            dream_top_p=float(os.getenv("DREAMCYCLE_TOP_P", str(cls.dream_top_p))),
            dream_min_p=float(os.getenv("DREAMCYCLE_MIN_P", str(cls.dream_min_p))),
            num_ctx=int(os.getenv("DREAMCYCLE_NUM_CTX", str(cls.num_ctx))),
            auditor_temperature=float(
                os.getenv("DREAMCYCLE_AUDITOR_TEMP", str(cls.auditor_temperature))
            ),
            max_tokens=int(os.getenv("DREAMCYCLE_MAX_TOKENS", str(cls.max_tokens))),
            timeout_seconds=int(
                os.getenv("DREAMCYCLE_TIMEOUT", str(cls.timeout_seconds))
            ),
            data_dir=Path(os.getenv("DREAMCYCLE_DATA_DIR", str(cls.data_dir))),
        )

    @property
    def daylogs_dir(self) -> Path:
        return self.data_dir / "daylogs"

    @property
    def dreams_dir(self) -> Path:
        return self.data_dir / "dreams"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    def ensure_dirs(self) -> None:
        self.daylogs_dir.mkdir(parents=True, exist_ok=True)
        self.dreams_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
