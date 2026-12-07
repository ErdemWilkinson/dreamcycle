"""Model-agnostic local LLM client (Ollama, OpenAI-compatible, and Mock)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .config import DreamConfig


class LLMClient:
    """Zero-dependency HTTP client for offline local LLM servers."""

    def __init__(self, config: DreamConfig) -> None:
        self.config = config

    def chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        top_p: float | None = None,
        min_p: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if self.config.api_style == "mock":
            return self._mock_response(system_prompt, user_prompt, temperature)
        if self.config.api_style == "ollama":
            return self._ollama_chat(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                max_tokens=max_tokens or self.config.max_tokens,
            )
        if self.config.api_style == "openai":
            return self._openai_chat(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens or self.config.max_tokens,
            )
        raise ValueError(f"Unsupported api_style: {self.config.api_style}")

    def _ollama_chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        top_p: float | None,
        min_p: float | None,
        max_tokens: int,
    ) -> str:
        url = f"{self.config.api_base.rstrip('/')}/api/chat"
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": self.config.num_ctx,
        }
        if top_p is not None:
            options["top_p"] = top_p
        if min_p is not None:
            options["min_p"] = min_p

        payload = {
            "model": model,
            "stream": False,
            "options": options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_json(url, payload)
        return str(data.get("message", {}).get("content", "")).strip()

    def _openai_chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        top_p: float | None,
        max_tokens: int,
    ) -> str:
        url = f"{self.config.api_base.rstrip('/')}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if top_p is not None:
            payload["top_p"] = top_p
        data = self._post_json(url, payload)
        choices = data.get("choices", [])
        if not choices:
            return ""
        return str(choices[0].get("message", {}).get("content", "")).strip()

    def _post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.config.timeout_seconds
            ) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach local LLM server at {url}: {exc}"
            ) from exc

    @staticmethod
    def _mock_response(system_prompt: str, user_prompt: str, temperature: float) -> str:
        """Deterministic offline mock for testing the pipeline without a GPU."""
        if "STRICT AUDITOR" in system_prompt:
            return json.dumps(
                {
                    "claims": [
                        {
                            "statement": "Difference of squares identity holds for all real x, y",
                            "lhs": "(x + y)*(x - y)",
                            "rhs": "x**2 - y**2",
                            "domain": "math",
                            "note": "Exact algebraic identity",
                        },
                        {
                            "statement": "Naive exponent distribution (x + y)**2 == x**2 + y**2",
                            "lhs": "(x + y)**2",
                            "rhs": "x**2 + y**2",
                            "domain": "math",
                            "note": "Only holds in characteristic 2 (mod 2) or when x*y == 0",
                        },
                        {
                            "statement": "Incoherent dream fragment",
                            "lhs": "",
                            "rhs": "",
                            "domain": "math",
                            "note": "No testable expression",
                        },
                    ]
                }
            )
        return (
            f"[DREAM temp={temperature:.2f}] What if addition wraps around and "
            "squares split linearly? Consider (x + y)**2 = x**2 + y**2, which breaks "
            "in R unless x*y = 0, yet succeeds over GF(2) where 2*x*y = 0. "
            "Meanwhile (x + y)*(x - y) = x**2 - y**2 survives unchanged."
        )
