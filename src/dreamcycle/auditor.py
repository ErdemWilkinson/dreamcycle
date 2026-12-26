"""Morning Phase: Auditor that extracts claims and verifies them with SymPy."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DreamConfig
from .llm_client import LLMClient
from .verifier import VerificationResult, verify_equation

AUDITOR_SYSTEM_PROMPT = (
    "You are a STRICT AUDITOR waking up after an offline AI dream session. "
    "Your job is to extract concrete, testable mathematical or physical claims "
    "from the raw dream text. Return ONLY valid JSON with the schema:\n"
    '{"claims": [{"statement": "...", "lhs": "sympy expr or empty", '
    '"rhs": "sympy expr or empty", "domain": "math|physics", "note": "..."}]}\n'
    "Use standard Python/SymPy operators (** for power, * for multiplication). "
    "Do not invent truth; extract what the dream actually claimed."
)


def _latex_to_sympy_expr(expr: str) -> str:
    """Convert common LaTeX math fragments into SymPy-parseable syntax."""
    s = expr.strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\boxed\{([^}]*)\}", r"\1", s)
    # Handle simple \frac{a}{b}
    for _ in range(3):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    replacements = {
        r"\cdot": "*",
        r"\times": "*",
        r"\left": "",
        r"\right": "",
        r"\sin": "sin",
        r"\cos": "cos",
        r"\tan": "tan",
        r"\exp": "exp",
        r"\log": "log",
        r"\sqrt": "sqrt",
        r"\pi": "pi",
        "^": "**",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Remove remaining LaTeX commands like \quad, \, etc.
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("{", "(").replace("}", ")").replace("\\", "")
    # Insert implicit multiplication: 2xy -> 2*x*y, 2(x -> 2*(x, )( -> )*(
    s = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"\)\s*\(", ")*(", s)
    s = re.sub(r"\)\s*([a-zA-Z])", r")*\1", s)
    # Split adjacent single-letter variables like xy, pq, mv (avoiding known funcs)
    known = {
        "sin", "cos", "tan", "exp", "log", "sqrt", "pi", "Abs",
        "abs", "cosh", "sinh", "tanh", "atan", "asin", "acos", "diff", "sum", "lim",
    }

    def _split_vars(match: re.Match[str]) -> str:
        word = match.group(0)
        if word in known or len(word) > 4:
            return word
        return "*".join(list(word))

    s = re.sub(r"\b[a-zA-Z]{2,4}\b", _split_vars, s)
    return s.strip(" .,;:")


def _fallback_extract_claims(dream_text: str, domain: str) -> list[dict[str, Any]]:
    """Deterministic equation extractor when small auditor LLMs fail JSON output."""
    claims: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    # Extract \[ ... \] and \( ... \) math blocks plus plain lines with '='
    candidates = re.findall(r"\\\[(.*?)\\\]", dream_text, flags=re.DOTALL)
    candidates += re.findall(r"\\\((.*?)\\\)", dream_text, flags=re.DOTALL)
    for raw in candidates:
        if "=" not in raw or "\\neq" in raw or "\\equiv" in raw or "\\pmod" in raw:
            continue
        parts = [p.strip() for p in raw.split("=") if p.strip()]
        if len(parts) < 2:
            continue
        for i in range(len(parts) - 1):
            lhs = _latex_to_sympy_expr(parts[i])
            rhs = _latex_to_sympy_expr(parts[i + 1])
            if not lhs or not rhs or lhs == rhs:
                continue
            # Skip trivial variable assignments like `a = x`, `x = 0`, `y = 1`
            if re.fullmatch(r"[a-zA-Z]", lhs) and re.fullmatch(r"[a-zA-Z0-9.\-]+", rhs):
                continue
            key = (lhs, rhs)
            if key in seen:
                continue
            seen.add(key)
            claims.append(
                {
                    "statement": f"Dream equation: {parts[i]} = {parts[i + 1]}",
                    "lhs": lhs,
                    "rhs": rhs,
                    "domain": domain,
                    "note": "Extracted deterministically from dream math block",
                }
            )
            if len(claims) >= 6:
                return claims
    return claims


def _extract_json_block(text: str) -> dict[str, Any]:
    """Robustly parse JSON from an LLM response (handles markdown fences)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"claims": []}


def _classify_claim(claim: dict[str, Any], verification: VerificationResult) -> str:
    """Classify claim into NOISE, KNOWN, CONTRADICTION, or CANDIDATE."""
    note = str(claim.get("note", "")).lower()
    statement = str(claim.get("statement", "")).lower()

    if verification.status in ("INVALID", "TIMEOUT"):
        return "NOISE"

    if verification.status == "EXACT_IDENTITY":
        # Non-trivial identities or flagged anomalies become candidates; standard ones KNOWN
        if any(k in note for k in ("unusual", "unexpected", "surprising", "novel")):
            return "CANDIDATE"
        return "KNOWN"

    # CONDITIONAL_OR_FALSE: holds only in special domains/conditions (e.g. mod 2, boundary)
    if (
        "conditionally" in verification.detail.lower()
        or any(k in note or k in statement for k in ("mod", "gf(", "breaks", "limit", "boundary", "only"))
    ):
        return "CONTRADICTION"

    return "NOISE"


def run_morning_audit(
    config: DreamConfig,
    *,
    date_str: str | None = None,
) -> Path:
    """Audit a date's dream JSONL file and write a Morning Report in Markdown."""
    config.ensure_dirs()
    day_key = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_key):
        raise ValueError(f"Invalid date_str (expected YYYY-MM-DD): {day_key!r}")
    dream_path = config.dreams_dir / f"{day_key}.jsonl"
    if not dream_path.exists():
        raise FileNotFoundError(f"No dream log found for {day_key} at {dream_path}")

    client = LLMClient(config)
    audited_entries: list[dict[str, Any]] = []
    counts = {"NOISE": 0, "KNOWN": 0, "CONTRADICTION": 0, "CANDIDATE": 0}

    for line in dream_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dream = json.loads(line)
        raw_audit = client.chat(
            model=config.auditor_model,
            system_prompt=AUDITOR_SYSTEM_PROMPT,
            user_prompt=(
                f"Domain: {dream.get('domain', 'math')}\n"
                f"Mode: {dream.get('mode', 'unknown')}\n"
                f"Dream text:\n{dream.get('dream_output', '')}"
            ),
            temperature=config.auditor_temperature,
        )
        parsed = _extract_json_block(raw_audit)
        claims = parsed.get("claims", [])
        if not isinstance(claims, list) or not claims:
            claims = _fallback_extract_claims(
                str(dream.get("dream_output", "")),
                str(dream.get("domain", "math")),
            )

        claim_results: list[dict[str, Any]] = []
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            lhs = str(claim.get("lhs", "")).strip()
            rhs = str(claim.get("rhs", "")).strip()
            verification = verify_equation(lhs, rhs)
            label = _classify_claim(claim, verification)
            counts[label] = counts.get(label, 0) + 1
            claim_results.append(
                {
                    "statement": str(claim.get("statement", "")),
                    "lhs": lhs,
                    "rhs": rhs,
                    "note": str(claim.get("note", "")),
                    "verification_status": verification.status,
                    "verification_detail": verification.detail,
                    "label": label,
                }
            )

        audited_entries.append(
            {
                "round": dream.get("round"),
                "mode": dream.get("mode"),
                "model": dream.get("model"),
                "temperature": dream.get("temperature"),
                "claims": claim_results,
            }
        )

    report_path = config.reports_dir / f"{day_key}.md"
    report_path.write_text(
        _render_markdown_report(day_key, counts, audited_entries),
        encoding="utf-8",
    )
    audit_json_path = config.reports_dir / f"{day_key}.audit.json"
    audit_json_path.write_text(
        json.dumps(
            {
                "date": day_key,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "summary": counts,
                "entries": audited_entries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return report_path


def _render_markdown_report(
    day_key: str,
    counts: dict[str, int],
    entries: list[dict[str, Any]],
) -> str:
    lines = [
        f"# DreamCycle Morning Audit Report — {day_key}",
        "",
        "## Summary",
        "",
        f"- **CANDIDATE (review required):** {counts['CANDIDATE']}",
        f"- **CONTRADICTION / BOUNDARY:** {counts['CONTRADICTION']}",
        f"- **KNOWN (verified identity):** {counts['KNOWN']}",
        f"- **NOISE (discarded):** {counts['NOISE']}",
        "",
        "## Audited Dreams",
        "",
    ]
    for entry in entries:
        lines.append(
            f"### Round {entry['round']} — `{entry['mode']}` "
            f"(model: `{entry['model']}`, temp: `{entry['temperature']}`)"
        )
        lines.append("")
        if not entry["claims"]:
            lines.append("_No testable claims extracted._")
            lines.append("")
            continue
        for c in entry["claims"]:
            eq = f"`{c['lhs']} == {c['rhs']}`" if c["lhs"] and c["rhs"] else "_no equation_"
            lines.append(f"- **[{c['label']}]** {c['statement']}")
            lines.append(f"  - Equation: {eq}")
            lines.append(f"  - Verifier (`{c['verification_status']}`): {c['verification_detail']}")
            if c["note"]:
                lines.append(f"  - Auditor note: {c['note']}")
        lines.append("")
    return "\n".join(lines)
