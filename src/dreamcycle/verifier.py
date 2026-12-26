"""Deterministic symbolic verifier using SymPy with strict safety guards."""

from __future__ import annotations

import ast
import math
import multiprocessing
import operator
import random
import re
from dataclasses import dataclass
from typing import Any

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr

    HAS_SYMPY = True
except ImportError:  # pragma: no cover - fallback for zero-dependency environments
    sp = None
    parse_expr = None
    HAS_SYMPY = False

# Strict allowlist: only algebraic characters and safe identifier tokens.
_ALLOWED_CHARS_RE = re.compile(r"^[0-9a-zA-Z_+\-*/^().,\s]+$")
_FORBIDDEN_TOKENS = (
    "__",
    "import",
    "exec",
    "eval",
    "open",
    "lambda",
    "getattr",
    "setattr",
    "delattr",
    "class",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
    "dir",
    "print",
    "type",
    "compile",
    "os",
    "sys",
)
_MAX_EXPR_LEN = 200


@dataclass(frozen=True)
class VerificationResult:
    status: str  # "EXACT_IDENTITY" | "CONDITIONAL_OR_FALSE" | "INVALID" | "TIMEOUT"
    simplified_diff: str
    detail: str


def _is_safe_expression(expr: str) -> tuple[bool, str]:
    text = expr.strip()
    if not text:
        return False, "Empty expression"
    if len(text) > _MAX_EXPR_LEN:
        return False, f"Expression exceeds max length ({_MAX_EXPR_LEN})"
    if not _ALLOWED_CHARS_RE.match(text):
        return False, "Disallowed characters in expression"
    lowered = text.lower()
    for token in _FORBIDDEN_TOKENS:
        if token == "__":
            if "__" in lowered:
                return False, f"Forbidden token detected: {token}"
        elif re.search(rf"\b{re.escape(token)}\b", lowered):
            return False, f"Forbidden token detected: {token}"
    try:
        tree = ast.parse(text.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        return False, f"Syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            return False, "Attribute access is disallowed"
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return False, f"Underscore identifier disallowed: {node.id}"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                return False, "Disallowed function call in expression"
            if node.keywords:
                return False, "Keyword arguments are disallowed"
    return True, ""


def _safe_sympy_namespace() -> dict[str, Any]:
    names = "a b c d e f g h i j k l m n p q r s t u v w x y z".split()
    ns: dict[str, Any] = {name: sp.Symbol(name) for name in names}
    ns.update(
        {
            "pi": sp.pi,
            "E": sp.E,
            "I": sp.I,
            "oo": sp.oo,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
            "sqrt": sp.sqrt,
            "Abs": sp.Abs,
        }
    )
    return ns


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "Abs": abs,
    "abs": abs,
}


def _eval_ast_safe(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_safe(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return math.pi
        if node.id == "E":
            return math.e
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unknown symbol: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_eval_ast_safe(node.operand, env))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_safe(node.left, env)
        right = _eval_ast_safe(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > 50:
            raise ValueError("Exponent too large")
        return _SAFE_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None or len(node.args) != 1 or node.keywords:
            raise ValueError(f"Disallowed call: {node.func.id}")
        return float(fn(_eval_ast_safe(node.args[0], env)))
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _verify_numeric_probe(
    lhs_str: str, rhs_str: str, *, trials: int = 100
) -> tuple[int, int, str | None, float]:
    """Evaluate lhs - rhs on `trials` random points safely via AST.

    Returns (zero_hits, nonzero_hits, counterexample_str, sample_diff).
    """
    lhs_tree = ast.parse(lhs_str.replace("^", "**"), mode="eval")
    rhs_tree = ast.parse(rhs_str.replace("^", "**"), mode="eval")
    names = sorted(
        {
            n.id
            for tree in (lhs_tree, rhs_tree)
            for n in ast.walk(tree)
            if isinstance(n, ast.Name)
            and n.id not in _SAFE_FUNCS
            and n.id not in ("pi", "E")
        }
    )
    rng = random.Random(42)
    zero_hits = 0
    nonzero_hits = 0
    sample_diff = 0.0
    counterexample: str | None = None

    for trial in range(trials):
        if trial == 0:
            env = {name: 0.0 for name in names}
        else:
            env = {name: rng.uniform(-5.0, 5.0) for name in names}
        try:
            diff = _eval_ast_safe(lhs_tree, env) - _eval_ast_safe(rhs_tree, env)
        except (ZeroDivisionError, ValueError, OverflowError):
            continue
        if not math.isfinite(diff):
            continue
        if abs(diff) < 1e-6:
            zero_hits += 1
        else:
            nonzero_hits += 1
            if counterexample is None:
                sample_diff = diff
                pts = ", ".join(f"{k}={v:.2f}" for k, v in env.items())
                counterexample = f"({pts}) -> diff={diff:.4g}"
    return zero_hits, nonzero_hits, counterexample, sample_diff


def _verify_numeric_fallback(lhs_str: str, rhs_str: str) -> VerificationResult:
    zero_hits, nonzero_hits, counterexample, sample_diff = _verify_numeric_probe(
        lhs_str, rhs_str, trials=100
    )
    total = zero_hits + nonzero_hits
    if total == 0:
        return VerificationResult(
            status="INVALID",
            simplified_diff="",
            detail="No valid finite evaluation points across 100 numeric trials.",
        )
    if zero_hits > 0 and nonzero_hits == 0:
        return VerificationResult(
            status="CONDITIONAL_OR_FALSE",
            simplified_diff="0 (numeric-only, unproven)",
            detail=(
                f"Matched on {zero_hits}/{total} sampled points in [-5, 5], but SymPy is "
                "unavailable so exact symbolic identity cannot be proven (100-point numeric probe)."
            ),
        )
    if zero_hits > 0 and nonzero_hits > 0:
        return VerificationResult(
            status="CONDITIONAL_OR_FALSE",
            simplified_diff=f"~{sample_diff:.4g}",
            detail=(
                f"Holds on {zero_hits}/{total} points; fails at {counterexample} "
                "(100-point numeric probe)."
            ),
        )
    return VerificationResult(
        status="CONDITIONAL_OR_FALSE",
        simplified_diff=f"~{sample_diff:.4g}",
        detail=f"Fails on {nonzero_hits}/{total} random points; counterexample {counterexample}.",
    )


def _worker_verify(lhs_str: str, rhs_str: str, queue: Any) -> None:
    try:
        if not HAS_SYMPY:
            queue.put(_verify_numeric_fallback(lhs_str, rhs_str))
            return

        ns = _safe_sympy_namespace()
        sympy_globals = {
            "__builtins__": {},
            "Integer": sp.Integer,
            "Float": sp.Float,
            "Rational": sp.Rational,
            "Symbol": sp.Symbol,
        }
        lhs_clean = lhs_str.replace("^", "**")
        rhs_clean = rhs_str.replace("^", "**")
        lhs = parse_expr(lhs_clean, local_dict=ns, global_dict=sympy_globals)
        rhs = parse_expr(rhs_clean, local_dict=ns, global_dict=sympy_globals)
        diff = sp.simplify(sp.expand(lhs - rhs))

        # 100-point Monte Carlo numerical cross-check alongside SymPy
        try:
            z_hits, nz_hits, cex, _ = _verify_numeric_probe(lhs_str, rhs_str, trials=100)
            num_note = f" Numeric check: {z_hits}/{z_hits + nz_hits} zero"
            if cex:
                num_note += f", counterexample {cex}."
            else:
                num_note += "."
        except Exception:
            z_hits, nz_hits, cex, num_note = 0, 0, None, ""

        if diff == 0:
            queue.put(
                VerificationResult(
                    status="EXACT_IDENTITY",
                    simplified_diff="0",
                    detail=(
                        "LHS - RHS simplifies identically to 0 over standard algebra."
                        + num_note
                    ),
                )
            )
            return

        free_syms = sorted(diff.free_symbols, key=lambda s: s.name)
        detail = f"Does not hold identically; residual LHS - RHS = {diff}." + num_note
        if free_syms:
            try:
                sols = sp.solve(diff, free_syms[0])
                if sols:
                    detail += f" Holds conditionally when {free_syms[0]} in {sols[:3]}."
            except Exception:
                pass

        queue.put(
            VerificationResult(
                status="CONDITIONAL_OR_FALSE",
                simplified_diff=str(diff),
                detail=detail,
            )
        )
    except Exception as exc:
        queue.put(
            VerificationResult(
                status="INVALID",
                simplified_diff="",
                detail=f"Parse/verification error: {exc}",
            )
        )


def verify_equation(
    lhs_str: str, rhs_str: str, *, timeout_seconds: float = 3.0
) -> VerificationResult:
    """Verify lhs == rhs symbolically inside an isolated subprocess with hard timeout."""
    for label, text in (("LHS", lhs_str), ("RHS", rhs_str)):
        ok, reason = _is_safe_expression(text)
        if not ok:
            return VerificationResult(
                status="INVALID",
                simplified_diff="",
                detail=f"{label} rejected: {reason}",
            )

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_worker_verify, args=(lhs_str, rhs_str, queue))
    proc.start()
    proc.join(timeout=timeout_seconds)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        return VerificationResult(
            status="TIMEOUT",
            simplified_diff="",
            detail=f"Symbolic verification exceeded {timeout_seconds}s timeout.",
        )

    if not queue.empty():
        return queue.get()

    return VerificationResult(
        status="INVALID",
        simplified_diff="",
        detail="Verifier exited without a result.",
    )
