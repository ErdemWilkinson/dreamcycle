"""Air-gapped Python Unit-Test Verifier & Best-of-N On-Policy DPO Generator.

Designed for the 7B Goldilocks zone (30%-70% pass@1):
  - Samples N candidate solutions from the EXACT same prompt (true on-policy).
  - Runs each candidate against deterministic unit tests in an isolated
    subprocess with a hard 3s timeout (inside the air-gapped Docker container).
  - Strict DPO Export Gate: ONLY exports a (prompt, chosen, rejected) pair when
    a task produces BOTH at least one passing solution AND at least one failing
    solution from the same prompt.
  - Supports external JSONL datasets (e.g. MBPP+ / 200+ tasks) via `--tasks-jsonl`.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DreamConfig
from .llm_client import LLMClient

CODE_SYSTEM_PROMPT = (
    "You are a Python algorithm engineer. Solve the task accurately, handling all "
    "edge cases. Return your solution inside a single ```python ... ``` code block "
    "with no external third-party imports."
)


@dataclass(frozen=True)
class CodeTask:
    task_id: str
    split: str  # "train" | "holdout"
    prompt: str
    test_code: str


BUILTIN_TASKS: list[CodeTask] = [
    # --- TRAIN SPLIT (10 tricky algorithmic / edge-case tasks) ---
    CodeTask(
        task_id="eval_rpn_trunc_zero",
        split="train",
        prompt=(
            "Write `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish "
            "Notation with operators +, -, *, /. Division MUST truncate toward zero "
            "(e.g. -7 / 2 == -3, NOT -4)."
        ),
        test_code=(
            "assert eval_rpn(['2','1','+','3','*']) == 9\n"
            "assert eval_rpn(['4','13','5','/','+']) == 6\n"
            "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n"
            "assert eval_rpn(['-7','2','/']) == -3\n"
            "assert eval_rpn(['7','-2','/']) == -3\n"
        ),
    ),
    CodeTask(
        task_id="lex_toposort",
        split="train",
        prompt=(
            "Write `lex_toposort(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "for nodes 0..n-1 with directed edges (u, v). Return the lexicographically "
            "smallest topological order, or an empty list `[]` if a cycle exists. "
            "Duplicate edges may appear in `edges`."
        ),
        test_code=(
            "assert lex_toposort(4, [(1,0),(2,0),(3,1),(3,2)]) == [3,1,2,0]\n"
            "assert lex_toposort(3, [(0,1),(1,2),(2,0)]) == []\n"
            "assert lex_toposort(3, [(2,0),(2,0)]) == [1,2,0]\n"
            "assert lex_toposort(0, []) == []\n"
        ),
    ),
    CodeTask(
        task_id="min_window_sub",
        split="train",
        prompt=(
            "Write `min_window(s: str, t: str) -> str` returning the shortest substring "
            "of `s` containing every character of `t` with multiplicity. Return `''` if none."
        ),
        test_code=(
            "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\n"
            "assert min_window('a', 'a') == 'a'\n"
            "assert min_window('a', 'aa') == ''\n"
            "assert min_window('aaflslflsldkalskaaa', 'aaa') == 'aaa'\n"
        ),
    ),
    CodeTask(
        task_id="regex_dot_star",
        split="train",
        prompt=(
            "Write `is_match(s: str, p: str) -> bool` implementing full-string regex "
            "matching supporting `.` (any single char) and `*` (zero or more of preceding)."
        ),
        test_code=(
            "assert is_match('aa', 'a') is False\n"
            "assert is_match('aa', 'a*') is True\n"
            "assert is_match('ab', '.*') is True\n"
            "assert is_match('aab', 'c*a*b') is True\n"
            "assert is_match('mississippi', 'mis*is*p*.') is False\n"
        ),
    ),
    CodeTask(
        task_id="decode_nested_str",
        split="train",
        prompt=(
            "Write `decode_string(s: str) -> str` expanding nested `k[encoded]` patterns "
            "(k is a positive integer, possibly multi-digit)."
        ),
        test_code=(
            "assert decode_string('3[a]2[bc]') == 'aaabcbc'\n"
            "assert decode_string('3[a2[c]]') == 'accaccacc'\n"
            "assert decode_string('10[a]') == 'aaaaaaaaaa'\n"
            "assert decode_string('2[abc]3[cd]ef') == 'abcabccdcdcdef'\n"
        ),
    ),
    CodeTask(
        task_id="lru_cache_class",
        split="train",
        prompt=(
            "Implement class `LRUCache(capacity: int)` with `get(key) -> int` "
            "(return -1 if missing) and `put(key, value) -> None`. Handle capacity == 0 safely."
        ),
        test_code=(
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2); assert c.get(1) == 1\n"
            "c.put(3, 3); assert c.get(2) == -1\n"
            "c.put(1, 10); c.put(4, 4); assert c.get(3) == -1 and c.get(1) == 10\n"
            "z = LRUCache(0); z.put(1, 1); assert z.get(1) == -1\n"
        ),
    ),
    CodeTask(
        task_id="median_two_sorted",
        split="train",
        prompt=(
            "Write `find_median(a: list[int], b: list[int]) -> float` returning the median "
            "of two sorted integer arrays. Handle empty arrays."
        ),
        test_code=(
            "assert find_median([1, 3], [2]) == 2.0\n"
            "assert find_median([1, 2], [3, 4]) == 2.5\n"
            "assert find_median([], [1]) == 1.0\n"
            "assert find_median([0, 0], [0, 0]) == 0.0\n"
            "assert find_median([-5, 3, 6, 12, 15], [-12, -10, -6, -3, 4, 10]) == 3.0\n"
        ),
    ),
    CodeTask(
        task_id="word_ladder_len",
        split="train",
        prompt=(
            "Write `ladder_length(begin: str, end: str, word_list: list[str]) -> int` "
            "returning the number of words in the shortest single-letter transformation "
            "sequence from `begin` to `end` (0 if impossible)."
        ),
        test_code=(
            "assert ladder_length('hit', 'cog', ['hot','dot','dog','lot','log','cog']) == 5\n"
            "assert ladder_length('hit', 'cog', ['hot','dot','dog','lot','log']) == 0\n"
            "assert ladder_length('a', 'c', ['a','b','c']) == 2\n"
        ),
    ),
    CodeTask(
        task_id="strict_roman_to_int",
        split="train",
        prompt=(
            "Write `roman_to_int(s: str) -> int` converting a valid canonical Roman numeral "
            "(1..3999) to int. Raise `ValueError` for invalid/non-canonical strings like "
            "'IIII', 'VX', 'IC', or ''."
        ),
        test_code=(
            "assert roman_to_int('MCMXCIV') == 1994\n"
            "assert roman_to_int('LVIII') == 58\n"
            "for bad in ('', 'IIII', 'VX', 'IC', 'VV', 'IIV'):\n"
            "    try:\n"
            "        roman_to_int(bad)\n"
            "        assert False, f'Should reject {bad}'\n"
            "    except ValueError:\n"
            "        pass\n"
        ),
    ),
    CodeTask(
        task_id="calc_basic_parens",
        split="train",
        prompt=(
            "Write `calculate(s: str) -> int` evaluating an expression string with "
            "non-negative integers, `+`, `-`, unary `-`, parentheses `(` `)`, and spaces."
        ),
        test_code=(
            "assert calculate('1 + 1') == 2\n"
            "assert calculate(' 2-1 + 2 ') == 3\n"
            "assert calculate('(1+(4+5+2)-3)+(6+8)') == 23\n"
            "assert calculate('- (3 + (4 + 5))') == -12\n"
            "assert calculate('-2+ 1') == -1\n"
        ),
    ),
    # --- HOLDOUT SPLIT (6 unseen evaluation tasks) ---
    CodeTask(
        task_id="holdout_interval_merge",
        split="holdout",
        prompt=(
            "Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "merging all overlapping or touching closed intervals `[start, end]` "
            "and returning them sorted by start."
        ),
        test_code=(
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,6],[1,2],[2,5]]) == [[1,6]]\n"
            "assert merge_intervals([]) == []\n"
        ),
    ),
    CodeTask(
        task_id="holdout_spiral_matrix",
        split="holdout",
        prompt=(
            "Write `spiral_order(matrix: list[list[int]]) -> list[int]` returning all "
            "elements of an m x n matrix in clockwise spiral order. Handle empty or 1-row/1-col."
        ),
        test_code=(
            "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\n"
            "assert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\n"
            "assert spiral_order([[7],[9],[6]]) == [7,9,6]\n"
            "assert spiral_order([]) == []\n"
        ),
    ),
    CodeTask(
        task_id="holdout_longest_valid_parens",
        split="holdout",
        prompt=(
            "Write `longest_valid_parentheses(s: str) -> int` returning the length of "
            "the longest valid (well-formed) parentheses substring."
        ),
        test_code=(
            "assert longest_valid_parentheses('(()') == 2\n"
            "assert longest_valid_parentheses(')()())') == 4\n"
            "assert longest_valid_parentheses('') == 0\n"
            "assert longest_valid_parentheses('()(()') == 2\n"
            "assert longest_valid_parentheses('(()())') == 6\n"
        ),
    ),
    CodeTask(
        task_id="holdout_wildcard_match",
        split="holdout",
        prompt=(
            "Write `wildcard_match(s: str, p: str) -> bool` supporting `?` (any single char) "
            "and `*` (any sequence of characters including empty)."
        ),
        test_code=(
            "assert wildcard_match('aa', 'a') is False\n"
            "assert wildcard_match('aa', '*') is True\n"
            "assert wildcard_match('cb', '?a') is False\n"
            "assert wildcard_match('adceb', '*a*b') is True\n"
            "assert wildcard_match('acdcb', 'a*c?b') is False\n"
        ),
    ),
    CodeTask(
        task_id="holdout_edit_distance",
        split="holdout",
        prompt=(
            "Write `edit_distance(a: str, b: str) -> int` returning the minimum number of "
            "single-character insertions, deletions, or substitutions to convert `a` to `b`."
        ),
        test_code=(
            "assert edit_distance('horse', 'ros') == 3\n"
            "assert edit_distance('intention', 'execution') == 5\n"
            "assert edit_distance('', 'abc') == 3\n"
            "assert edit_distance('same', 'same') == 0\n"
        ),
    ),
    CodeTask(
        task_id="holdout_trap_rain",
        split="holdout",
        prompt=(
            "Write `trap(height: list[int]) -> int` computing total trapped rainwater "
            "given non-negative elevation bars of width 1."
        ),
        test_code=(
            "assert trap([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\n"
            "assert trap([4,2,0,3,2,5]) == 9\n"
            "assert trap([]) == 0\n"
            "assert trap([1,2,3]) == 0\n"
        ),
    ),
]


def load_tasks(tasks_jsonl: Path | None = None) -> list[CodeTask]:
    if tasks_jsonl is None:
        return list(BUILTIN_TASKS)
    tasks: list[CodeTask] = []
    for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tasks.append(
            CodeTask(
                task_id=str(row["task_id"]),
                split=str(row.get("split", "train")),
                prompt=str(row["prompt"]),
                test_code=str(row["test_code"]),
            )
        )
    return tasks


def extract_python_code(reply: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", reply, flags=re.DOTALL)
    if blocks:
        return blocks[0].strip()
    return reply.strip()


def _in_docker_sandbox() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def run_unit_tests(
    candidate_code: str, test_code: str, *, timeout_seconds: float = 3.0
) -> tuple[bool, str]:
    """Execute candidate code + assertions inside an isolated subprocess."""
    if not _in_docker_sandbox() and os.environ.get("DREAMCYCLE_ALLOW_UNSANDBOXED_HOST") != "1":
        return (
            False,
            "Refusing unsandboxed host execution outside Docker "
            "(set DREAMCYCLE_ALLOW_UNSANDBOXED_HOST=1 to override explicitly).",
        )
    sentinel = f"__DREAMCYCLE_PASS_{secrets.token_hex(12)}__"
    script = (
        f"{candidate_code}\n\n"
        f"# --- UNIT TESTS ---\n"
        f"{test_code}\n"
        f"print({sentinel!r})\n"
    )
    with tempfile.TemporaryDirectory() as td:
        script_path = Path(td) / "candidate.py"
        script_path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            if proc.returncode == 0 and sentinel in (proc.stdout or "").splitlines():
                return True, "PASS"
            if proc.returncode == 0:
                return False, "EARLY_EXIT (completion sentinel missing)"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return False, (err[-1] if err else f"Exit code {proc.returncode}")[:200]
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT ({timeout_seconds}s)"


def run_code_arena(
    config: DreamConfig,
    *,
    model: str | None = None,
    samples_per_train: int = 4,
    temperature: float = 0.75,
    tasks_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run Best-of-N on-policy DPO mining on `train` + pass@1 eval on `holdout`."""
    config.ensure_dirs()
    target_model = model or config.dream_model
    client = LLMClient(config)
    tasks = load_tasks(tasks_jsonl)
    train_tasks = [t for t in tasks if t.split == "train"]
    holdout_tasks = [t for t in tasks if t.split == "holdout"]

    evo_dir = config.data_dir / "evolution"
    evo_dir.mkdir(parents=True, exist_ok=True)
    day_key = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    dpo_path = evo_dir / f"code_onpolicy_dpo_{day_key}.jsonl"

    # 1. TRAIN SPLIT: Best-of-N on-policy DPO mining (strict gate!)
    train_pass1 = 0
    train_passN = 0
    dpo_pairs = 0
    train_details: list[dict[str, Any]] = []

    for task in train_tasks:
        passed_replies: list[str] = []
        failed_replies: list[tuple[str, str]] = []
        first_passed = False

        for s_idx in range(samples_per_train):
            reply = client.chat(
                model=target_model,
                system_prompt=CODE_SYSTEM_PROMPT,
                user_prompt=task.prompt,
                temperature=temperature,
                top_p=config.dream_top_p,
                max_tokens=768,
            )
            code = extract_python_code(reply)
            ok, msg = run_unit_tests(code, task.test_code)
            if s_idx == 0 and ok:
                first_passed = True
            if ok:
                passed_replies.append(reply)
            else:
                failed_replies.append((reply, msg))

        if first_passed:
            train_pass1 += 1
        if passed_replies:
            train_passN += 1

        # STRICT ON-POLICY GATE: require BOTH >=1 passing AND >=1 failing from same prompt
        exported = False
        if passed_replies and failed_replies:
            chosen = passed_replies[0]
            rejected, fail_reason = failed_replies[0]
            with dpo_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "task_id": task.task_id,
                            "model": target_model,
                            "prompt": task.prompt,
                            "chosen": chosen,
                            "rejected": rejected,
                            "rejected_error": fail_reason,
                            "pass_rate": f"{len(passed_replies)}/{samples_per_train}",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            dpo_pairs += 1
            exported = True

        train_details.append(
            {
                "task_id": task.task_id,
                "passed": len(passed_replies),
                "samples": samples_per_train,
                "dpo_exported": exported,
            }
        )
        print(
            f"[TRAIN {task.task_id}] {len(passed_replies)}/{samples_per_train} passed | "
            f"dpo_exported={exported}"
        )

    # 2. HOLDOUT SPLIT: Greedy pass@1 baseline evaluation
    holdout_passed = 0
    holdout_details: list[dict[str, Any]] = []
    for task in holdout_tasks:
        reply = client.chat(
            model=target_model,
            system_prompt=CODE_SYSTEM_PROMPT,
            user_prompt=task.prompt,
            temperature=0.0,
            max_tokens=768,
        )
        code = extract_python_code(reply)
        ok, msg = run_unit_tests(code, task.test_code)
        if ok:
            holdout_passed += 1
        holdout_details.append({"task_id": task.task_id, "passed": ok, "detail": msg})
        print(f"[HOLDOUT {task.task_id}] passed={ok} ({msg})")

    summary = {
        "model": target_model,
        "samples_per_train": samples_per_train,
        "train_pass1": f"{train_pass1}/{len(train_tasks)}",
        "train_passN": f"{train_passN}/{len(train_tasks)}",
        "holdout_pass1": f"{holdout_passed}/{len(holdout_tasks)}",
        "holdout_accuracy_pct": round(
            (holdout_passed / len(holdout_tasks) * 100.0) if holdout_tasks else 0.0, 1
        ),
        "on_policy_dpo_pairs": dpo_pairs,
        "dpo_path": str(dpo_path) if dpo_pairs > 0 else None,
        "train_details": train_details,
        "holdout_details": holdout_details,
    }
    report_path = config.reports_dir / f"code_arena_{day_key}.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["report_path"] = str(report_path)
    return summary
