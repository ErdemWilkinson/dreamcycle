"""Command-line interface for DreamCycle."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .auditor import run_morning_audit
from .benchmark import compare_v1_v2
from .code_arena import run_code_arena
from .config import DreamConfig
from .daylog import record_daylog
from .dreamer import run_dream_session
from .evolution import export_next_generation
from .supervisor import read_status, run_supervisor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dreamcycle",
        description="Offline Day/Night/Morning dreaming & auditing framework for LLMs.",
    )
    parser.add_argument("--api-base", help="Local LLM server base URL")
    parser.add_argument(
        "--api-style",
        choices=("ollama", "openai", "mock"),
        help="API dialect (ollama, openai, or mock)",
    )
    parser.add_argument("--dream-model", help="Model name for the Night Phase")
    parser.add_argument("--auditor-model", help="Model name for the Morning Auditor")
    parser.add_argument("--data-dir", type=Path, help="Directory for daylogs/dreams/reports")

    sub = parser.add_subparsers(dest="command", required=True)

    p_day = sub.add_parser("day-log", help="Record a daytime observation for tonight's dream")
    p_day.add_argument("--domain", default="math", choices=("math", "physics", "general"))
    p_day.add_argument("--note", required=True, help="Observation, edge case, or assumption")

    p_dream = sub.add_parser("dream", help="Run an offline Night Phase dreaming session")
    p_dream.add_argument("--domain", default="math", choices=("math", "physics", "all"))
    p_dream.add_argument("--rounds", type=int, default=3)
    p_dream.add_argument("--temperature", type=float, help="Override dream temperature")
    p_dream.add_argument("--date", help="Date key (YYYY-MM-DD), defaults to today UTC")

    p_audit = sub.add_parser("audit", help="Run the Morning Phase SymPy auditor")
    p_audit.add_argument("--date", help="Date key (YYYY-MM-DD), defaults to today UTC")

    p_cycle = sub.add_parser("cycle", help="Run Night Phase immediately followed by Morning Audit")
    p_cycle.add_argument("--domain", default="math", choices=("math", "physics", "all"))
    p_cycle.add_argument("--rounds", type=int, default=3)
    p_cycle.add_argument("--temperature", type=float, help="Override dream temperature")
    p_cycle.add_argument("--date", help="Date key (YYYY-MM-DD), defaults to today UTC")

    p_evo = sub.add_parser("evolve", help="Export verified findings into next-gen training dataset")
    p_evo.add_argument("--date", help="Date key (YYYY-MM-DD), defaults to today UTC")

    p_sup = sub.add_parser(
        "supervise",
        help="Run the 24/7 external Circadian Supervisor (AWAKE -> DREAM -> AUDIT -> EVOLVE)",
    )
    p_sup.add_argument("--domain", default="math", choices=("math", "physics", "all"))
    p_sup.add_argument("--rounds", type=int, default=3)
    p_sup.add_argument("--temperature", type=float, help="Override dream temperature")
    p_sup.add_argument(
        "--awake-seconds",
        type=float,
        default=0.0,
        help="Seconds to stay in AWAKE phase before forcing DREAM (e.g. 57600 for 16h)",
    )
    p_sup.add_argument(
        "--max-cycles",
        type=int,
        default=1,
        help="Number of circadian cycles to run (0 = infinite 24/7 daemon)",
    )
    p_sup.add_argument("--date", help="Date key (YYYY-MM-DD), defaults to today UTC")

    sub.add_parser("status", help="Show current Circadian Supervisor phase and Sleep Journal")

    p_bench = sub.add_parser("benchmark", help="Run Eval Gate comparing v1 vs v2 models")
    p_bench.add_argument("--v1", required=True, help="Baseline v1 model name")
    p_bench.add_argument("--v2", required=True, help="Candidate v2 model name")
    p_bench.add_argument("--out", type=Path, help="Optional Markdown report path")

    p_code = sub.add_parser(
        "code-arena",
        help="Run air-gapped Python unit-test Best-of-N on-policy DPO mining + holdout pass@1",
    )
    p_code.add_argument("--samples", type=int, default=4, help="Best-of-N samples per train task")
    p_code.add_argument("--temperature", type=float, default=0.75)
    p_code.add_argument("--tasks-jsonl", type=Path, help="Optional external JSONL task dataset")

    return parser


def _apply_overrides(cfg: DreamConfig, args: argparse.Namespace) -> DreamConfig:
    updates = {}
    if args.api_base:
        updates["api_base"] = args.api_base
    if args.api_style:
        updates["api_style"] = args.api_style
    if args.dream_model:
        updates["dream_model"] = args.dream_model
    if args.auditor_model:
        updates["auditor_model"] = args.auditor_model
    if args.data_dir:
        updates["data_dir"] = args.data_dir
    if getattr(args, "temperature", None) is not None:
        updates["dream_temperature"] = args.temperature
    return replace(cfg, **updates) if updates else cfg


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = _apply_overrides(DreamConfig.from_env(), args)

    if args.command == "day-log":
        path = record_daylog(cfg, domain=args.domain, note=args.note)
        print(f"[DAY] Logged observation to {path}")
        return 0

    if args.command == "dream":
        path = run_dream_session(
            cfg, domain=args.domain, rounds=args.rounds, date_str=args.date
        )
        print(f"[NIGHT] Dream session saved to {path}")
        return 0

    if args.command == "audit":
        path = run_morning_audit(cfg, date_str=args.date)
        print(f"[MORNING] Audit report written to {path}")
        return 0

    if args.command == "cycle":
        dream_path = run_dream_session(
            cfg, domain=args.domain, rounds=args.rounds, date_str=args.date
        )
        report_path = run_morning_audit(cfg, date_str=args.date)
        print(f"[NIGHT] Dream log: {dream_path}")
        print(f"[MORNING] Audit report: {report_path}")
        return 0

    if args.command == "evolve":
        result = export_next_generation(cfg, date_str=args.date)
        print(
            f"[EVOLVE] active=gen_{result['active_generation']} | "
            f"candidate=gen_{result['candidate_generation']} | "
            f"verified_pairs={result['findings_count']} | "
            f"gate={result['eval_gate_status']}"
        )
        return 0

    if args.command == "supervise":
        summary = run_supervisor(
            cfg,
            domain=args.domain,
            rounds=args.rounds,
            awake_seconds=args.awake_seconds,
            max_cycles=args.max_cycles,
            date_str=args.date,
        )
        evo = summary["evolution"]
        print(
            f"[SUPERVISOR] Completed cycle {summary['cycle']} | "
            f"candidate=gen_{evo['candidate_generation']} | "
            f"verified_pairs={evo['findings_count']} | gate={evo['eval_gate_status']}"
        )
        return 0

    if args.command == "status":
        print(read_status(cfg))
        return 0

    if args.command == "benchmark":
        md = compare_v1_v2(cfg, v1_model=args.v1, v2_model=args.v2, out_path=args.out)
        print(md)
        return 0

    if args.command == "code-arena":
        summary = run_code_arena(
            cfg,
            samples_per_train=args.samples,
            temperature=args.temperature,
            tasks_jsonl=args.tasks_jsonl,
        )
        print(
            f"[CODE-ARENA] model={summary['model']} | train_pass@1={summary['train_pass1']} | "
            f"train_pass@N={summary['train_passN']} | holdout_pass@1={summary['holdout_pass1']} "
            f"({summary['holdout_accuracy_pct']}%) | on_policy_dpo_pairs={summary['on_policy_dpo_pairs']}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
