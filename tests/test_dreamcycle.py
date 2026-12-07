"""End-to-end and security tests for DreamCycle."""

from __future__ import annotations

from pathlib import Path

from dreamcycle.auditor import run_morning_audit
from dreamcycle.config import DreamConfig
from dreamcycle.daylog import record_daylog
from dreamcycle.dreamer import run_dream_session
from dreamcycle.supervisor import read_status, run_supervisor
from dreamcycle.verifier import HAS_SYMPY, verify_equation


def test_verifier_exact_identity() -> None:
    res = verify_equation("(x + y)*(x - y)", "x**2 - y**2")
    assert res.status == "EXACT_IDENTITY"
    assert res.simplified_diff == "0"


def test_verifier_conditional_contradiction() -> None:
    res = verify_equation("(x + y)**2", "x**2 + y**2")
    assert res.status == "CONDITIONAL_OR_FALSE"
    if HAS_SYMPY:
        assert "2*x*y" in res.simplified_diff
    else:
        assert "100-point numeric probe" in res.detail.lower()


def test_verifier_blocks_code_injection() -> None:
    res = verify_equation("__import__('os').system('id')", "0")
    assert res.status == "INVALID"
    assert "rejected" in res.detail.lower()


def test_full_day_night_morning_cycle_mock(tmp_path: Path) -> None:
    cfg = DreamConfig(
        api_style="mock",
        dream_model="qwen2.5:0.5b",
        auditor_model="qwen2.5:0.5b",
        data_dir=tmp_path / "data",
    )
    day_path = record_daylog(
        cfg,
        domain="math",
        note="Check when (x + y)**2 == x**2 + y**2 holds.",
    )
    assert day_path.exists()

    dream_path = run_dream_session(cfg, domain="math", rounds=2, date_str="2026-12-07")
    assert dream_path.exists()
    assert len(dream_path.read_text(encoding="utf-8").splitlines()) == 2

    report_path = run_morning_audit(cfg, date_str="2026-12-07")
    assert report_path.exists()
    report = report_path.read_text(encoding="utf-8")
    assert "DreamCycle Morning Audit Report — 2026-12-07" in report
    assert "[KNOWN]" in report
    assert "[CONTRADICTION]" in report
    assert "[NOISE]" in report


def test_circadian_supervisor_closed_loop(tmp_path: Path) -> None:
    cfg = DreamConfig(
        api_style="mock",
        dream_model="qwen2.5:0.5b",
        auditor_model="qwen2.5:0.5b",
        data_dir=tmp_path / "data",
    )
    summary = run_supervisor(
        cfg,
        domain="math",
        rounds=1,
        awake_seconds=0.0,
        max_cycles=1,
        date_str="2026-12-07",
    )
    assert summary["cycle"] == 1
    assert summary["evolution"]["active_generation"] == 1
    assert summary["evolution"]["candidate_generation"] == 2
    assert summary["evolution"]["eval_gate_status"] == "PENDING_BENCHMARK"
    assert summary["evolution"]["findings_count"] >= 1
    dataset_path = Path(summary["evolution"]["dataset_path"])
    assert dataset_path.exists()
    content = dataset_path.read_text(encoding="utf-8")
    assert '"rejected":' in content and '"chosen":' in content
    status_text = read_status(cfg)
    assert "Phase           : AWAKE" in status_text
    assert "PENDING_BENCHMARK" in status_text
