# DreamCycle

**An offline Day / Night / Morning cognitive cycle and deterministic auditing framework for Large Language Models.**

> Türkçe rehber için [README.tr.md](README.tr.md) dosyasına bakın.

## Why DreamCycle?

Modern LLMs mostly operate in a single mode: receive a prompt, decode near the highest-probability path, and stop. DreamCycle separates an AI system into three phases modeled after biological sleep and scientific verification:

1. **Day Phase (Awake):** Normal work at standard temperature. Interesting observations, edge cases, or untested assumptions are appended to `data/daylogs/`.
2. **Night Phase (Offline Dreaming):** Inside an **air-gapped, non-root Linux container**, the model runs without user prompts at elevated entropy (`temperature=1.1–1.4`, `min_p=0.05`), seeded by daytime observations and foundational math/physics axiom inversions.
3. **Morning Phase (Deterministic Audit):** A strict Auditor extracts testable claims from raw dream logs and checks them with **SymPy** inside a timeout-guarded, allowlisted subprocess. Noise is discarded; verified identities, boundary contradictions, and discovery candidates are surfaced in `data/reports/YYYY-MM-DD.md`.

## Security & Isolation First

Speculative dreaming and symbolic evaluation should **never** run directly on a personal host OS with internet access. The included `docker-compose.yml` enforces:

- **Zero internet access:** `internal: true` Docker bridge network.
- **Non-root execution:** Runs as unprivileged `dreamer` (UID 1000).
- **Read-only root filesystem:** Only `/workspace/data` is writable; `/tmp` is `noexec,nosuid,nodev`.
- **Hard resource caps:** Dropped Linux capabilities (`cap_drop: ALL`), `no-new-privileges`, `pids_limit: 64`, `mem_limit: 1g`, `cpus: 1.0`.
- **No arbitrary `exec`:** The SymPy verifier enforces a strict character/token allowlist and hard subprocess timeout.

## Quick Start (Linux + Docker)

Start small on any machine with `qwen2.5:0.5b`, or point it at a high-parameter server (`qwen2.5:72b`, `deepseek-r1:70b`, etc.) by changing one environment variable:

```bash
# 1. One-time model pull into an isolated Docker volume
./sandbox/run_linux_sandbox.sh pull qwen2.5:0.5b

# 2. Run a full air-gapped Night -> Morning cycle (Math)
./sandbox/run_linux_sandbox.sh cycle math 3

# 3. Inspect the Morning Report
cat data/reports/$(date -u +%Y-%m-%d).md
```

### Scaling to High-Parameter Models

```bash
DREAMCYCLE_DREAM_MODEL=qwen2.5:72b \
DREAMCYCLE_AUDITOR_MODEL=qwen2.5:72b \
./sandbox/run_linux_sandbox.sh cycle physics 10
```

### Automating Day/Night on a Linux Server (Cron)

```cron
# Night Phase at 02:00 (offline dreaming)
0 2 * * * cd /opt/dreamcycle && ./sandbox/run_linux_sandbox.sh night math 10

# Morning Audit at 07:00 (SymPy verification + report)
0 7 * * * cd /opt/dreamcycle && ./sandbox/run_linux_sandbox.sh morning
```

## Testing Locally Without a GPU (Mock Mode)

```bash
pip install -e ".[dev]"
dreamcycle --api-style mock day-log --domain math --note "Does (x+y)^2 ever equal x^2 + y^2?"
dreamcycle --api-style mock cycle --domain math --rounds 2
pytest
```

## Verified Air-Gapped Experiment Proof

Tested inside the air-gapped Linux Docker sandbox with **`Qwen/Qwen2.5-0.5B-Instruct`** (Ollama tag: `qwen2.5:0.5b`, 494M params, `Q4_K_M`) over a 10-round entropy ladder (`1.0 → 1.45`) and SymPy `1.14.0`:
- See [examples/qwen2.5-0.5b-instruct-experiment.md](examples/qwen2.5-0.5b-instruct-experiment.md) for the verified results (`9` exact identities confirmed, `13` contradictions/boundary conditions exported as `PENDING_BENCHMARK` DPO pairs).
- See [RISK_MAP.md](RISK_MAP.md) for Model Collapse, Catastrophic Forgetting, Goodhart, and Eval Gate mitigations.
- See [USER_GUIDE.md](USER_GUIDE.md) for the Plug & Play local model attachment guide.

## Universal AI Skill

`SKILL.md` in the repository root follows the standard agent skill format so any coding or research agent (Claude Code, Antigravity, Cursor, Codex, etc.) can adopt the Day/Night/Morning protocol directly.
