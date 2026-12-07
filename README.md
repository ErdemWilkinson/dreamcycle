# dreamcycle

Air-gapped Day/Night/Morning hypothesis generation, SymPy verification, and DPO export harness for local LLMs.

> Türkçe: [README.tr.md](README.tr.md) | Risk analysis: [RISK_MAP.md](RISK_MAP.md) | Setup guide: [USER_GUIDE.md](USER_GUIDE.md)

## What this actually does

`dreamcycle` wraps a local LLM (Ollama or OpenAI-compatible server) with an external 24/7 state machine (`AWAKE -> DREAM -> AUDIT -> EVOLVE`):

1. **Day (`day-log`):** Records daytime edge cases or assumptions to `data/daylogs/`.
2. **Night (`dream`):** Runs the model offline inside an isolated Linux container (`internal: true`, `read_only: true`, non-root) at elevated sampling entropy (`temp=1.0–1.45`, `min_p=0.05`) using daytime logs and math/physics seed prompts.
3. **Morning (`audit`):** Extracts candidate equations (via auditor LLM or deterministic LaTeX-to-SymPy fallback) and checks `LHS - RHS == 0` in a timeout-guarded, allowlisted SymPy subprocess.
4. **Evolve (`evolve`):** Exports verified `CONTRADICTION` / `CANDIDATE` findings as DPO preference pairs (`prompt`, `rejected`, `chosen`) into `data/evolution/` with `eval_gate_status: PENDING_BENCHMARK`. It does **not** edit live weights or auto-promote generations without an external benchmark + replay buffer.

## What this does NOT do

- Does not fix general chat style, factual ignorance, or open-ended hallucinations (there is no deterministic oracle for those).
- Does not auto-train or auto-swap models yet; it produces verified DPO datasets for offline LoRA/DPO training (Unsloth / TRL).

## Real Container Test (`Qwen/Qwen2.5-0.5B-Instruct`)

Tested in the air-gapped Docker sandbox with `Qwen/Qwen2.5-0.5B-Instruct` (Ollama `qwen2.5:0.5b`, `Q4_K_M`, 494M params) over 10 sleep rounds (`temp: 1.0 → 1.45`) and SymPy `1.14.0`:

- **Quarantine verified:** `in_container=true`, `non_root=true`, `internet_blocked=true`, `root_fs_readonly=true`
- **Audit result:** `9 KNOWN` (exact identities), `13 CONTRADICTION` (exported to DPO), `17 NOISE` (discarded)
- Details: [examples/qwen2.5-0.5b-instruct-experiment.md](examples/qwen2.5-0.5b-instruct-experiment.md)

## Quick Start (Linux / WSL2 + Docker)

```bash
# 1. One-time model download into an isolated Docker volume
./sandbox/run_linux_sandbox.sh pull qwen2.5:0.5b

# 2. Run one air-gapped Night -> Morning cycle
./sandbox/run_linux_sandbox.sh cycle math 3

# 3. Check current phase and Sleep Journal
docker compose run --rm dreamcycle status
```

To run continuously on a Linux server, see [sandbox/dreamcycle.service](sandbox/dreamcycle.service) or run:

```bash
dreamcycle supervise --domain math --rounds 10 --awake-seconds 57600 --max-cycles 0
```

## Local Tests (No GPU Required)

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
