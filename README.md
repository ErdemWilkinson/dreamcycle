# dreamcycle

Air-gapped Day/Night/Morning verification and **on-policy DPO dataset generation** harness for local LLMs.

> Türkçe: [README.tr.md](README.tr.md) | Risk analysis: [RISK_MAP.md](RISK_MAP.md) | Setup guide: [USER_GUIDE.md](USER_GUIDE.md)

## What this does

`dreamcycle` runs a local LLM (Ollama or OpenAI-compatible server) inside a hardened, air-gapped Linux Docker sandbox (`internal: true`, `read_only: true`, non-root UID 1000, `cap_drop: ALL`) with two deterministic verification engines:

1. **Code Arena (`code-arena` — Primary On-Policy DPO Track):**
   - Samples `N` candidate Python solutions from the **exact same prompt** (`temp=0.75`).
   - Verifies each candidate in an isolated subprocess (3s hard timeout) against real unit tests.
   - **Strict On-Policy Export Gate:** Only exports `(prompt, chosen, rejected)` DPO pairs when a task yields **both** `>=1` passing and `>=1` failing solution from the same prompt. Zero unsolved or synthetic boilerplate pairs.
   - Evaluates greedy `pass@1` on a separate unseen `holdout` split.
   - Includes a 200-task (`150 train / 50 holdout`) algorithmic & edge-case generator (`scripts/generate_task_suite.py`) and accepts any external `--tasks-jsonl`.
2. **Symbolic Audit Loop (`supervise` / `cycle`):**
   - External 24/7 state machine (`AWAKE -> DREAM -> AUDIT -> EVOLVE`) backed by SymPy + 100-point numeric cross-checking.
3. **Offline Training & Eval Gate (`colab/train_dpo_unsloth.py`, `benchmark`):**
   - Exports chat-templated DPO datasets ready for free Google Colab T4 (Unsloth 4-bit QLoRA) and stages candidates under `PENDING_BENCHMARK`.

## What this does NOT do

- Does not fix open-ended chat style or factual ignorance (no deterministic oracle).
- Does not modify live model weights in-place or auto-promote generations without a held-out benchmark.

## Real Air-Gapped Benchmarks (RTX 4050)

### 1. Code Arena — `BlossomsAI/Qwen2.5-Coder-7B-Instruct-Uncensored` (7.6B, `Q4_K_M`, `num_ctx=2048`)
- **200-task suite (`150 train / 50 holdout`, Best-of-4, `temp=0.75`, 2h 50m, air-gapped Docker):**
  - `train pass@1`: **`39/150` (26.0%)** → `train pass@4`: **`74/150` (49.3%)** (+23.3 pts Best-of-N gain)
  - **`holdout pass@1` (`v1` baseline):** **`13/50` (26.0%)** *(no ceiling effect — 74% headroom for `v2`)*
  - Strict on-policy DPO pairs exported: **`58`** (168 KB JSONL; `0` garbage rows from `4/4` or `0/4` tasks)
- **Pilot 16-task suite (`10 train / 6 holdout`, Best-of-4, 15m 28s):**
  - `train pass@1`: `7/10` (70%) → `train pass@4`: `9/10` (90%), `7` on-policy DPO pairs.

### 2. Symbolic Math Audit — `Qwen/Qwen2.5-0.5B-Instruct` (`qwen2.5:0.5b`, `Q4_K_M`)
- 10-round air-gapped SymPy `1.14.0` run: `9 KNOWN`, `13 CONTRADICTION`, `17 NOISE`.
- Details: [examples/qwen2.5-0.5b-instruct-experiment.md](examples/qwen2.5-0.5b-instruct-experiment.md)

## Quick Start (Linux / WSL2 + Docker)

```bash
# 1. Generate the 200-task (150 train / 50 holdout) Python suite
python scripts/generate_task_suite.py

# 2. Run air-gapped Best-of-4 on-policy DPO mining + holdout pass@1
docker compose up -d ollama
docker compose run --rm dreamcycle --dream-model qwen2.5:7b code-arena \
  --samples 4 --temperature 0.75 --tasks-jsonl /workspace/data/tasks/suite_200.jsonl
docker compose down
```

### Train v2 LoRA on Free Google Colab (T4)

Upload `data/evolution/code_onpolicy_dpo_*.jsonl` to Colab and run:

```bash
python colab/train_dpo_unsloth.py --dataset code_onpolicy_dpo.jsonl --output lora_v2
```

## Local Tests (No GPU Required)

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
