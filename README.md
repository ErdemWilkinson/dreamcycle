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
  - `holdout pass@1` (`v1` baseline): **`13/50` (26.0%)**
  - Strict on-policy DPO pairs exported: **`58`** (+7 pilot = **`65`** total, `0` garbage rows)

### 2. Iterative STaR (`v1 → v2 → v3 → v4`) + Catastrophic Forgetting Check (Kaggle GPU T4)

Evaluated on **50 unseen holdout tasks** (`examples/datasets/holdout_50.jsonl`) AND **10 completely separate general Python tasks** (forgetting check, greedy `do_sample=False`, `max_new_tokens=640`):

| Generation | Method & Verified Pool | 50 Unseen Holdout `pass@1` | 10 General Python (Forgetting) | Eval Gate Decision |
|---|---|---|---|---|
| `v1` | Base (`unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit`) | `6/50` (`12.0%`) | `10/10` (`100%`) | Baseline |
| `v2` | Pure DPO (`65` pairs, `lr=5e-6`, 3 epochs) | `6/50` (`12.0%`) | — | `NEUTRAL` (rejected) |
| **`v3`** | **Gen-1 STaR-SFT (`65` verified, `lr=2e-4`, 3 epochs)** | **`27/50` (`54.0%`)** *(prev run: `28/50`)* | **`10/10` (`100%`)** | **`PROMOTE v3` (+42 pts, 4.5×)** |
| `v4` | Gen-2 STaR-SFT (`88` verified: `65` + `23` mined by `v3`) | `21/50` (`42.0%`) | `10/10` (`100%`) | **`REJECT v4` (regression vs `v3` caught!)** |

**Key empirical takeaways:**
- **Reproducible 4.5× gain without forgetting:** Gen-1 STaR-SFT jumped from `6/50` to `27/50` (`28/50` on first run) while maintaining `10/10` on unrelated Python tasks.
- **Why the Eval Gate matters:** `v3` successfully unlocked `23/40` previously unsolved hard training tasks, yet training `v4` blindly on all `88` examples regressed holdout accuracy to `21/50` (early self-training saturation / overfitting). The Eval Gate caught the regression and kept `v3` active.

### 3. Symbolic Math Audit — `Qwen/Qwen2.5-0.5B-Instruct` (`qwen2.5:0.5b`, `Q4_K_M`)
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

### Train & Evaluate `v1 → v2` on Free Google Colab (T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ErdemWilkinson/dreamcycle/blob/main/colab/DreamCycle_DPO_v1_to_v2.ipynb)

The notebook automatically pulls the 65 air-gapped on-policy DPO pairs (`examples/datasets/code_onpolicy_dpo_65.jsonl`) and 50 unseen holdout tasks (`examples/datasets/holdout_50.jsonl`), evaluates `v1`, trains `v2` via Unsloth QLoRA DPO, and prints the `v1 vs v2` Eval Gate table.

Or run standalone CLI:

```bash
python colab/train_dpo_unsloth.py --dataset examples/datasets/code_onpolicy_dpo_65.jsonl --output lora_v2
```

## Local Tests (No GPU Required)

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
