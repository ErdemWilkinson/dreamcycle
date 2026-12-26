# dreamcycle

An air-gapped harness that has a local LLM generate answers, checks them deterministically,
and exports the verified results as training data (on-policy DPO pairs and SFT examples).

> Türkçe: [README.tr.md](README.tr.md) | Risk analysis: [RISK_MAP.md](RISK_MAP.md) | Setup guide: [USER_GUIDE.md](USER_GUIDE.md)

## What it does

dreamcycle runs a local model (Ollama or any OpenAI-compatible server) inside a locked-down
Docker sandbox: `internal: true` network, `read_only: true` filesystem, non-root UID 1000,
`cap_drop: ALL`. There are two verification tracks and a training step.

1. **Code Arena (`code-arena`)**, the main track.
   - Samples `N` Python solutions to the same prompt (`temp=0.75`).
   - Runs each one against real unit tests in its own subprocess, with a 3 s timeout.
   - Exports a `(prompt, chosen, rejected)` pair only when the same prompt produced at least
     one passing and at least one failing solution. Tasks the model never solves, or always
     solves, give no pair, and nothing is synthesized.
   - Measures greedy `pass@1` on a separate holdout split.
   - Comes with a generator for 200 algorithmic and edge-case tasks, 150 train and 50 holdout
     (`scripts/generate_task_suite.py`), and accepts any `--tasks-jsonl`.
2. **Symbolic audit loop (`supervise` / `cycle`).** A state machine
   (`AWAKE -> DREAM -> AUDIT -> EVOLVE`) that checks math claims with SymPy and a 100-point
   numeric cross-check.
3. **Training and eval gate (`colab/train_dpo_unsloth.py`, `benchmark`).** Exports
   chat-templated datasets for Unsloth 4-bit QLoRA on a free Colab or Kaggle T4. New models
   are staged as `PENDING_BENCHMARK` until the holdout benchmark decides.

## What it does not do

- It cannot improve open-ended chat or fix missing facts: there is no deterministic check for
  those.
- It never changes the running model's weights in place, and never promotes a new model
  without a holdout benchmark.

## Results

### Code Arena on an RTX 4050

`BlossomsAI/Qwen2.5-Coder-7B-Instruct-Uncensored` (7.6B, `Q4_K_M`, `num_ctx=2048`), the 200-task
suite, Best-of-4 at `temp=0.75`, inside the air-gapped container. The run took 2 h 50 min.

- Train: `pass@1` 39/150 (26.0%), `pass@4` 74/150 (49.3%).
- Holdout `pass@1`: 13/50 (26.0%).
- On-policy DPO pairs: 58 from this run plus 7 from a pilot, 65 in total.

### Self-training on Kaggle (T4)

The 65 pairs were used to train new versions, each scored on the 50 holdout tasks
(`examples/datasets/holdout_50.jsonl`) and on 10 unrelated Python tasks as a forgetting check.
Greedy decoding (`do_sample=False`, `max_new_tokens=640`). The base here is
`unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit` under Transformers, a different build and runtime
from the Ollama model above, which is why its holdout score differs.

| Version | Method | Holdout `pass@1` (50) | Forgetting check (10) | Gate |
|---|---|---|---|---|
| v1 | base model | 6/50 (12.0%) | 10/10 | baseline |
| v2 | DPO on the 65 pairs (`lr=5e-6`, 3 epochs) | 6/50 (12.0%) | — | neutral, rejected |
| v3 | SFT on the 65 verified `chosen` solutions (STaR, `lr=2e-4`, 3 epochs) | 27/50 (54.0%); 28/50 on the first run | 10/10 | promoted |
| v4 | SFT on 88 solutions: the 65 plus 23 previously unsolved tasks that v3 solved | 21/50 (42.0%) | 10/10 | rejected, v3 kept |

- DPO on these pairs did nothing measurable. SFT on the verified solutions took holdout
  `pass@1` from 6/50 to 27/50, and the model still solved all 10 unrelated tasks.
- v3 solved 23 of 40 previously unsolved training tasks. Training v4 on those as
  well made the holdout score worse (21/50), and the gate kept v3.
- The holdout tasks come from the same 8 task families as the training tasks (`48/50` holdout
  tasks share a template family with train; `generate_task_suite.py` now warns on overlap),
  so this shows in-distribution gains rather than template-disjoint OOD generalization.
  HumanEval and MBPP have not been run.

### Symbolic math audit

`Qwen/Qwen2.5-0.5B-Instruct` (`qwen2.5:0.5b`, `Q4_K_M`), 10 rounds with SymPy 1.14.0, air-gapped:
9 `KNOWN`, 13 `CONTRADICTION`, 17 `NOISE`. Details:
[examples/qwen2.5-0.5b-instruct-experiment.md](examples/qwen2.5-0.5b-instruct-experiment.md).

## Quick start (Linux or WSL2 with Docker)

```bash
# 1. Generate the 200-task suite (150 train / 50 holdout)
python scripts/generate_task_suite.py

# 2. Best-of-4 sampling, DPO pair export and holdout pass@1, air-gapped
docker compose up -d ollama
docker compose run --rm dreamcycle --dream-model qwen2.5:7b code-arena \
  --samples 4 --temperature 0.75 --tasks-jsonl /workspace/data/tasks/suite_200.jsonl
docker compose down
```

### Training v2 on a free Colab T4

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ErdemWilkinson/dreamcycle/blob/main/colab/DreamCycle_DPO_v1_to_v2.ipynb)

The notebook downloads the 65 pairs (`examples/datasets/code_onpolicy_dpo_65.jsonl`) and the 50
holdout tasks (`examples/datasets/holdout_50.jsonl`), scores v1, trains v2 with Unsloth QLoRA DPO
and prints the v1 against v2 gate table.

Without the notebook:

```bash
python colab/train_dpo_unsloth.py --dataset examples/datasets/code_onpolicy_dpo_65.jsonl --output lora_v2
```

## Tests (no GPU needed)

```bash
pip install -e ".[dev]"
pytest
```

## License

[Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).
