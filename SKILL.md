---
name: dreamcycle
description: Universal Day/Night/Morning cognitive cycle protocol for LLMs. Logs daytime observations, runs offline high-temperature dreaming sessions in an isolated Linux sandbox, and audits dream artifacts in the morning with a deterministic symbolic verifier (SymPy/Python).
version: 0.1.0
---

# DreamCycle — Universal AI Dreaming & Auditing Skill

DreamCycle separates an AI agent's operation into three distinct phases inspired by biological sleep and scientific verification:

1. **Day Phase (Awake):** Perform normal tasks at standard temperature (`0.2–0.7`) and append brief observations, edge cases, or unverified assumptions to `data/daylogs/`.
2. **Night Phase (Offline Dreaming):** Run inside an **air-gapped, non-root Linux container** (`--network=none` or internal-only local model bridge) with elevated sampling entropy (`temperature=1.1–1.4`, `min_p=0.05`). Generate unconstrained hypotheses by colliding daytime concepts or inverting foundational axioms (mathematics, physics).
3. **Morning Phase (Audit & Verification):** A separate Auditor extracts testable claims from raw dream logs and evaluates them using **deterministic verifiers** (SymPy symbolic algebra, numerical sanity checks) inside a strict subprocess timeout.

## When to Use This Skill

- You want an agent to periodically explore low-probability hypotheses outside its standard greedy decoding path.
- You want to surface hidden contradictions, overlooked edge cases, or training-data assumptions in mathematics, physics, or formal logic.
- You want every speculative output to be filtered by an objective verifier before it ever enters long-term memory.

## Safety & Isolation Rules (Mandatory)

- **Never** run the Night or Morning code-evaluation phases directly on a host machine with internet access or user file permissions.
- Always run inside the provided isolated Linux Docker environment (`docker-compose.yml` with `internal: true` network, `read_only: true` root filesystem, non-root user, memory/CPU/PID caps).
- Treat all Night Phase outputs as **untrusted data** until verified by the Morning Auditor.

## CLI Protocol

```bash
# 1. Record a daytime observation or assumption to seed tonight's dream
dreamcycle day-log --domain math --note "Assumed commutativity holds in matrix-like operators"

# 2. Run an offline Night Phase dream session (local model via Ollama/vLLM/OpenAI-compatible API)
dreamcycle dream --domain math --rounds 5 --temperature 1.25

# 3. Run the Morning Phase auditor with deterministic SymPy verification
dreamcycle audit --date 2026-12-07

# 4. Run a full Night -> Morning cycle once
dreamcycle cycle --domain physics --rounds 3
```

## Output Classification (Morning Auditor)

Every extracted dream claim is classified into exactly one bucket:

| Label | Meaning | Action |
|---|---|---|
| `NOISE` | Incoherent, syntactically invalid, or trivially false | Discard |
| `KNOWN` | Valid, matches standard textbook/verified identities | Archive quietly |
| `CONTRADICTION` | Challenges a common heuristic or reveals a boundary condition where a standard rule breaks | Highlight in Morning Report |
| `CANDIDATE` | Passes deterministic checks and is not trivially reducible | Flag for human review |

## Scaling Across Models

DreamCycle is model-agnostic. Start with a lightweight model such as `qwen2.5:0.5b` on a laptop Linux VM to verify the pipeline, then point `DREAMCYCLE_API_BASE` and `DREAMCYCLE_MODEL` at a high-parameter local server (e.g., 70B+ Qwen, DeepSeek, Llama) with zero code changes.
