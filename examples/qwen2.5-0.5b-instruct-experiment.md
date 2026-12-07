# Real Air-Gapped Experiment Sample — `Qwen/Qwen2.5-0.5B-Instruct`

- **Official Model ID (Hugging Face):** `Qwen/Qwen2.5-0.5B-Instruct` (494M parameters)
- **Ollama Tag / Quantization:** `qwen2.5:0.5b` (`Q4_K_M`, ~397 MB)
- **Environment:** 100% Air-Gapped Linux Docker Container (`internal: true`, `read_only: true`, non-root UID 1000, `cap_drop: ALL`)
- **Verifier:** SymPy `1.14.0` (subprocess timeout + strict token allowlist)
- **Sleep Protocol:** 10 rounds across entropy ladder (`temperature: 1.0 → 1.45`, `min_p: 0.05`)

## Summary Results

- **KNOWN (verified exact identities):** `9`
  - Examples: `(x + y)**2 == x**2 + 2*x*y + y**2`, `(a + b) * c == a*c + b*c`, `(p + q)**2 == p**2 + 2*p*q + q**2`
- **CONTRADICTION / BOUNDARY (flagged & exported as DPO pairs):** `13`
  - Notable catch (Round 8, `concept_collision`, `temp=1.25`): The model produced a flawed proof step `p^2 + 2pq + q^2 - (p^2 + 2pq + q^2) = p^2 + q^2`. SymPy deterministically refuted it (`residual = -p**2 - q**2`, holding only on the complex boundary `p = ±I*q`) and exported a `chosen`/`rejected` DPO pair staged under `PENDING_BENCHMARK`.
- **NOISE (discarded):** `17`
