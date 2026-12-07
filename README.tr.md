# dreamcycle (Türkçe)

Yerel LLM'ler için internetsiz Linux sandbox içinde çalışan deterministik doğrulama ve **on-policy DPO veri seti üretim** aracı.

> Risk analizi: [RISK_MAP.md](RISK_MAP.md) | Kurulum ve kullanım: [USER_GUIDE.md](USER_GUIDE.md)

## Ne yapar?

Sıkılaştırılmış air-gapped Linux Docker konteyneri (`internal: true`, `read_only: true`, root olmayan kullanıcı, `cap_drop: ALL`) içinde iki deterministik doğrulama hattı sunar:

1. **Code Arena (`code-arena` — Ana On-Policy DPO Hattı):**
   - Aynı prompttan `N` adet Python çözümü örnekler (`temp=0.75`) ve her birini 3 sn zaman aşımlı izole alt süreçte gerçek birim testlerinden geçirir.
   - **Sıkı DPO Kapısı:** Yalnızca aynı prompttan **hem en az 1 geçen (`chosen`) hem en az 1 kalan (`rejected`)** çözüm çıktığında DPO çifti üretir.
   - 200 görevlik (`150 train / 50 holdout`) özgün algoritma/edge-case seti (`scripts/generate_task_suite.py`) dahildir; harici `--tasks-jsonl` destekler.
2. **Sembolik Denetim Döngüsü (`supervise` / `cycle`):**
   - SymPy + 100 noktalı sayısal kontrol ile 7/24 `AWAKE -> DREAM -> AUDIT -> EVOLVE` durum makinesi.
3. **Colab T4 DPO Eğitimi & Eval Gate (`colab/train_dpo_unsloth.py`):**
   - Chat-template uyumlu Unsloth 4-bit QLoRA DPO eğitimi ve `PENDING_BENCHMARK` geçiş kapısı.

## Gerçek RTX 4050 Karantina Sonuçları

- **Code Arena (`BlossomsAI/Qwen2.5-Coder-7B-Instruct-Uncensored`, `Q4_K_M`, Best-of-4, 10 train / 6 holdout pilot):** `train pass@1: 7/10` → `pass@4: 9/10`, **7 temiz on-policy DPO çifti** (0 çöp veri).
- **Sembolik Denetim (`Qwen/Qwen2.5-0.5B-Instruct`, SymPy 1.14.0):** `9 KNOWN`, `13 CONTRADICTION`, `17 NOISE` ([detay](examples/qwen2.5-0.5b-instruct-experiment.md)).

## Hızlı Başlangıç

```bash
python scripts/generate_task_suite.py
docker compose up -d ollama
docker compose run --rm dreamcycle --dream-model qwen2.5:7b code-arena \
  --samples 4 --temperature 0.75 --tasks-jsonl /workspace/data/tasks/suite_200.jsonl
docker compose down
```
