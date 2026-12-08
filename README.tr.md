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

- **Code Arena — 200 Görev (`BlossomsAI/Qwen2.5-Coder-7B-Instruct-Uncensored`, `Q4_K_M`, Best-of-4, 2 sa 50 dk):**
  - `train pass@1`: **`39/150` (%26.0)** → `train pass@4`: **`74/150` (%49.3)** (+23.3 puan)
  - `holdout pass@1` (`v1` taban): **`13/50` (%26.0)**
  - Sıkı on-policy DPO çifti: **`58`** adet (168 KB, 0 çöp veri).
- **İlk Gerçek `v1 → v2` Eval Gate (Kaggle T4, Unsloth 4-bit QLoRA DPO, 65 çift, 3 epoch, `lr=5e-6`):**
  - `v1` (`unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit`): **`6/50` (%12.0)** → `v2`: **`6/50` (%12.0)** (`Delta: +0`, `NEUTRAL`, 0 regresyon).
  - *Teşhis:* 65 çift (~48 adım) + `lr=5e-6` greedy çıktıyı hareket ettirmeye yetmedi; sonraki adım 300+ aynı-taban çift + daha yüksek LR / STaR-SFT.
- **Sembolik Denetim (`Qwen/Qwen2.5-0.5B-Instruct`, SymPy 1.14.0):** `9 KNOWN`, `13 CONTRADICTION`, `17 NOISE` ([detay](examples/qwen2.5-0.5b-instruct-experiment.md)).

## Hızlı Başlangıç

```bash
python scripts/generate_task_suite.py
docker compose up -d ollama
docker compose run --rm dreamcycle --dream-model qwen2.5:7b code-arena \
  --samples 4 --temperature 0.75 --tasks-jsonl /workspace/data/tasks/suite_200.jsonl
docker compose down
```
