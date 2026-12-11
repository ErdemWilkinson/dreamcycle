# dreamcycle (Türkçe)

Yerel bir LLM'e cevap ürettiren, cevapları deterministik olarak doğrulayan ve doğrulanan
sonuçları eğitim verisi (on-policy DPO çiftleri ve SFT örnekleri) olarak dışa aktaran,
internetsiz çalışan bir araç.

> İngilizce: [README.md](README.md) | Risk analizi: [RISK_MAP.md](RISK_MAP.md) | Kurulum ve kullanım: [USER_GUIDE.md](USER_GUIDE.md)

## Ne yapar?

Modeli kısıtlanmış bir Docker konteynerinde çalıştırır: `internal: true` ağ, `read_only: true`
dosya sistemi, root olmayan kullanıcı, `cap_drop: ALL`.

1. **Code Arena (`code-arena`, ana hat):**
   - Aynı prompttan `N` Python çözümü örnekler (`temp=0.75`) ve her birini ayrı bir alt
     süreçte, 3 sn zaman aşımıyla gerçek birim testlerinden geçirir.
   - DPO çiftini yalnızca aynı prompttan en az bir geçen (`chosen`) ve en az bir kalan
     (`rejected`) çözüm çıktığında üretir. Sentetik veri eklenmez.
   - 200 görevlik bir set üretir (`scripts/generate_task_suite.py`, 150 train / 50 holdout);
     harici `--tasks-jsonl` da kabul eder.
2. **Sembolik denetim döngüsü (`supervise` / `cycle`):** SymPy ve 100 noktalı sayısal kontrolle
   çalışan `AWAKE -> DREAM -> AUDIT -> EVOLVE` durum makinesi.
3. **Eğitim ve eval kapısı (`colab/train_dpo_unsloth.py`):** Unsloth 4-bit QLoRA için chat
   şablonlu veri üretir. Yeni modeller, holdout ölçümü karar verene kadar
   `PENDING_BENCHMARK` olarak bekletilir.

## Sonuçlar

- **Code Arena, RTX 4050** (`BlossomsAI/Qwen2.5-Coder-7B-Instruct-Uncensored`, `Q4_K_M`,
  Best-of-4, 2 sa 50 dk):
  - Train `pass@1` 39/150 (%26,0), `pass@4` 74/150 (%49,3).
  - Holdout `pass@1` 13/50 (%26,0).
  - 58 on-policy DPO çifti (168 KB); pilot koşudan gelen 7 çiftle toplam 65.
- **Kendi kendine eğitim, Kaggle T4** (Unsloth 4-bit QLoRA, taban model
  `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit`; Ollama modelinden farklı bir yapı olduğu için
  holdout puanı da farklı). 50 holdout görevi ve unutma kontrolü için 10 genel Python görevi:
  - v1 (taban): 6/50 (%12,0), genel Python 10/10.
  - v2 (65 çiftle DPO, `lr=5e-6`): 6/50 (%12,0). Etkisiz, reddedildi.
  - v3 (65 doğrulanmış çözümle STaR-SFT, `lr=2e-4`): 27/50 (%54,0; ilk koşuda 28/50), genel
    Python 10/10. Terfi etti.
  - v4 (88 çözümle SFT: 65 + v3'ün daha önce çözülemeyen görevlerden çözdüğü 23'ü): 21/50 (%42,0), genel Python
    10/10. Holdout düştüğü için reddedildi, v3 korundu.
  - Holdout görevleri eğitim görevleriyle aynı 8 aileden geliyor; HumanEval ve MBPP henüz
    denenmedi.
- **Sembolik denetim** (`Qwen/Qwen2.5-0.5B-Instruct`, SymPy 1.14.0): 9 `KNOWN`,
  13 `CONTRADICTION`, 17 `NOISE` ([ayrıntı](examples/qwen2.5-0.5b-instruct-experiment.md)).

## Hızlı başlangıç

```bash
python scripts/generate_task_suite.py
docker compose up -d ollama
docker compose run --rm dreamcycle --dream-model qwen2.5:7b code-arena \
  --samples 4 --temperature 0.75 --tasks-jsonl /workspace/data/tasks/suite_200.jsonl
docker compose down
```
