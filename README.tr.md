# dreamcycle (Türkçe)

Yerel LLM'ler için internetsiz Linux sandbox içinde çalışan Gündüz/Gece/Sabah hipotez üretimi, SymPy doğrulama ve DPO veri ihracı aracı.

> Risk analizi: [RISK_MAP.md](RISK_MAP.md) | Kurulum ve kullanım: [USER_GUIDE.md](USER_GUIDE.md)

## Ne yapar?

Modelin üstünde çalışan dış bir durum makinesi (`AWAKE -> DREAM -> AUDIT -> EVOLVE`) ile çalışır:

1. **Gündüz (`day-log`):** Hatalı veya şüpheli gözlemleri `data/daylogs/` altına kaydeder.
2. **Gece (`dream`):** İnternete kapalı Linux Docker konteynerinde (`internal: true`, `read_only: true`, root olmayan kullanıcı) yüksek entropide (`temp=1.0–1.45`, `min_p=0.05`) matematik/fizik hipotezleri üretir.
3. **Sabah (`audit`):** İddiaları çıkarır (LLM veya deterministik LaTeX→SymPy çıkarıcı) ve beyaz listeli, zaman aşımlı SymPy alt sürecinde `LHS - RHS == 0` kontrolünden geçirir.
4. **Evrim (`evolve`):** Doğrulanan çelişkileri `prompt / rejected / chosen` DPO çiftleri olarak `data/evolution/` altına yazar. Canlı ağırlıkları değiştirmez; yeni nesli `PENDING_BENCHMARK` kapısında bekletir.

## Ne yapmaz?

- Genel sohbet üslubunu veya olgusal bilgi eksikliğini düzeltmez (nesnel doğrulayıcı yok).
- Otomatik fine-tuning yapmaz; çevrimdışı LoRA/DPO eğitimi için doğrulanmış veri seti üretir.

## Gerçek Karantina Testi (`Qwen/Qwen2.5-0.5B-Instruct`)

`qwen2.5:0.5b` (`Q4_K_M`, 494M parametre) ve SymPy `1.14.0` ile 10 turluk air-gapped test sonucu:
- `9 KNOWN` (doğru özdeşlik), `13 CONTRADICTION` (DPO çiftine aktarıldı), `17 NOISE`.
- Detay: [examples/qwen2.5-0.5b-instruct-experiment.md](examples/qwen2.5-0.5b-instruct-experiment.md)

## Hızlı Başlangıç

```bash
./sandbox/run_linux_sandbox.sh pull qwen2.5:0.5b
./sandbox/run_linux_sandbox.sh cycle math 3
docker compose run --rm dreamcycle status
```
