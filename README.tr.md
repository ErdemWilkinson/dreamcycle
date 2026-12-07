# DreamCycle (Türkçe Rehber)

**Yapay zekâ modelleri için internetsiz Gündüz / Gece / Sabah rüya görme ve deterministik denetim (SymPy) çerçevesi.**

## Amaç Nedir?

Mevcut yapay zekâlar tek bir modda çalışır: komut gelir, en yüksek olasılıklı cevabı üretir ve durur. **DreamCycle**, bir yapay zekânın gününü üçe ayırır:

1. **Gündüz Fazı (Uyanık):** Normal sıcaklıkta çalışır; es geçilen noktaları, varsayımları veya ilginç gözlemleri `data/daylogs/` içine kaydeder.
2. **Gece Fazı (İzole Rüya):** İnternet bağlantısı olmayan, kısıtlı bir **Linux Docker sandbox** içinde yüksek entropi (`temperature=1.25`, `min_p=0.05`) ile matematik ve fizik temelleri üzerinden serbest hipotezler üretir.
3. **Sabah Fazı (Denetimci + SymPy Hakemi):** Ayrı bir denetimci, gece üretilen ham rüyalardan test edilebilir iddiaları ayıklar ve **SymPy sembolik matematik motoru** ile gerçekçi biçimde test eder. Çıktıları 4 sınıfa ayırarak `data/reports/YYYY-MM-DD.md` raporunu oluşturur:
   - `NOISE` (Gürültü — atılır)
   - `KNOWN` (Bilinen doğru özdeşlik)
   - `CONTRADICTION` (Sınır koşulu / eğitim verisindeki gizli varsayımın kırıldığı yer)
   - `CANDIDATE` (İnsan incelemesine değer aday)

## Güvenlik ve Linux İzolasyonu

Bu sistem ana işletim sisteminizde doğrudan çalıştırılmak üzere değil, **izole bir Linux ortamında** çalışmak üzere tasarlanmıştır:
- `internal: true` Docker ağı: **sıfır internet erişimi**.
- `dreamer` (root olmayan) kullanıcı, `read_only: true` kök dosya sistemi.
- Bellek, CPU, süreç (`pids_limit`) limitleri ve `cap_drop: ALL`.
- Doğrulayıcıda keyfi `exec` yoktur; yalnızca sıkı karakter/token beyaz listesi ve zaman aşımıyla SymPy çalışır.

## Hızlı Başlangıç (Önce `qwen2.5:0.5b` ile Deneme)

```bash
# 1. Modeli tek seferlik izole Docker hacmine indir
./sandbox/run_linux_sandbox.sh pull qwen2.5:0.5b

# 2. Tamamen internetsiz Gece -> Sabah döngüsünü çalıştır
./sandbox/run_linux_sandbox.sh cycle math 3

# 3. Sabah denetim raporunu oku
cat data/reports/$(date -u +%Y-%m-%d).md
```

Daha büyük bir Linux sunucusuna geçtiğinizde tek yapmanız gereken model adını değiştirmektir (`DREAMCYCLE_DREAM_MODEL=qwen2.5:72b`).
