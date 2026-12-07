# DreamCycle — Risk Haritası (Risk Map)

Bu belge, DreamCycle mimarisinin (7/24 Sirkadiyen Denetleyici + Sembolik Doğrulama + Nesil Atlamalı DPO İhracı) teknik, bilimsel, operasyonel ve güvenlik risklerini ve her birine karşı alınan/alınması gereken önlemleri özetler.

| Kategori | Risk | Şiddet | Açıklama | Önlem / Durum |
|---|---|---|---|---|
| **Bilimsel** | **Model Collapse (Kısırlaşma)** | Yüksek | Model kendi yüksek sıcaklıklı sentetik çıktılarıyla ardışık eğitilirse ifade çeşitliliği çöker. | Yalnızca deterministik doğrulayıcıdan geçmiş DPO çiftleri (`chosen`/`rejected`) dışa aktarılır; v2 eğitiminde mutlaka orijinal **replay buffer** karıştırılmalıdır. |
| **Bilimsel** | **Catastrophic Forgetting (Unutma)** | Yüksek | Dar matematik/çelişki verisiyle agresif fine-tuning genel sohbet/kod yeteneğini bozar. | Düşük rank'lı LoRA + en az %50 genel görev replay verisi + **held-out benchmark (Eval Gate)** zorunludur. |
| **Bilimsel** | **Goodhart / Doğrulayıcı Darboğazı** | Orta | Sistem yalnızca hakemin ölçebildiği kadar gelişir; SymPy sadece cebirsel eşitlikleri görür. | Doğrulayıcı modüler tutulmuştur; sonraki aşamada `pytest`, `Z3` ve `Lean` hakemleri eklenmelidir. |
| **Teknik** | **Regresyon (v2'nin v1'den Kötü Olması)** | Yüksek | Eval kapısı olmadan yeni nesli doğrudan canlıya almak sessiz kalite düşüşü yaratır. | `evolution.py` artık `active_generation`'ı otomatik artırmaz; adayı `PENDING_BENCHMARK` durumunda bekletir. |
| **Operasyonel** | **7/24 Daemon Çökmesi** | Orta | Tek bir LLM timeout veya ağ kesintisi sürekli döngüyü durdurabilir. | `supervisor.py` içine `try/except` + `ERROR_RECOVERY` durumu ve benzersiz `cycle_key` eklendi. |
| **Güvenlik** | **Rastgele Kod Çalıştırma / Kaçış** | Düşük (İzole) | Gece fazındaki halüsinasyonlar zararlı komut veya sonsuz döngü üretebilir. | `docker-compose.yml` (`internal: true`, `read_only: true`, `cap_drop: ALL`, non-root) + `verifier.py` beyaz liste ve alt süreç timeout koruması mevcut. |
| **İtibar / Topluluk** | **Hype / Yanlış Konumlandırma** | Yüksek | "Bilinçli/canlı, kendini evrimleştiren AI" iddiasıyla paylaşmak ML topluluğunda sert tepki çeker. | Dürüst mühendislik dili kullanılmalı: *"Air-gapped Offline Generate-Verify-Evolve Harness (v0.1)"*. |
