# DreamCycle — Kullanıcı & Tak-Çalıştır Rehberi (Plug & Play)

> **"Lokal bir modelim var, bazen tutarsız çalışıyor. Bunu DreamCycle'a nasıl takarım ve uykuya nasıl sokarım?"**

## 1. Önce Dürüst Gerçek: DreamCycle Neyi Düzeltir, Neyi Düzeltemez?

| Durum | DreamCycle İşe Yarar mı? | Neden? |
|---|---|---|
| Matematik, cebir, fizik formülleri ve sınır koşulları | **Evet** | SymPy deterministik olarak doğru/yanlış diyebilir. |
| Birim testli kod, mantık kapıları, SQL / formal kurallar | **Evet** (ek doğrulayıcıyla) | Nesnel bir test (hakem) yazılabilir. |
| Genel sohbet üslubu, "tuhaf konuşma", güncel dünya bilgisi | **Hayır** | Nesnel bir hakem (oracle) olmadığı için gece doğrulaması yapılamaz. |

---

## 2. Çalışma Şekli (Sirkadiyen Döngü)

DreamCycle bir "skill" değil, modelin üstünde çalışan dış bir **Sirkadiyen Denetleyici (Circadian Supervisor)**'dir. Model ne zaman uyuyup uyanacağına kendisi karar vermez:

```text
[AWAKE — Gündüz]
  Model normal görevlerini yapar; şüpheli/hatalı anlar `day-log` ile kaydedilir.
        │  (Süre dolunca dış denetleyici ışıkları kapatır)
        ▼
[DREAM — Gece (İnternetsiz İzole Linux Sandbox)]
  Yüksek entropi (temp=1.25, min_p=0.05) + aksiyom tersine çevirme / gündüz tekrarı.
        │  (Tur bitince ışıklar aniden açılır — zorunlu uyanış)
        ▼
[AUDIT — Sabah (Denetimci + SymPy Hakemi)]
  İddialar çıkarılır, SymPy/AST ile test edilir → `YYYY-MM-DD.md` + `.audit.json`
        │
        ▼
[EVOLVE — Nesil Hazırlığı (v1 -> v2 Adayı)]
  Yalnızca doğrulanmış CONTRADICTION / CANDIDATE kayıtlarından DPO çiftleri
  (`prompt`, `rejected`, `chosen`) üretilir. Eval Gate geçmeden v2 devreye alınmaz!
```

---

## 3. Modelini Nasıl Takarsın? (3 Adım)

### Adım 1 — İzole Linux Sandbox'a Modelini Çek
Önce küçük bir modelle (`qwen2.5:0.5b`) test et, sonra `qwen2.5:7b` veya `72b`'ye çık:
```bash
./sandbox/run_linux_sandbox.sh pull qwen2.5:0.5b
```

### Adım 2 — Gündüz Gözlemi Ekle (İsteğe Bağlı)
Modelin gündüz takıldığı veya şüpheli varsayım yaptığı bir konuyu kaydet:
```bash
dreamcycle day-log --domain math --note "Model (x+y)^2 aciliminda 2xy terimini atladi"
```

### Adım 3 — 7/24 Sirkadiyen Denetleyiciyi Başlat & Durumu İzle
```bash
# Tek deneme döngüsü (hemen uykuya sok -> denetle -> DPO verisi çıkar):
dreamcycle supervise --domain math --rounds 5 --awake-seconds 0 --max-cycles 1

# 7/24 Linux sunucu modu (16 saat uyanık -> gece rüya -> sabah denetim -> sonsuz):
dreamcycle supervise --domain math --rounds 10 --awake-seconds 57600 --max-cycles 0

# Uyku Günlüğünü ve anlık fazı gör:
dreamcycle status
```
Linux sunucuda kalıcı arka plan servisi için [sandbox/dreamcycle.service](sandbox/dreamcycle.service) şablonunu `/etc/systemd/system/` altına kopyalayıp etkinleştirebilirsin.

### Adım 4 — v2 Eğitimi ve Nesil Değişimi (Offline)
`data/evolution/candidate_gen_XXXX_dpo.jsonl` dosyası biriktiğinde:
1. Orijinal genel görev verisiyle (**replay buffer**, en az %50) karıştır.
2. Unsloth veya TRL ile çevrimdışı LoRA/DPO eğitimi yap.
3. Sabit bir doğrulama testinden (**Eval Gate**) geçir: v2 hem yeni hataları düzeltiyor hem eski yetenekleri koruyorsa yeni nesli sunucuya al, v1'i kapat.

---

## 4. Yayınlama Stratejisi: GitHub mı, Hugging Face mi?

**İkisi birlikte — ama her biri kendi rolünde:**
- **GitHub (Ana Merkez — Hemen paylaşılabilir):** Tüm kaynak kod, `SKILL.md`, `docker-compose.yml`, `RISK_MAP.md` ve `USER_GUIDE.md`. Başlık dürüst olmalı: *"DreamCycle: Air-Gapped Day/Night/Morning Symbolic Self-Audit & DPO Harness for Local LLMs (v0.1)"*.
- **Hugging Face (İkincil / Kanıt Vitrini — Gerçek veri çıkınca):** Yalnızca gerçek bir 7B–70B modelden gece üretilip SymPy/Z3 ile doğrulanmış `candidate_gen_XXXX_dpo.jsonl` veri setleri ve v1→v2 kıyaslamalı LoRA adaptörleri yüklenmeli.
