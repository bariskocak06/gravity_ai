# Modal Deploy — gravity-image-ai

`gravity-image-ai` (FLUX.1-schnell self-hosted) servisini Modal'a (GPU'lu serverless) deploy edip tek istekle performansini olcme kilavuzu.

> Frontend ve backend calismadan, dogrudan Modal endpoint'ine istek atarsin.

---

## Mimari

```
[Senin makinen]
     │
     │  POST /generate (Bearer token)
     ▼
https://USERNAME--gravity-image-ai-fluxservice-fastapi-app.modal.run
     │
     ▼
[Modal Container — A10G GPU]
   ├─ FastAPI (mevcut app/main.py)
   ├─ FLUX.1-schnell (Diffusers) — @modal.enter() ile pre-loaded
   └─ HF cache (Volume) — 24GB model bir kere indirilir, kalir
```

Onemli noktalar:
- **Min 1 GPU** (A10G) — FLUX schnell icin tatli nokta. ~5-6sn / 1024x1024 image.
- **Volume cache** — model tekrar tekrar indirilmez.
- **Cold start** — Volume bos iken ilk container ~3-5dk (model indirme + load). Volume dolu iken ~15-30sn.
- **Idle = 5dk** — son istekten sonra 5dk gelmezse container kapanir, faturalandirma durur.
- **$30/ay free credit** — Modal Starter plani. A10G = ~$1.10/saat -> ~27 saatlik aktif runtime.

---

## 1. Modal CLI kurulumu (tek seferlik)

```bash
pip install modal
python -m modal setup        # tarayicida auth tamamla
```

Test:
```bash
modal --version
modal token list
```

---

## 2. Modal Secret olustur (HF + internal token)

`HF_TOKEN`: HuggingFace Read tipi token. Once https://huggingface.co/black-forest-labs/FLUX.1-schnell sayfasinda lisansi kabul etmen gerek.

`INTERNAL_AUTH_TOKEN`: Min 16 karakter, kendin uretirsin (`openssl rand -hex 32` veya `python -c "import secrets;print(secrets.token_hex(32))"`).

```bash
modal secret create gravity-image-ai \
    HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx \
    INTERNAL_AUTH_TOKEN=$(python -c "import secrets;print(secrets.token_hex(32))")
```

> **Onemli:** Bu uretilen `INTERNAL_AUTH_TOKEN`'i bir yere kaydet — Modal'dan geri okuyamazsin. `gravity-backend`'de de ayni token kullanilacak.

Olusturuldugunu dogrula:
```bash
modal secret list
```

---

## 3. Deploy

`gravity-image-ai/` dizinindeyken:

```bash
modal deploy modal_app.py
```

Cikti orneği:
```
✓ Created objects.
✓ Created mount /pkg
✓ Created class FluxService.
✓ Created web function FluxService.fastapi_app =>
    https://YOURUSERNAME--gravity-image-ai-fluxservice-fastapi-app.modal.run
```

URL'i kopyala. **Ilk deploy'da Modal weights'i indirmemistir** — ilk istekte ~3-5dk surer (model indirme), sonraki istekler hizli olur.

> Kod degisikligi yapip yeniden deploy: yine `modal deploy modal_app.py`. Volume cache silinmez, model yeniden indirilmez.

---

## 4. Tek istekle perf testi

```bash
python scripts/test_modal.py \
    --url https://YOURUSERNAME--gravity-image-ai-fluxservice-fastapi-app.modal.run \
    --token <INTERNAL_AUTH_TOKEN> \
    --prompt "A red leather handbag on a marble surface, studio product photography" \
    --variants 1 \
    --aspect 1:1 \
    --output-dir ./out
```

Bekledigin cikti (sicak container):
```
[1/2] /healthz kontrol -> ...
    status=200  elapsed=0.42s
    body  ={"status":"ok","modelId":"...","device":"cuda","pipelineReady":true}

[2/2] POST /generate (variants=1, aspect=1:1)
    status=200  elapsed=5.81s
    OK  jobId=<uuid>  variant_count=1  sure/variant ~ 5.81s
    -> kaydedildi: ./out/flux_<id>_0.png  (1024x1024, 1424 KB)
```

**Cold start senaryosu** (ilk istek, container yokken):
- /healthz: 200 hemen doner ama ilk POST /generate: 30-300s (volume bos ise)
- Sonraki istekler: 5-7s

Performans matrisi cikartmak icin:
```bash
# Soguk start
python scripts/test_modal.py --url ... --token ... --variants 1
sleep 30
# Sicak — hemen ardindan
python scripts/test_modal.py --url ... --token ... --variants 1
# 3 variant
python scripts/test_modal.py --url ... --token ... --variants 3
# 16:9
python scripts/test_modal.py --url ... --token ... --variants 1 --aspect 16:9
```

---

## 5. Loglari izleme

```bash
modal app logs gravity-image-ai
```

Sicak loglar arar:
- `Loading FLUX pipeline` — container basliyor
- `FLUX pipeline loaded successfully` — model GPU'da
- `Image generation succeeded` — istek basarili

---

## 6. Kapatma / silme

Container'lari hemen kapat ama deploy'i sil**me** (yeniden trafic gelirse acilir):
```bash
modal app stop gravity-image-ai
```

Tamamen sil:
```bash
modal app stop gravity-image-ai
# Volume'u da sil (model cache):
modal volume delete gravity-image-ai-hf-cache
modal secret delete gravity-image-ai
```

---

## 7. GPU degisikligi

`modal_app.py` icinde `@app.cls(gpu="A10G", ...)` satirini degistir:

| GPU       | $/saat | FLUX schnell sure | Yorum                                       |
|-----------|--------|-------------------|---------------------------------------------|
| `T4`      | ~$0.59 | ~12-15s           | Ucuz ama yavas, BF16 yok (FP16 fallback)    |
| `L4`      | ~$0.80 | ~7-9s             | BF16 OK, A10G'ye iyi alternatif             |
| `A10G`    | ~$1.10 | ~5-6s             | **Onerilen** — fiyat/performans tatli nokta |
| `A100-40` | ~$2.50 | ~3-4s             | 3 varyant icin                              |
| `H100`    | ~$3.95 | ~1-2s             | AOT kompilasyonla <1s mumkun                |

Degistirip tekrar `modal deploy modal_app.py`.

---

## 8. Backend ile baglama (sonraki adim — Paket A5)

`gravity-backend/.env`:
```
IMAGE_AI_BASE_URL=https://YOURUSERNAME--gravity-image-ai-fluxservice-fastapi-app.modal.run
IMAGE_AI_AUTH_TOKEN=<INTERNAL_AUTH_TOKEN>   # Modal secret'taki ile ayni
```

Backend `freedome.service.ts` icinde fetch ile cagrilacak (BACKLOG'daki Paket A5 plani).

---

## Sik karsilasilan sorunlar

**`modal: command not found`** — `pip install modal` PATH'e eklemedi. `python -m modal deploy modal_app.py` ile cagir.

**Deploy timeout / out of memory** — A10G'ye sigmiyorsa `enable_cpu_offload=true` modu icin Modal secret'a `ENABLE_CPU_OFFLOAD=true` ekle (yavaslatir ama 16GB VRAM'de calisir).

**`401 Unauthorized`** — `--token` ile gonderdigin string secret'taki ile ayni mi? (Bos bosluk, satir sonu vs. olmamali.)

**`503 Model is loading`** — Modal `@modal.enter()` zaten bunu engeller; gorulurse Modal log'una bakip stack trace incele (`modal app logs gravity-image-ai`).

**Cold start cok uzun (>5dk)** — Volume bos. Ilk indirmede `hf_transfer` ile bile FLUX schnell ~24GB cekiyor. Ikinci start'tan sonra 15-30sn.
