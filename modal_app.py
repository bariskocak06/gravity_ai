"""
Modal deployment for gravity-image-ai (FLUX.1-schnell self-hosted inference).

Mevcut `app/` paketini (FastAPI + Diffusers FLUX pipeline) yeniden kullanir.
Kod duplikasyonu yoktur — `app/main.py`'deki FastAPI app olduğu gibi sarılır.

Deploy:
    modal secret create gravity-image-ai \\
        HF_TOKEN=hf_xxx \\
        INTERNAL_AUTH_TOKEN=xxx
    modal deploy modal_app.py

Test:
    python scripts/test_modal.py \\
        --url https://<your-username>--gravity-image-ai-fluxservice-fastapi-app.modal.run \\
        --token <INTERNAL_AUTH_TOKEN> \\
        --prompt "A red leather handbag on marble"

Kapatma:
    modal app stop gravity-image-ai
"""
from __future__ import annotations

import modal

# ---------------------------------------------------------------------------
# Image: CUDA 12.1 + PyTorch + Diffusers + FastAPI
# ---------------------------------------------------------------------------
# Mevcut Dockerfile ile aynı strateji, sadece Modal-native API kullaniyor.
# add_local_python_source("app") ile `app/` paketi container icine bundle edilir.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ca-certificates")
    # PyTorch CUDA build (cu121 wheel index)
    .pip_install(
        "torch>=2.4.0",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "fastapi>=0.115",
        "uvicorn[standard]>=0.32",
        "pydantic>=2.9",
        "pydantic-settings>=2.6",
        "diffusers>=0.32.0",
        "transformers>=4.45.0",
        "accelerate>=1.0.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "huggingface-hub>=0.26.0",
        "Pillow>=10.4.0",
        # hf_transfer hizli model indirme — ~24GB FLUX'i 2-3 kat hizli ceker
        "hf-transfer>=0.1.8",
    )
    .env(
        {
            # Sec-en degil, env: hassas degil
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/data/hf-cache",
            "TRANSFORMERS_CACHE": "/data/hf-cache",
            "MODEL_CACHE_DIR": "/data/hf-cache",
            "DEVICE": "cuda",
            "TORCH_DTYPE": "bfloat16",
            "NUM_INFERENCE_STEPS": "4",
            "GUIDANCE_SCALE": "0.0",
            "MAX_SEQUENCE_LENGTH": "256",
            "REQUEST_TIMEOUT_S": "180",
            # L40S 48GB: tum FLUX bilesenleri GPU'da rahat tutulur, offload gereksiz.
            "ENABLE_CPU_OFFLOAD": "false",
            "ENABLE_ATTENTION_SLICING": "false",
            "LOG_LEVEL": "INFO",
            "PORT": "8080",
        }
    )
    # Mevcut `app/` Python paketini Modal container'a bundle et
    .add_local_python_source("app")
)

# ---------------------------------------------------------------------------
# Persistent Volume: HF model cache
# ---------------------------------------------------------------------------
# FLUX.1-schnell ~24GB. Volume olmadan her container restart'ta yeniden iner.
# Volume sayesinde ilk indirme sonrasi cold start = sadece weight'leri GPU'ya
# yukleme suresi (~10-20sn).
hf_cache = modal.Volume.from_name(
    "gravity-image-ai-hf-cache",
    create_if_missing=True,
)

# ---------------------------------------------------------------------------
# Modal App
# ---------------------------------------------------------------------------
app = modal.App("gravity-image-ai")


@app.cls(
    # GPU: L40S — FLUX schnell icin tatli nokta (48GB VRAM, BF16 destekli, ~5sn/img)
    # A10G (22GB) FLUX'a sinirin hemen altinda; CPU offload bile yetmiyor.
    # L40S 48GB'da her sey direkt GPU'da kalir, offload gerekmez — hem hizli hem stabil.
    # Daha hizli: gpu="A100-40GB" (~$2.10/sa) veya "H100" (~$3.95/sa)
    gpu="L40S",
    image=image,
    volumes={"/data/hf-cache": hf_cache},
    secrets=[modal.Secret.from_name("gravity-image-ai")],
    # 5 dakika idle sonrasi container kapanir (test/dev icin uygun maliyet)
    scaledown_window=300,
    # Cold start = weight load + CUDA init + warmup. 10 dk timeout guvenli.
    timeout=600,
    # Eszamanli istek limiti per container (T5 tokenizer thread-safe degil + tek GPU)
    max_containers=1,
)
class FluxService:
    """
    FLUX.1-schnell servisi — Modal Container Lifecycle:

    1. Container baslar -> @modal.enter() FLUX pipeline'ini GPU'ya yukler (blocking).
       Bu asama bitmeden Modal trafic'i container'a yonlendirmez.
    2. fastapi_app() -> mevcut app/main.py'deki FastAPI uygulamasini doner.
    3. Idle 5dk sonra container kapanir (scaledown_window=300).
    """

    @modal.enter()
    def load(self) -> None:
        """
        Container ayaga kalkarken FLUX pipeline'i hazirla.

        Bu metot tamamlanana kadar Modal HTTP trafic'i yonlendirmez,
        boylece /generate cagrildiginda model her zaman hazir olur
        (/healthz "loading" donmez).
        """
        # `app` import burada — Modal container icinde, env vars set edildikten sonra.
        from app.services.flux_client import load_pipeline

        load_pipeline()  # Blocking: ilk cagriste ~30-60sn (volume cache hit'te ~10-20sn)

    @modal.asgi_app()
    def fastapi_app(self):
        """
        Mevcut FastAPI uygulamasini olduğu gibi sun.

        /generate, /healthz, /docs, /redoc — hepsi otomatik.
        Bearer token kontrolu mevcut middleware tarafindan yapilir.
        """
        from app.main import app as fastapi_app

        return fastapi_app
