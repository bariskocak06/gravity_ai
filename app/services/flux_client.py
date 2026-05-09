"""
Local FLUX.1-schnell inference service.

Uses Diffusers FluxPipeline to generate images on local GPU/CPU.
Cold start is slow (model download + warmup); loaded lazily in lifespan.
"""
import asyncio
import base64
import logging
import threading
from io import BytesIO
from typing import Optional

import torch
from diffusers import FluxPipeline

from app.config import settings

logger = logging.getLogger(__name__)


class FluxModelError(Exception):
    """Raised when FLUX inference fails."""


_pipeline: Optional[FluxPipeline] = None
_pipeline_lock = threading.Lock()
_pipeline_ready = threading.Event()

# Inference mutex: T5 FastTokenizer thread-safe degil + 16GB VRAM tek inference'a yeter.
# Paralel /generate istekleri (3 varyant gibi) serilestirilmek zorunda.
_inference_lock = asyncio.Lock()


def _resolve_dtype() -> torch.dtype:
    """Parse TORCH_DTYPE env var to PyTorch dtype."""
    name = settings.torch_dtype.lower()
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise FluxModelError(f"Unsupported TORCH_DTYPE: {settings.torch_dtype}")


def load_pipeline() -> FluxPipeline:
    """
    Lazy-load FLUX pipeline. Thread-safe (lock + event).

    First call blocks for model download + GPU loading (very slow on cold start).
    Subsequent calls return cached pipeline immediately.

    Raises:
        FluxModelError: If model download or pipeline creation fails.
    """
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline

        logger.info(
            "Loading FLUX pipeline",
            extra={
                "model_id": settings.model_id,
                "device": settings.device,
                "dtype": settings.torch_dtype,
                "cache_dir": settings.model_cache_dir,
            },
        )

        try:
            dtype = _resolve_dtype()
            pipe = FluxPipeline.from_pretrained(
                settings.model_id,
                torch_dtype=dtype,
                cache_dir=settings.model_cache_dir,
                token=settings.hf_token,
            )

            if settings.enable_cpu_offload:
                logger.info("Enabling model CPU offload (low-VRAM mode)")
                # NOT: enable_sequential_cpu_offload() FLUX'ta "meta tensor" bug'ina yol aciyor.
                # enable_model_cpu_offload() daha guvenli ve RTX 4080 16GB icin yeterli.
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to(settings.device)

            if settings.enable_attention_slicing:
                logger.info("Enabling attention slicing (lower memory mode)")
                pipe.enable_attention_slicing()

            # VAE tiling — VAE decode adimi RAM/VRAM tasarrufu, kalite kaybi yok
            try:
                pipe.vae.enable_tiling()
                logger.info("VAE tiling enabled")
            except Exception as e:
                logger.warning("VAE tiling could not be enabled", extra={"err": str(e)})

            _pipeline = pipe
            _pipeline_ready.set()
            logger.info("FLUX pipeline loaded successfully")
            return pipe

        except Exception as e:
            logger.exception("FLUX pipeline load failed")
            raise FluxModelError(f"Failed to load FLUX model: {e}") from e


def is_ready() -> bool:
    """Check if FLUX pipeline is loaded and ready."""
    return _pipeline_ready.is_set()


def _resolve_dims(aspect_ratio: str) -> tuple[int, int]:
    """Map aspect ratio string to width, height (FLUX.1-schnell supports 64-multiple dims)."""
    ratios = {
        "1:1": (1024, 1024),
        "4:5": (832, 1024),
        "5:4": (1024, 832),
        "9:16": (768, 1344),
        "16:9": (1344, 768),
    }
    return ratios.get(aspect_ratio, (1024, 1024))


def _run_inference_blocking(
    prompt: str,
    aspect_ratio: str,
    num_outputs: int,
    seed: Optional[int],
) -> list[dict]:
    """
    Synchronous inference (blocks CPU/GPU). Wrapper calls this via run_in_executor.

    Returns:
        List of dicts: {"bytes": bytes, "width": int, "height": int, "seed": Optional[int]}
    """
    pipe = load_pipeline()
    width, height = _resolve_dims(aspect_ratio)

    generator = None
    if seed is not None:
        generator = torch.Generator(device=settings.device).manual_seed(int(seed))

    try:
        result = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=settings.num_inference_steps,
            guidance_scale=settings.guidance_scale,
            max_sequence_length=settings.max_sequence_length,
            num_images_per_prompt=num_outputs,
            generator=generator,
        )
    except Exception as e:
        logger.exception("FLUX inference error")
        raise FluxModelError(f"Inference failed: {e}") from e

    images = result.images
    output = []

    for img in images:
        buf = BytesIO()
        img.save(buf, format="PNG")
        output.append({
            "bytes": buf.getvalue(),
            "width": width,
            "height": height,
            "seed": seed,
        })

    return output


async def generate_images(
    prompt: str,
    *,
    aspect_ratio: str = "1:1",
    num_outputs: int = 1,
    seed: Optional[int] = None,
) -> list[dict]:
    """
    Generate images asynchronously using local FLUX.

    Args:
        prompt: Text description for image generation.
        aspect_ratio: Output aspect ratio ("1:1", "4:5", "9:16", etc.).
        num_outputs: Number of images to generate (1-4).
        seed: Optional seed for reproducibility.

    Returns:
        List of dicts with keys:
        - image_base64: base64-encoded PNG bytes
        - width: image width (int)
        - height: image height (int)
        - seed: seed used (Optional[int])

    Raises:
        FluxModelError: If inference fails or times out.
    """
    loop = asyncio.get_running_loop()

    # Paralel istekleri serilestir (T5 tokenizer thread-safe degil + tek GPU)
    async with _inference_lock:
        try:
            result_list = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    _run_inference_blocking,
                    prompt,
                    aspect_ratio,
                    num_outputs,
                    seed,
                ),
                timeout=settings.request_timeout_s,
            )
        except asyncio.TimeoutError as e:
            logger.exception("FLUX inference timeout")
            raise FluxModelError("Inference timeout") from e

    # Convert PNG bytes to base64 for JSON transport
    return [
        {
            "image_base64": base64.b64encode(r["bytes"]).decode("ascii"),
            "width": r["width"],
            "height": r["height"],
            "seed": r["seed"],
        }
        for r in result_list
    ]
