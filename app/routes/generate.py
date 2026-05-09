"""Image generation endpoints."""
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, status

from app.middleware.auth import require_internal_token
from app.schemas import GenerateRequest, GenerateResponse, VariantResult
from app.services.flux_client import FluxModelError, generate_images, is_ready

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/generate",
    response_model=GenerateResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_internal_token)],
    tags=["generate"],
    summary="Generate images with FLUX.1-schnell",
)
async def generate(req: GenerateRequest) -> GenerateResponse:
    """
    Generate image variants using local FLUX.1-schnell model.

    Requires internal bearer token authentication.

    Args:
        req: GenerateRequest with prompt and optional parameters.

    Returns:
        GenerateResponse with job_id and generated image base64 data.

    Raises:
        HTTPException: 401 (auth), 503 (service unavailable), 400 (validation).
    """
    # Check if model is loaded; if cold-starting, return 503
    if not is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is loading, please retry in a few seconds",
        )

    job_id = str(uuid.uuid4())

    try:
        results = await generate_images(
            prompt=req.prompt,
            aspect_ratio=req.aspect_ratio,
            num_outputs=req.variant_count,
            seed=req.seed,
        )
    except FluxModelError as e:
        logger.error(
            "Image generation failed",
            extra={
                "job_id": job_id,
                "error": str(e),
            },
        )
        # Return masked error to client; do not expose FLUX internals
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Image service temporarily unavailable",
        ) from e

    logger.info(
        "Image generation succeeded",
        extra={
            "job_id": job_id,
            "variant_count": len(results),
        },
    )

    return GenerateResponse(
        jobId=job_id,
        status="succeeded",
        results=[
            VariantResult(
                imageBase64=r["image_base64"],
                mimeType="image/png",
                width=r["width"],
                height=r["height"],
                seed=r["seed"],
            )
            for r in results
        ],
    )
