"""Health check endpoints."""
from fastapi import APIRouter

from app.config import settings
from app.schemas import HealthResponse
from app.services.flux_client import is_ready

router = APIRouter()


@router.get(
    "/healthz",
    response_model=HealthResponse,
    tags=["health"],
    summary="Health check",
)
async def healthz() -> HealthResponse:
    """
    Health check endpoint.

    Returns service status and FLUX pipeline readiness.
    Does not require authentication.

    status:
      - "ok": Pipeline is loaded and ready for inference
      - "loading": Cold start in progress (model loading)
      - "error": Pipeline failed to load
    """
    pipeline_ready = is_ready()
    return HealthResponse(
        status="ok" if pipeline_ready else "loading",
        model_id=settings.model_id,
        device=settings.device,
        pipeline_ready=pipeline_ready,
    )
