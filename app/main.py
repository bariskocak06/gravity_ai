"""FastAPI application factory with FLUX model preload."""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.routes import generate, health
from app.services.flux_client import load_pipeline

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup/shutdown events.

    On startup: Schedule model loading in background (service starts immediately,
    but /healthz returns "loading" until model is ready).

    On shutdown: Cancel pending tasks and cleanup.
    """
    logger.info("Startup: scheduling FLUX model load in background")
    loop = asyncio.get_running_loop()
    task = loop.run_in_executor(None, load_pipeline)

    yield

    # Shutdown
    if not task.done():
        logger.info("Shutdown: cancelling pending model load")
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    logger.info("Shutdown: complete")


# Create FastAPI app with lifespan
app = FastAPI(
    title="Gravity Image AI",
    description="Internal image generation microservice (local FLUX.1-schnell)",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Register routers
app.include_router(health.router)
app.include_router(generate.router)
