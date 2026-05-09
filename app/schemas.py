"""Pydantic v2 request/response schemas with strict validation."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class GenerateRequest(BaseModel):
    """Request payload for image generation endpoint."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Text prompt describing the image to generate",
    )
    product_image_url: Optional[str] = Field(
        default=None,
        alias="productImageUrl",
        max_length=2000,
        description="Optional URL to a product image for context",
    )
    variant_count: int = Field(
        default=1,
        alias="variantCount",
        ge=1,
        le=4,
        description="Number of image variants to generate (1-4)",
    )
    aspect_ratio: str = Field(
        default="1:1",
        alias="aspectRatio",
        description="Output aspect ratio (1:1, 4:5, 9:16, 16:9)",
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional seed for reproducibility",
    )


class VariantResult(BaseModel):
    """Single generated image result (base64 PNG, not URL)."""

    model_config = ConfigDict(populate_by_name=True)

    image_base64: str = Field(
        ...,
        alias="imageBase64",
        description="Base64-encoded PNG image data",
    )
    mime_type: str = Field(
        default="image/png",
        alias="mimeType",
        description="MIME type of the image (always image/png)",
    )
    width: int = Field(
        ...,
        gt=0,
        description="Image width in pixels",
    )
    height: int = Field(
        ...,
        gt=0,
        description="Image height in pixels",
    )
    seed: Optional[int] = Field(
        default=None,
        description="Seed used for this variant (if any)",
    )


class GenerateResponse(BaseModel):
    """Successful response from image generation endpoint."""

    model_config = ConfigDict(populate_by_name=True, by_alias=True)

    job_id: str = Field(
        ...,
        alias="jobId",
        description="Unique identifier for this generation job",
    )
    status: str = Field(
        ...,
        description="Job status: 'succeeded' or 'failed'",
    )
    results: list[VariantResult] = Field(
        ...,
        description="List of generated image variants (base64 encoded)",
    )


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str = Field(
        ...,
        description="Short error code or message",
    )
    detail: Optional[str] = Field(
        default=None,
        description="Additional error details",
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(
        ...,
        description="Service status: 'ok' (ready), 'loading' (cold start), or 'error'",
    )
    model_id: str = Field(
        ...,
        description="Configured model identifier",
    )
    device: str = Field(
        ...,
        description="Configured compute device (cuda, cpu, mps)",
    )
    pipeline_ready: bool = Field(
        ...,
        description="Whether FLUX pipeline is loaded and ready",
    )
