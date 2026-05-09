"""Configuration management for local FLUX inference."""
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # HuggingFace gated model access token (READ permission sufficient)
    hf_token: str = Field(
        ...,
        min_length=10,
        validation_alias="HF_TOKEN",
        description="HuggingFace API token for gated model access (black-forest-labs/FLUX.1-schnell)",
    )

    # Internal bearer token (shared with backend)
    internal_auth_token: str = Field(
        ...,
        min_length=16,
        validation_alias="INTERNAL_AUTH_TOKEN",
        description="Bearer token for internal service-to-service authentication",
    )

    # Service config
    port: int = Field(
        default=8080,
        validation_alias="PORT",
        description="HTTP server port",
    )
    log_level: str = Field(
        default="INFO",
        validation_alias="LOG_LEVEL",
        description="Python logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )

    # Model configuration
    model_id: str = Field(
        default="black-forest-labs/FLUX.1-schnell",
        validation_alias="MODEL_ID",
        description="HuggingFace model identifier",
    )
    model_cache_dir: str = Field(
        default="/data/hf-cache",
        validation_alias="MODEL_CACHE_DIR",
        description="Directory for cached HuggingFace models",
    )
    device: str = Field(
        default="cuda",
        validation_alias="DEVICE",
        description="Compute device: cuda, cpu, or mps",
    )
    torch_dtype: str = Field(
        default="bfloat16",
        validation_alias="TORCH_DTYPE",
        description="PyTorch dtype: bfloat16, float16, or float32",
    )

    # Inference parameters
    num_inference_steps: int = Field(
        default=4,
        validation_alias="NUM_INFERENCE_STEPS",
        ge=1,
        le=50,
        description="Number of diffusion steps (FLUX schnell: 4 is optimal)",
    )
    guidance_scale: float = Field(
        default=0.0,
        validation_alias="GUIDANCE_SCALE",
        ge=0.0,
        description="CFG guidance scale (FLUX schnell: use 0.0)",
    )
    max_sequence_length: int = Field(
        default=256,
        validation_alias="MAX_SEQUENCE_LENGTH",
        ge=1,
        description="Maximum token sequence length for prompt encoding",
    )
    request_timeout_s: int = Field(
        default=120,
        validation_alias="REQUEST_TIMEOUT_S",
        ge=10,
        description="Request timeout in seconds",
    )

    # Memory optimization
    enable_cpu_offload: bool = Field(
        default=False,
        validation_alias="ENABLE_CPU_OFFLOAD",
        description="Enable sequential CPU offload for low-VRAM systems",
    )
    enable_attention_slicing: bool = Field(
        default=False,
        validation_alias="ENABLE_ATTENTION_SLICING",
        description="Enable attention slicing for reduced memory usage",
    )


# Singleton instance — raises ValidationError on import if required env vars missing.
# This is intentional: service must not start without proper configuration.
settings = Settings()  # type: ignore[call-arg]
