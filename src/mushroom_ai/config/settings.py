import os

from pydantic import BaseModel, Field


class Settings(BaseModel):
    env: str = Field(default_factory=lambda: os.getenv("MUSHROOM_ENV", "development"))
    host: str = Field(default_factory=lambda: os.getenv("MUSHROOM_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.getenv("MUSHROOM_PORT", "8000")))
    device: str = Field(default_factory=lambda: os.getenv("MUSHROOM_DEVICE", "auto"))
    retrieval_mode: str = Field(default_factory=lambda: os.getenv("MUSHROOM_RETRIEVAL_MODE", "stub"))
    model_mode: str = Field(default_factory=lambda: os.getenv("MUSHROOM_MODEL_MODE", "stub"))
    model_id: str = Field(
        default_factory=lambda: os.getenv(
            "MUSHROOM_MODEL_ID", "HuggingFaceTB/SmolVLM-256M-Instruct"
        )
    )
    model_path: str = Field(
        default_factory=lambda: os.getenv(
            "MUSHROOM_MODEL_PATH", "models/SmolVLM-256M-Instruct"
        )
    )
    max_new_tokens: int = Field(
        default_factory=lambda: int(os.getenv("MUSHROOM_MAX_NEW_TOKENS", "384")),
        ge=1,
        le=2048,
    )
    max_image_edge: int = Field(
        default_factory=lambda: int(os.getenv("MUSHROOM_MAX_IMAGE_EDGE", "512")),
        ge=256,
        le=4096,
    )
    cpu_memory_limit: str = Field(
        default_factory=lambda: os.getenv("MUSHROOM_CPU_MEMORY_LIMIT", "18GiB")
    )

