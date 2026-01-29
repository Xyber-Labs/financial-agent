from __future__ import annotations

import json
import logging

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class AppSettings(BaseSettings):
    """Application settings loaded from environment variables.

    This class defines all configurable parameters for the application,
    with sensible defaults that can be overridden via environment variables.

    Environment variables:
        CHAT_MODELS: JSON array where first model is primary, rest are fallbacks
        GOOGLE_API_KEY: JSON array of API keys - first is primary, rest are fallbacks
        TOGETHER_API_KEY: JSON array of API keys - first is primary, rest are fallbacks
    """

    # Model configurations - first model is primary, rest are fallbacks
    CHAT_MODELS: list[str] = Field(
        ..., description="List of chat models - first is primary, rest are fallbacks"
    )

    LANGFUSE_SECRET_KEY: str | None = Field(default=None)
    LANGFUSE_PUBLIC_KEY: str | None = Field(default=None)
    LANGFUSE_BASE_URL: str | None = Field(default=None)
    LANGFUSE_TIMEOUT: int = Field(
        default=15, description="Timeout in seconds for Langfuse API requests"
    )
    LANGFUSE_TRACING_ENVIRONMENT: str | None = Field(default=None)

    PROMPT_CACHE_TTL_MINUTES: int | None = Field(
        default=None,
        description="Cache TTL for prompts in minutes. If set, prompts will be refetched from Langfuse after expiry. "
        "None means cache never expires. Example: 5 (5 min), 60 (1 hour), 1440 (1 day)",
    )

    @field_validator(
        "CHAT_MODELS",
        mode="before",
    )
    @classmethod
    def parse_json_list(cls, v: str | list[str] | None) -> list[str] | None:
        """Parse JSON string from environment variable to list."""
        if v is None:
            return None
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            # Remove surrounding quotes if present
            v = v.strip().strip('"').strip("'")
            if not v or v.lower() == "none":
                return None
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                # If it's not valid JSON, treat as single-item list
                return [v]
        return None

    model_config = SettingsConfigDict(
        env_file=".env", case_sensitive=True, extra="ignore"
    )


# Create a global settings instance
settings = AppSettings()
