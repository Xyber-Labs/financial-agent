from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptObject:
    """Represents a prompt with its configuration and metadata."""

    name: str
    prompt: str
    config: dict[str, Any]
    labels: list[str]
    metadata: dict[str, Any]
    version: int | None = None
    _langfuse_obj: Any | None = None
