from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from financial_agent.prompts.models import PromptObject

if TYPE_CHECKING:
    from langfuse import Langfuse

logger = logging.getLogger(__name__)


class PromptLoader:
    """Loads prompts from Langfuse with local file fallback.

    Priority chain:
    1. Langfuse (primary source) - if client is available
    2. Local .json files (fallback) - full prompt with config

    Supports TTL-based cache invalidation for hot-reloading prompts.
    """

    def __init__(
        self,
        langfuse_client: Langfuse | None,
        prompts_dir: Path,
        cache_ttl_seconds: int | None = None,
    ) -> None:
        """Initialize loader with Langfuse client and local directory.

        Args:
            langfuse_client: Langfuse client or None if unavailable
            prompts_dir: Path to local prompts directory containing .json/.txt files
            cache_ttl_seconds: Cache TTL in seconds. If set, cache entries expire after this duration.
                              None means cache never expires (default behavior).
                              Example: 300 = 5 minutes, 3600 = 1 hour
        """
        self.langfuse = langfuse_client
        self.prompts_dir = prompts_dir
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: dict[str, PromptObject] = {}
        self._cache_timestamps: dict[str, float] = {}

    def get(self, name: str, version: int | None = None) -> PromptObject:
        """Get prompt object with fallback chain: Langfuse → local .json.

        Args:
            name: Prompt name (e.g., "financial_expert_prompt")
            version: Optional specific version to fetch from Langfuse

        Returns:
            PromptObject with prompt text, config, and metadata

        Raises:
            ValueError: If prompt not found in any source
        """
        cache_key = f"{name}:{version}" if version else name

        # Check cache first and validate TTL if enabled
        if cache_key in self._cache:
            if self._is_cache_valid(cache_key):
                return self._cache[cache_key]
            else:
                # Cache expired, remove it
                logger.debug(f"Cache expired for '{cache_key}', refetching...")
                self._invalidate_key(cache_key)

        # 1. Try Langfuse (primary source)
        if self.langfuse:
            try:
                langfuse_obj = self.langfuse.get_prompt(name, version=version)
                prompt_object = PromptObject(
                    name=name,
                    prompt=langfuse_obj.prompt,
                    config=getattr(langfuse_obj, "config", {}) or {},
                    labels=getattr(langfuse_obj, "labels", []) or [],
                    metadata={},
                    version=getattr(langfuse_obj, "version", None),
                    _langfuse_obj=langfuse_obj,
                )
                self._cache[cache_key] = prompt_object
                self._cache_timestamps[cache_key] = time.time()
                logger.info(
                    f"Loaded prompt '{name}' from Langfuse (v{prompt_object.version or '?'})"
                )
                return prompt_object
            except Exception as e:
                logger.warning(
                    f"Failed to fetch '{name}' from Langfuse: {e}. "
                    f"Falling back to local file."
                )

        # 2. Try local .json file (full prompt with config)
        json_path = self.prompts_dir / f"{name}.json"
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            prompt_object = PromptObject(
                name=name,
                prompt=data.get("prompt", ""),
                config=data.get("config", {}),
                labels=data.get("labels", []),
                metadata=data.get("metadata", {}),
                version=None,
                _langfuse_obj=None,
            )
            self._cache[cache_key] = prompt_object
            self._cache_timestamps[cache_key] = time.time()
            logger.info(f"Loaded prompt '{name}' from local JSON: {json_path}")
            return prompt_object

        # 3. Not found anywhere
        raise ValueError(
            f"Prompt '{name}' not found in Langfuse or local files "
            f"(checked: {json_path})"
        )

    def get_text(self, name: str, version: int | None = None) -> str:
        """Convenience method to get just the prompt text.

        Args:
            name: Prompt name
            version: Optional version

        Returns:
            Prompt text content
        """
        return self.get(name, version).prompt

    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cache entry is still valid based on TTL.

        Args:
            cache_key: Cache key to check

        Returns:
            True if cache is valid (not expired), False otherwise
        """
        if self.cache_ttl_seconds is None:
            # No TTL configured, cache never expires
            return True

        if cache_key not in self._cache_timestamps:
            # No timestamp recorded, treat as expired
            return False

        age_seconds = time.time() - self._cache_timestamps[cache_key]
        return age_seconds < self.cache_ttl_seconds

    def _invalidate_key(self, cache_key: str) -> None:
        """Remove a specific cache key and its timestamp.

        Args:
            cache_key: Key to invalidate
        """
        if cache_key in self._cache:
            del self._cache[cache_key]
        if cache_key in self._cache_timestamps:
            del self._cache_timestamps[cache_key]

    def get_langfuse_object(self, name: str, version: int | None = None) -> Any | None:
        """Get the raw Langfuse prompt object for trace linkage.

        Use this to attach prompt metadata to Langfuse generations for
        the "Linked Generations" feature.

        Args:
            name: Prompt name (e.g., "financial_expert_prompt")
            version: Optional specific version

        Returns:
            Langfuse prompt object if loaded from Langfuse, None if from local file
        """
        prompt_obj = self.get(name, version)
        return prompt_obj._langfuse_obj
