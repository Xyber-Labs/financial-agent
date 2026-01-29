from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from financial_agent.prompts.loader import PromptLoader
from financial_agent.prompts.models import PromptObject


@dataclass(frozen=True)
class PromptContainer:
    """Holds all prompts loaded from PromptLoader.

    All prompts are loaded from Langfuse with local file fallback.
    This enables hot-reloading and version tracking for any prompt.

    String fields provide convenient direct access to prompt text.
    Use get_object() for full PromptObject with config/metadata.
    """

    # === Financial prompts ===
    financial_expert_prompt: str
    financial_analysis_request_template: str  # Template with placeholders

    # Reference to loader for prompt object access
    _loader: PromptLoader | None = field(
        default=None, repr=False, compare=False
    )

    def get_object(self, name: str) -> PromptObject:
        """Get full PromptObject with config and metadata.

        Args:
            name: Prompt name (e.g., "financial_expert_prompt")

        Returns:
            PromptObject with prompt text, config, labels, metadata

        Raises:
            ValueError: If loader not available or prompt not found
        """
        if self._loader is None:
            raise ValueError(
                "PromptLoader not available - container created without loader"
            )
        return self._loader.get(name)

    def get_config(self, name: str) -> dict[str, Any]:
        """Get config dict for a prompt.

        Args:
            name: Prompt name

        Returns:
            Config dict (may be empty if no config defined)
        """
        return self.get_object(name).config

    def get_langfuse_object(self, name: str) -> Any | None:
        """Get raw Langfuse prompt object for trace linkage.

        Use this to attach prompt metadata to Langfuse generations
        for the "Linked Generations" feature.

        Args:
            name: Prompt name (e.g., "financial_expert_prompt")

        Returns:
            Langfuse prompt object or None if loaded from local file
        """
        if self._loader is None:
            return None
        return self._loader.get_langfuse_object(name)

    # Backwards compatibility alias
    def get_prompt_object(self, name: str) -> Any | None:
        """Alias for get_langfuse_object() - for backwards compatibility."""
        return self.get_langfuse_object(name)

    @classmethod
    def from_loader(
        cls, loader: PromptLoader, versions: dict[str, int] | None = None
    ) -> PromptContainer:
        """Creates a PromptContainer by fetching prompts from the loader.

        Args:
            loader: PromptLoader instance
            versions: Optional dict mapping prompt names to specific versions

        Returns:
            PromptContainer with all prompts loaded
        """
        versions = versions or {}

        def _get(name: str) -> str:
            """Helper to fetch prompt text with optional version override."""
            return loader.get_text(name, version=versions.get(name))

        return cls(
            # Financial prompts
            financial_expert_prompt=_get("financial_expert_prompt"),
            financial_analysis_request_template=_get(
                "financial_analysis_request_template"
            ),
            # Store loader reference for prompt object access
            _loader=loader,
        )
