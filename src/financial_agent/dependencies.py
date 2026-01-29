from __future__ import annotations

import logging
from dataclasses import dataclass

from fastapi import Request
from financial_agent.vendor.mcp_client import McpClient
from financial_agent.vendor.model_registry import get_multiple_model_instances
from langchain_core.language_models import BaseChatModel

from financial_agent.config import AppSettings
from financial_agent.prompts.container import PromptContainer

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DependencyContainer:
    """Container for truly re-used global parts."""

    settings: AppSettings
    mcp_client: McpClient
    chat_llm: BaseChatModel
    prompts: PromptContainer

    @classmethod
    async def create(
        cls,
        mcp_client: McpClient,
        settings: AppSettings,
        prompts: PromptContainer,
    ) -> DependencyContainer:
        """Create dependency container.

        Args:
            mcp_client: MCP client instance
            settings: Application settings
            prompts: Prompt container

        Returns:
            Initialized DependencyContainer
        """
        logger.info("Initializing dependency container...")

        # Initialize models
        chat_llm = cls._get_llm_with_fallbacks(settings.CHAT_MODELS)
        if not chat_llm:
            raise RuntimeError(
                "Primary chat model failed to initialize. Application cannot start."
            )

        logger.info("Dependencies initialized successfully.")

        return cls(
            settings=settings,
            mcp_client=mcp_client,
            chat_llm=chat_llm,
            prompts=prompts,
        )

    @staticmethod
    def _get_llm_with_fallbacks(
        model_names: list[str] | None,
    ) -> BaseChatModel | None:
        """Return a chat model with fallbacks if multiple are configured.

        Args:
            model_names: List of model names, first is primary

        Returns:
            Chat model instance with fallbacks, or None if no models configured
        """
        if not model_names:
            return None
        llm_list = get_multiple_model_instances(model_names)
        # Chain models with fallbacks: first is primary, rest are fallbacks
        if len(llm_list) > 1:
            return llm_list[0].with_fallbacks(llm_list[1:])
        return llm_list[0]


def get_dependencies(request: Request) -> DependencyContainer:
    """FastAPI dependency to get the dependency container.

    Args:
        request: FastAPI request object

    Returns:
        DependencyContainer instance
    """
    return request.app.state.dependencies
