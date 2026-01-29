"""Unit tests for dependency container."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Mocks are set up in conftest.py which is loaded before this file
from financial_agent.dependencies import DependencyContainer, get_dependencies


class TestDependencyContainerGetLLMWithFallbacks:
    """Tests for _get_llm_with_fallbacks static method."""

    def test_returns_none_for_none_input(self):
        """Returns None when model_names is None."""
        result = DependencyContainer._get_llm_with_fallbacks(None)
        assert result is None

    def test_returns_none_for_empty_list(self):
        """Returns None when model_names is empty list."""
        result = DependencyContainer._get_llm_with_fallbacks([])
        assert result is None

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    def test_single_model_returns_without_fallbacks(self, mock_get_models):
        """Single model returns without fallback chain."""
        mock_llm = MagicMock()
        mock_get_models.return_value = [mock_llm]

        result = DependencyContainer._get_llm_with_fallbacks(["gpt-4"])

        assert result is mock_llm
        mock_llm.with_fallbacks.assert_not_called()

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    def test_multiple_models_creates_fallback_chain(self, mock_get_models):
        """Multiple models create fallback chain."""
        mock_primary = MagicMock()
        mock_fallback1 = MagicMock()
        mock_fallback2 = MagicMock()
        mock_chained = MagicMock()

        mock_get_models.return_value = [mock_primary, mock_fallback1, mock_fallback2]
        mock_primary.with_fallbacks.return_value = mock_chained

        result = DependencyContainer._get_llm_with_fallbacks(
            ["gpt-4", "gpt-3.5-turbo", "claude-3-sonnet"]
        )

        mock_primary.with_fallbacks.assert_called_once_with([mock_fallback1, mock_fallback2])
        assert result is mock_chained

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    def test_two_models_creates_fallback_chain(self, mock_get_models):
        """Two models create simple fallback chain."""
        mock_primary = MagicMock()
        mock_fallback = MagicMock()
        mock_chained = MagicMock()

        mock_get_models.return_value = [mock_primary, mock_fallback]
        mock_primary.with_fallbacks.return_value = mock_chained

        result = DependencyContainer._get_llm_with_fallbacks(["gpt-4", "gpt-3.5-turbo"])

        mock_primary.with_fallbacks.assert_called_once_with([mock_fallback])
        assert result is mock_chained


class TestDependencyContainerCreate:
    """Tests for DependencyContainer.create async factory method."""

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    async def test_create_with_valid_settings(self, mock_get_models):
        """Successfully create container with valid settings."""
        mock_llm = MagicMock()
        mock_get_models.return_value = [mock_llm]

        mock_mcp = AsyncMock()
        mock_settings = MagicMock()
        mock_settings.CHAT_MODELS = ["gpt-4"]
        mock_prompts = MagicMock()

        container = await DependencyContainer.create(
            mcp_client=mock_mcp,
            settings=mock_settings,
            prompts=mock_prompts,
        )

        assert container is not None
        assert container.mcp_client is mock_mcp
        assert container.settings is mock_settings
        assert container.prompts is mock_prompts
        assert container.chat_llm is mock_llm

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    async def test_create_fails_when_no_llm(self, mock_get_models):
        """Raise RuntimeError when LLM fails to initialize."""
        mock_get_models.return_value = []

        mock_mcp = AsyncMock()
        mock_settings = MagicMock()
        mock_settings.CHAT_MODELS = []
        mock_prompts = MagicMock()

        with pytest.raises(RuntimeError) as exc_info:
            await DependencyContainer.create(
                mcp_client=mock_mcp,
                settings=mock_settings,
                prompts=mock_prompts,
            )

        assert "Primary chat model failed to initialize" in str(exc_info.value)

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    async def test_container_is_frozen_dataclass(self, mock_get_models):
        """Container is a frozen dataclass (immutable)."""
        mock_llm = MagicMock()
        mock_get_models.return_value = [mock_llm]

        mock_mcp = AsyncMock()
        mock_settings = MagicMock()
        mock_settings.CHAT_MODELS = ["gpt-4"]
        mock_prompts = MagicMock()

        container = await DependencyContainer.create(
            mcp_client=mock_mcp,
            settings=mock_settings,
            prompts=mock_prompts,
        )

        # Attempting to modify should raise an error
        with pytest.raises(AttributeError):
            container.chat_llm = MagicMock()


class TestGetDependencies:
    """Tests for get_dependencies FastAPI dependency function."""

    def test_returns_dependencies_from_app_state(self):
        """Returns dependencies from request.app.state."""
        mock_container = MagicMock()
        mock_request = MagicMock()
        mock_request.app.state.dependencies = mock_container

        result = get_dependencies(mock_request)

        assert result is mock_container

    def test_accesses_correct_state_attribute(self):
        """Accesses app.state.dependencies attribute."""
        mock_container = MagicMock()
        mock_app = MagicMock()
        mock_app.state.dependencies = mock_container
        mock_request = MagicMock()
        mock_request.app = mock_app

        result = get_dependencies(mock_request)

        assert result is mock_container


class TestDependencyContainerDataclass:
    """Tests for DependencyContainer dataclass attributes."""

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    async def test_has_all_required_attributes(self, mock_get_models):
        """Container has all required attributes."""
        mock_llm = MagicMock()
        mock_get_models.return_value = [mock_llm]

        mock_mcp = AsyncMock()
        mock_settings = MagicMock()
        mock_settings.CHAT_MODELS = ["gpt-4"]
        mock_prompts = MagicMock()

        container = await DependencyContainer.create(
            mcp_client=mock_mcp,
            settings=mock_settings,
            prompts=mock_prompts,
        )

        assert hasattr(container, "settings")
        assert hasattr(container, "mcp_client")
        assert hasattr(container, "chat_llm")
        assert hasattr(container, "prompts")

    @patch("financial_agent.dependencies.get_multiple_model_instances")
    async def test_uses_slots(self, mock_get_models):
        """Container uses __slots__ for memory efficiency."""
        mock_llm = MagicMock()
        mock_get_models.return_value = [mock_llm]

        mock_mcp = AsyncMock()
        mock_settings = MagicMock()
        mock_settings.CHAT_MODELS = ["gpt-4"]
        mock_prompts = MagicMock()

        container = await DependencyContainer.create(
            mcp_client=mock_mcp,
            settings=mock_settings,
            prompts=mock_prompts,
        )

        # Slots-enabled classes don't have __dict__
        assert hasattr(container, "__slots__") or not hasattr(container, "__dict__")
