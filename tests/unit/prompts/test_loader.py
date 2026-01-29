"""Unit tests for PromptLoader."""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from financial_agent.prompts.loader import PromptLoader
from financial_agent.prompts.models import PromptObject


class TestPromptLoaderInit:
    """Tests for PromptLoader initialization."""

    def test_init_with_langfuse_client(self, tmp_path):
        """Initialize with Langfuse client."""
        mock_client = MagicMock()
        loader = PromptLoader(
            langfuse_client=mock_client,
            prompts_dir=tmp_path,
        )
        assert loader.langfuse is mock_client
        assert loader.prompts_dir == tmp_path
        assert loader.cache_ttl_seconds is None

    def test_init_without_langfuse_client(self, tmp_path):
        """Initialize without Langfuse client (local-only mode)."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=tmp_path,
        )
        assert loader.langfuse is None

    def test_init_with_cache_ttl(self, tmp_path):
        """Initialize with cache TTL."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=tmp_path,
            cache_ttl_seconds=300,
        )
        assert loader.cache_ttl_seconds == 300

    def test_init_empty_cache(self, tmp_path):
        """Loader starts with empty cache."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=tmp_path,
        )
        assert loader._cache == {}
        assert loader._cache_timestamps == {}


class TestPromptLoaderLangfuse:
    """Tests for loading prompts from Langfuse."""

    def test_load_from_langfuse_success(self, tmp_path, mock_langfuse_client):
        """Successfully load prompt from Langfuse."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client,
            prompts_dir=tmp_path,
        )

        result = loader.get("test_prompt")

        assert result is not None
        assert result.name == "test_prompt"
        assert result.prompt == "You are a financial expert..."
        assert result._langfuse_obj is not None
        mock_langfuse_client.get_prompt.assert_called_once_with("test_prompt", version=None)

    def test_load_from_langfuse_with_version(self, tmp_path, mock_langfuse_client):
        """Load specific version from Langfuse."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client,
            prompts_dir=tmp_path,
        )

        loader.get("test_prompt", version=2)

        mock_langfuse_client.get_prompt.assert_called_once_with("test_prompt", version=2)

    def test_langfuse_prompt_includes_config(self, tmp_path, mock_langfuse_client):
        """Langfuse prompt includes config from response."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client,
            prompts_dir=tmp_path,
        )

        result = loader.get("test_prompt")

        assert result.config == {"temperature": 0.2}

    def test_langfuse_prompt_includes_labels(self, tmp_path, mock_langfuse_client):
        """Langfuse prompt includes labels."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client,
            prompts_dir=tmp_path,
        )

        result = loader.get("test_prompt")

        assert result.labels == ["production"]

    def test_langfuse_prompt_includes_version(self, tmp_path, mock_langfuse_client):
        """Langfuse prompt includes version number."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client,
            prompts_dir=tmp_path,
        )

        result = loader.get("test_prompt")

        assert result.version == 1


class TestPromptLoaderLocalFallback:
    """Tests for falling back to local files."""

    def test_fallback_to_local_on_langfuse_error(self, prompts_dir, mock_langfuse_client_failing):
        """Fall back to local file when Langfuse fails."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client_failing,
            prompts_dir=prompts_dir,
        )

        result = loader.get("financial_expert_prompt")

        assert result is not None
        assert result._langfuse_obj is None  # Loaded from local
        assert "financial expert" in result.prompt.lower()

    def test_load_local_json_without_langfuse(self, prompts_dir):
        """Load from local JSON when no Langfuse client."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get("financial_expert_prompt")

        assert result is not None
        assert result.name == "financial_expert_prompt"
        assert result._langfuse_obj is None

    def test_local_json_includes_config(self, prompts_dir):
        """Local JSON prompt includes config."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get("financial_expert_prompt")

        assert result.config == {"temperature": 0.2}

    def test_local_json_includes_labels(self, prompts_dir):
        """Local JSON prompt includes labels."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get("financial_expert_prompt")

        assert result.labels == ["production"]

    def test_local_json_includes_metadata(self, prompts_dir):
        """Local JSON prompt includes metadata."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get("financial_expert_prompt")

        assert "description" in result.metadata


class TestPromptLoaderNotFound:
    """Tests for prompt not found scenarios."""

    def test_not_found_raises_valueerror(self, tmp_path):
        """Raise ValueError when prompt not found anywhere."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=tmp_path,
        )

        with pytest.raises(ValueError) as exc_info:
            loader.get("nonexistent_prompt")

        assert "not found" in str(exc_info.value).lower()

    def test_not_found_error_includes_prompt_name(self, tmp_path):
        """Error message includes the prompt name."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=tmp_path,
        )

        with pytest.raises(ValueError) as exc_info:
            loader.get("my_missing_prompt")

        assert "my_missing_prompt" in str(exc_info.value)

    def test_not_found_error_includes_checked_path(self, tmp_path):
        """Error message includes the path that was checked."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=tmp_path,
        )

        with pytest.raises(ValueError) as exc_info:
            loader.get("missing")

        assert "missing.json" in str(exc_info.value)


class TestPromptLoaderCaching:
    """Tests for prompt caching behavior."""

    def test_prompt_is_cached(self, prompts_dir):
        """Loaded prompt is cached."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        loader.get("financial_expert_prompt")

        assert "financial_expert_prompt" in loader._cache

    def test_cached_prompt_returned_on_second_call(self, prompts_dir):
        """Second call returns cached prompt."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result1 = loader.get("financial_expert_prompt")
        result2 = loader.get("financial_expert_prompt")

        assert result1 is result2  # Same object

    def test_versioned_prompt_has_unique_cache_key(self, tmp_path, mock_langfuse_client):
        """Versioned prompts have unique cache keys."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client,
            prompts_dir=tmp_path,
        )

        loader.get("test_prompt", version=1)
        loader.get("test_prompt", version=2)

        assert "test_prompt:1" in loader._cache
        assert "test_prompt:2" in loader._cache

    def test_cache_timestamp_recorded(self, prompts_dir):
        """Cache timestamp is recorded."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        before = time.time()
        loader.get("financial_expert_prompt")
        after = time.time()

        timestamp = loader._cache_timestamps.get("financial_expert_prompt")
        assert timestamp is not None
        assert before <= timestamp <= after


class TestPromptLoaderCacheTTL:
    """Tests for cache TTL behavior."""

    def test_cache_valid_without_ttl(self, prompts_dir):
        """Cache is always valid when no TTL configured."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
            cache_ttl_seconds=None,
        )

        loader.get("financial_expert_prompt")

        assert loader._is_cache_valid("financial_expert_prompt") is True

    def test_cache_valid_before_ttl_expires(self, prompts_dir):
        """Cache is valid before TTL expires."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
            cache_ttl_seconds=60,
        )

        loader.get("financial_expert_prompt")

        assert loader._is_cache_valid("financial_expert_prompt") is True

    def test_cache_invalid_after_ttl_expires(self, prompts_dir):
        """Cache is invalid after TTL expires."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
            cache_ttl_seconds=0,  # Immediate expiry
        )

        loader.get("financial_expert_prompt")
        time.sleep(0.1)  # Small delay

        assert loader._is_cache_valid("financial_expert_prompt") is False

    def test_expired_cache_triggers_refetch(self, prompts_dir):
        """Expired cache triggers refetch."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
            cache_ttl_seconds=0,
        )

        loader.get("financial_expert_prompt")
        old_timestamp = loader._cache_timestamps["financial_expert_prompt"]

        time.sleep(0.1)
        loader.get("financial_expert_prompt")
        new_timestamp = loader._cache_timestamps["financial_expert_prompt"]

        assert new_timestamp > old_timestamp

    def test_invalidate_key_removes_cache_entry(self, prompts_dir):
        """_invalidate_key removes cache entry."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        loader.get("financial_expert_prompt")
        loader._invalidate_key("financial_expert_prompt")

        assert "financial_expert_prompt" not in loader._cache
        assert "financial_expert_prompt" not in loader._cache_timestamps


class TestPromptLoaderConvenienceMethods:
    """Tests for convenience methods."""

    def test_get_text_returns_string(self, prompts_dir):
        """get_text returns only the prompt text."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get_text("financial_expert_prompt")

        assert isinstance(result, str)
        assert "financial expert" in result.lower()

    def test_get_langfuse_object_returns_raw_object(self, tmp_path, mock_langfuse_client):
        """get_langfuse_object returns raw Langfuse object."""
        loader = PromptLoader(
            langfuse_client=mock_langfuse_client,
            prompts_dir=tmp_path,
        )

        result = loader.get_langfuse_object("test_prompt")

        assert result is not None
        assert result.prompt == "You are a financial expert..."

    def test_get_langfuse_object_none_for_local(self, prompts_dir):
        """get_langfuse_object returns None for locally loaded prompt."""
        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get_langfuse_object("financial_expert_prompt")

        assert result is None


class TestPromptLoaderEdgeCases:
    """Tests for edge cases and error handling."""

    def test_missing_config_in_langfuse_defaults_to_empty(self, tmp_path):
        """Missing config in Langfuse response defaults to empty dict."""
        mock_prompt = MagicMock(spec=["prompt", "labels", "version"])
        mock_prompt.prompt = "Test prompt"
        mock_prompt.labels = []
        mock_prompt.version = 1
        # config attribute missing from spec

        mock_client = MagicMock()
        mock_client.get_prompt = MagicMock(return_value=mock_prompt)

        loader = PromptLoader(
            langfuse_client=mock_client,
            prompts_dir=tmp_path,
        )

        result = loader.get("test_prompt")

        assert result.config == {}

    def test_missing_labels_in_langfuse_defaults_to_empty(self, tmp_path):
        """Missing labels in Langfuse response defaults to empty list."""
        mock_prompt = MagicMock(spec=["prompt", "config", "version"])
        mock_prompt.prompt = "Test prompt"
        mock_prompt.config = {}
        mock_prompt.version = 1
        # labels attribute missing from spec

        mock_client = MagicMock()
        mock_client.get_prompt = MagicMock(return_value=mock_prompt)

        loader = PromptLoader(
            langfuse_client=mock_client,
            prompts_dir=tmp_path,
        )

        result = loader.get("test_prompt")

        assert result.labels == []

    def test_local_json_missing_optional_fields(self, tmp_path):
        """Local JSON with missing optional fields uses defaults."""
        prompts_dir = tmp_path / "prompts"
        prompts_dir.mkdir()

        minimal_prompt = {"prompt": "Minimal prompt text"}
        (prompts_dir / "minimal.json").write_text(json.dumps(minimal_prompt))

        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get("minimal")

        assert result.prompt == "Minimal prompt text"
        assert result.config == {}
        assert result.labels == []
        assert result.metadata == {}

    def test_unicode_prompt_content(self, tmp_path):
        """Handle Unicode content in prompts."""
        prompts_dir = tmp_path / "prompts"
        prompts_dir.mkdir()

        unicode_prompt = {"prompt": "Analyze financial data with emojis: 📈💰🏦"}
        (prompts_dir / "unicode.json").write_text(json.dumps(unicode_prompt), encoding="utf-8")

        loader = PromptLoader(
            langfuse_client=None,
            prompts_dir=prompts_dir,
        )

        result = loader.get("unicode")

        assert "📈💰🏦" in result.prompt
