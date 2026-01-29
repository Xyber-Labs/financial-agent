"""Unit tests for application configuration."""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest

# Set required env var before importing config module
os.environ.setdefault("CHAT_MODELS", '["gpt-4"]')

from financial_agent.config import AppSettings


class TestAppSettingsJsonParsing:
    """Tests for JSON list parsing from environment variables."""

    def test_parse_json_list_from_string(self):
        """Parse valid JSON array string."""
        result = AppSettings.parse_json_list('["model1", "model2"]')
        assert result == ["model1", "model2"]

    def test_parse_json_list_with_quotes(self):
        """Parse JSON array with surrounding quotes."""
        result = AppSettings.parse_json_list('"[\"model1\", \"model2\"]"')
        assert result == ["model1", "model2"]

    def test_parse_json_list_single_quotes(self):
        """Parse JSON array with single surrounding quotes."""
        result = AppSettings.parse_json_list("'[\"model1\", \"model2\"]'")
        assert result == ["model1", "model2"]

    def test_parse_json_list_already_list(self):
        """Pass through if already a list."""
        input_list = ["model1", "model2"]
        result = AppSettings.parse_json_list(input_list)
        assert result == input_list

    def test_parse_json_list_none(self):
        """Return None for None input."""
        result = AppSettings.parse_json_list(None)
        assert result is None

    def test_parse_json_list_none_string(self):
        """Return None for 'none' string."""
        result = AppSettings.parse_json_list("none")
        assert result is None

    def test_parse_json_list_none_string_uppercase(self):
        """Return None for 'None' string (case insensitive)."""
        result = AppSettings.parse_json_list("None")
        assert result is None

    def test_parse_json_list_empty_string(self):
        """Return None for empty string."""
        result = AppSettings.parse_json_list("")
        assert result is None

    def test_parse_json_list_whitespace_string(self):
        """Return None for whitespace-only string."""
        result = AppSettings.parse_json_list("   ")
        assert result is None

    def test_parse_json_list_single_value_not_json(self):
        """Single non-JSON value becomes single-item list."""
        result = AppSettings.parse_json_list("gemini-2.0-flash")
        assert result == ["gemini-2.0-flash"]

    def test_parse_json_list_invalid_json_treated_as_single(self):
        """Invalid JSON is treated as single-item list."""
        result = AppSettings.parse_json_list("not-valid-json")
        assert result == ["not-valid-json"]

    def test_parse_json_list_complex_model_names(self):
        """Parse complex model name patterns."""
        result = AppSettings.parse_json_list('["gpt-4-turbo-preview", "claude-3-opus-20240229"]')
        assert result == ["gpt-4-turbo-preview", "claude-3-opus-20240229"]


class TestAppSettingsEnvironment:
    """Tests for loading settings from environment."""

    def test_chat_models_required(self):
        """CHAT_MODELS is a required field."""
        # Clear any existing env vars that might interfere
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith("CHAT_MODELS") and not k.startswith("LANGFUSE")
        }
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(Exception):  # ValidationError
                AppSettings(_env_file=None)

    def test_langfuse_settings_optional(self):
        """Langfuse settings are optional."""
        env = {
            "CHAT_MODELS": '["gpt-4"]',
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings(_env_file=None)
            assert settings.LANGFUSE_SECRET_KEY is None
            assert settings.LANGFUSE_PUBLIC_KEY is None
            assert settings.LANGFUSE_BASE_URL is None

    def test_langfuse_timeout_default(self):
        """Langfuse timeout has default value."""
        env = {
            "CHAT_MODELS": '["gpt-4"]',
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings()
            assert settings.LANGFUSE_TIMEOUT == 15

    def test_prompt_cache_ttl_default_none(self):
        """Prompt cache TTL defaults to None (no expiry)."""
        env = {
            "CHAT_MODELS": '["gpt-4"]',
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings(_env_file=None)
            assert settings.PROMPT_CACHE_TTL_MINUTES is None

    def test_prompt_cache_ttl_from_env(self):
        """Prompt cache TTL can be set from environment."""
        env = {
            "CHAT_MODELS": '["gpt-4"]',
            "PROMPT_CACHE_TTL_MINUTES": "60",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings()
            assert settings.PROMPT_CACHE_TTL_MINUTES == 60

    def test_extra_env_vars_ignored(self):
        """Extra environment variables are ignored."""
        env = {
            "CHAT_MODELS": '["gpt-4"]',
            "UNKNOWN_SETTING": "value",
            "ANOTHER_UNKNOWN": "123",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings()
            assert settings.CHAT_MODELS == ["gpt-4"]
            assert not hasattr(settings, "UNKNOWN_SETTING")


class TestAppSettingsModelLists:
    """Tests for model list configurations."""

    def test_single_chat_model(self):
        """Single chat model is valid."""
        env = {
            "CHAT_MODELS": '["gpt-4"]',
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings()
            assert settings.CHAT_MODELS == ["gpt-4"]

    def test_multiple_chat_models_for_fallback(self):
        """Multiple chat models for fallback chain."""
        env = {
            "CHAT_MODELS": '["gpt-4", "gpt-3.5-turbo", "claude-3-sonnet"]',
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings()
            assert len(settings.CHAT_MODELS) == 3
            assert settings.CHAT_MODELS[0] == "gpt-4"  # Primary

    def test_single_model_without_json_array(self):
        """Single model name without JSON array requires valid JSON for env parsing.

        Note: pydantic-settings parses the env var as JSON first before the
        field validator runs. A plain string like "gpt-4" is not valid JSON,
        so it must be wrapped in an array: ["gpt-4"]
        """
        env = {
            "CHAT_MODELS": '["gpt-4"]',  # Must be valid JSON array
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings()
            assert settings.CHAT_MODELS == ["gpt-4"]


class TestAppSettingsLangfuse:
    """Tests for Langfuse configuration."""

    def test_langfuse_full_config(self):
        """Full Langfuse configuration."""
        env = {
            "CHAT_MODELS": '["gpt-4"]',
            "LANGFUSE_SECRET_KEY": "sk-test-secret",
            "LANGFUSE_PUBLIC_KEY": "pk-test-public",
            "LANGFUSE_BASE_URL": "https://cloud.langfuse.com",
            "LANGFUSE_TIMEOUT": "30",
            "LANGFUSE_TRACING_ENVIRONMENT": "production",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings()
            assert settings.LANGFUSE_SECRET_KEY == "sk-test-secret"
            assert settings.LANGFUSE_PUBLIC_KEY == "pk-test-public"
            assert settings.LANGFUSE_BASE_URL == "https://cloud.langfuse.com"
            assert settings.LANGFUSE_TIMEOUT == 30
            assert settings.LANGFUSE_TRACING_ENVIRONMENT == "production"
