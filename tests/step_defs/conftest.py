"""Shared fixtures and configuration for BDD step definitions."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest


# ============================================================================
# Environment and Mock Setup
# ============================================================================

os.environ.setdefault("CHAT_MODELS", '["gpt-4"]')


class MockMcpServerConnectionError(Exception):
    """Mock MCP server connection error."""
    pass


# Alias for use in fixtures
McpServerConnectionError = MockMcpServerConnectionError


@pytest.fixture(scope="function")
def event_loop():
    """Create event loop for async BDD tests."""
    import asyncio
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def bdd_context() -> dict[str, Any]:
    """Shared context for passing data between BDD steps."""
    return {}


@pytest.fixture
def sample_aave_reserves() -> list[dict[str, Any]]:
    """Sample AAVE reserves data."""
    return [
        {
            "network": "Ethereum",
            "reserves": [
                {
                    "symbol": "WETH",
                    "address": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
                    "liquidityRate": "0.0215",
                },
                {
                    "symbol": "USDT",
                    "address": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
                    "liquidityRate": "0.0485",
                },
                {
                    "symbol": "USDC",
                    "address": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
                    "liquidityRate": "0.0512",
                },
            ],
        },
        {
            "network": "Polygon",
            "reserves": [
                {
                    "symbol": "WETH",
                    "address": "0x7ceB23fD6bC0adD59E62ac25578270cFf1b9f619",
                    "liquidityRate": "0.0198",
                },
                {
                    "symbol": "USDC",
                    "address": "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174",
                    "liquidityRate": "0.0512",
                },
            ],
        },
    ]


@pytest.fixture
def create_mock_mcp_client(sample_aave_reserves):
    """Factory for creating mock MCP clients with configurable behavior."""
    # Import the actual exception from the mocked module
    from financial_agent.vendor.mcp_client import McpServerConnectionError as ActualMcpError

    def _create(
        *,
        aave_data: dict[str, Any] | None = None,
        has_tool: bool = True,
        raises_error: bool = False,
    ) -> AsyncMock:
        if raises_error:
            mock_client = AsyncMock()
            mock_client.get_all_tools_from_server = AsyncMock(
                side_effect=ActualMcpError("Connection failed")
            )
            return mock_client

        if not has_tool:
            mock_client = AsyncMock()
            mock_client.get_all_tools_from_server = AsyncMock(return_value=[])
            return mock_client

        data = aave_data if aave_data is not None else {"data": sample_aave_reserves}

        mock_tool = AsyncMock()
        mock_tool.name = "get_comprehensive_aave_data"
        mock_tool.ainvoke = AsyncMock(return_value=json.dumps(data))

        mock_client = AsyncMock()
        mock_client.get_all_tools_from_server = AsyncMock(return_value=[mock_tool])

        return mock_client

    return _create


@pytest.fixture
def create_mock_llm():
    """Factory for creating mock LLM with configurable responses."""

    def _create(response_content: str) -> AsyncMock:
        mock_response = MagicMock()
        mock_response.content = response_content

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)

        return mock_llm

    return _create


@pytest.fixture
def create_mock_prompts():
    """Factory for creating mock PromptContainer."""

    def _create() -> MagicMock:
        mock = MagicMock()
        mock.financial_expert_prompt = "You are a financial expert..."
        mock.financial_analysis_request_template = (
            "Tokens: {tokens}\n"
            "Amounts: {amounts}\n"
            "Blockchains: {blockchains}\n"
            "Risk: {risk_tolerance}\n"
            "Horizon: {investment_horizon}\n"
            "Data: {aave_data}\n"
            "Schema: {response_schema}"
        )
        mock.get_prompt_object = MagicMock(return_value=None)
        return mock

    return _create


@pytest.fixture
def create_dependency_container(create_mock_mcp_client, create_mock_llm, create_mock_prompts):
    """Factory for creating mock DependencyContainer."""

    def _create(
        *,
        mcp_client: AsyncMock | None = None,
        llm: AsyncMock | None = None,
        prompts: MagicMock | None = None,
    ) -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.CHAT_MODELS = ["gpt-4"]

        container = MagicMock()
        container.mcp_client = mcp_client or create_mock_mcp_client()
        container.chat_llm = llm or create_mock_llm("{}")
        container.prompts = prompts or create_mock_prompts()
        container.settings = mock_settings

        return container

    return _create


@pytest.fixture
def bdd_prompts_dir(tmp_path) -> Path:
    """Create temporary prompts directory for BDD tests."""
    prompts = tmp_path / "prompts"
    prompts.mkdir()

    # Create financial_expert_prompt.json
    expert_prompt = {
        "prompt": "You are a financial expert...",
        "config": {"temperature": 0.2},
        "labels": ["production"],
        "metadata": {"description": "Test prompt"},
    }
    (prompts / "financial_expert_prompt.json").write_text(json.dumps(expert_prompt))

    return prompts
