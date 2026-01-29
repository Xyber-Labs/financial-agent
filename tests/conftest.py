"""Pytest configuration and fixtures for financial-agent tests."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest


# ============================================================================
# Environment Setup - Must happen before imports
# ============================================================================

# Set required env var before any financial_agent imports
os.environ.setdefault("CHAT_MODELS", '["gpt-4"]')


# ============================================================================
# Mock Vendor Modules - Must happen before financial_agent imports
# ============================================================================

class MockMcpServerConnectionError(Exception):
    """Mock MCP server connection error."""
    pass


class MockMcpClientError(Exception):
    """Mock MCP client error."""
    pass


# Create mock vendor module with exceptions as proper classes
class _MockMcpModule:
    """Mock module for financial_agent.vendor.mcp_client."""
    McpServerConnectionError = MockMcpServerConnectionError
    McpClientError = MockMcpClientError
    McpClient = MagicMock


_mock_vendor_mcp = _MockMcpModule()

if "financial_agent.vendor.mcp_client" not in sys.modules:
    sys.modules["financial_agent.vendor.mcp_client"] = _mock_vendor_mcp
    sys.modules["financial_agent.vendor.mcp_client.config"] = _mock_vendor_mcp
    sys.modules["financial_agent.vendor.mcp_client.client"] = _mock_vendor_mcp

_mock_model_registry = MagicMock()
_mock_model_registry.get_multiple_model_instances = MagicMock(return_value=[MagicMock()])

if "financial_agent.vendor.model_registry" not in sys.modules:
    sys.modules["financial_agent.vendor.model_registry"] = _mock_model_registry


# Export the exception class so tests can use it
@pytest.fixture
def McpServerConnectionError():
    """Provide the mock MCP server connection error class for tests."""
    return MockMcpServerConnectionError


# ============================================================================
# Sample AAVE Data Fixtures
# ============================================================================


@pytest.fixture
def sample_aave_data() -> dict[str, Any]:
    """Sample AAVE market data for testing.

    Returns realistic data structure from MCP server.
    """
    return {
        "data": [
            {
                "network": "Ethereum",
                "reserves": [
                    {
                        "symbol": "WETH",
                        "address": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
                        "liquidityRate": "0.0215",
                        "variableBorrowRate": "0.0312",
                        "stableBorrowRate": "0.045",
                        "availableLiquidity": "125000000",
                        "totalDebt": "89000000",
                        "decimals": 18,
                    },
                    {
                        "symbol": "USDT",
                        "address": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
                        "liquidityRate": "0.0485",
                        "variableBorrowRate": "0.0621",
                        "stableBorrowRate": "0.075",
                        "availableLiquidity": "450000000",
                        "totalDebt": "210000000",
                        "decimals": 6,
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
                        "variableBorrowRate": "0.0289",
                        "stableBorrowRate": "0.042",
                        "availableLiquidity": "35000000",
                        "totalDebt": "18000000",
                        "decimals": 18,
                    },
                    {
                        "symbol": "USDC",
                        "address": "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174",
                        "liquidityRate": "0.0512",
                        "variableBorrowRate": "0.0678",
                        "stableBorrowRate": "0.08",
                        "availableLiquidity": "180000000",
                        "totalDebt": "95000000",
                        "decimals": 6,
                    },
                ],
            },
        ]
    }


@pytest.fixture
def sample_aave_data_empty() -> dict[str, Any]:
    """Empty AAVE data response for testing edge cases."""
    return {"data": []}


@pytest.fixture
def sample_aave_data_no_reserves() -> dict[str, Any]:
    """AAVE data with networks but no reserves."""
    return {"data": [{"network": "Ethereum", "reserves": []}]}


# ============================================================================
# Schema Fixtures
# ============================================================================


@pytest.fixture
def sample_financial_request():
    """Sample financial advice request for testing."""
    from financial_agent.schemas.finance import FinancialAdviceRequest

    return FinancialAdviceRequest(
        tokens=["WETH", "USDT"],
        amounts=["100", "1000"],
        blockchains=["Ethereum", "Polygon"],
        risk_tolerance="moderate",
        investment_horizon=1440,
    )


@pytest.fixture
def sample_investment_option():
    """Sample investment option matching AAVE data."""
    from financial_agent.schemas.finance import InvestmentOption

    return InvestmentOption(
        protocol="AAVE v3",
        apy="4.85%",
        risk_level="Low",
        liquidity_score="High",
        gas_estimate="$12.50",
        description="USDT supply on Ethereum mainnet",
        address="0xdAC17F958D2ee523a2206206994597C13D831ec7",
        network="Ethereum",
        symbol="USDT",
    )


@pytest.fixture
def sample_investment_option_invalid_address():
    """Investment option with hallucinated (invalid) address."""
    from financial_agent.schemas.finance import InvestmentOption

    return InvestmentOption(
        protocol="AAVE v3",
        apy="5.0%",
        risk_level="Low",
        liquidity_score="High",
        gas_estimate="$10",
        description="Test option",
        address="0x0000000000000000000000000000000000000000",  # Invalid
        network="Ethereum",
        symbol="USDT",
    )


@pytest.fixture
def sample_financial_response(sample_investment_option):
    """Sample financial advice response for testing."""
    from financial_agent.schemas.finance import FinancialAdviceResponse

    return FinancialAdviceResponse(
        analysis_summary="Based on your moderate risk tolerance, USDT supply offers stable returns.",
        recommended_option=sample_investment_option,
        alternative_options=[],
        risk_assessment="Low risk with stable returns",
        expected_returns="4.85% APY",
    )


# ============================================================================
# Mock Fixtures
# ============================================================================


@pytest.fixture
def mock_mcp_client(sample_aave_data):
    """Mock MCP client that returns sample AAVE data."""
    mock_tool = AsyncMock()
    mock_tool.name = "get_comprehensive_aave_data"
    mock_tool.ainvoke = AsyncMock(return_value=json.dumps(sample_aave_data))

    mock_client = AsyncMock()
    mock_client.get_all_tools_from_server = AsyncMock(return_value=[mock_tool])

    return mock_client


@pytest.fixture
def mock_mcp_client_no_tool():
    """Mock MCP client with no AAVE data tool."""
    mock_client = AsyncMock()
    mock_client.get_all_tools_from_server = AsyncMock(return_value=[])
    return mock_client


@pytest.fixture
def mock_mcp_client_empty_data(sample_aave_data_empty):
    """Mock MCP client that returns empty AAVE data."""
    mock_tool = AsyncMock()
    mock_tool.name = "get_comprehensive_aave_data"
    mock_tool.ainvoke = AsyncMock(return_value=json.dumps(sample_aave_data_empty))

    mock_client = AsyncMock()
    mock_client.get_all_tools_from_server = AsyncMock(return_value=[mock_tool])

    return mock_client


@pytest.fixture
def mock_chat_llm(sample_financial_response):
    """Mock chat LLM that returns valid financial advice."""
    mock_response = MagicMock()
    mock_response.content = sample_financial_response.model_dump_json()

    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    return mock_llm


@pytest.fixture
def mock_chat_llm_invalid_response(sample_investment_option_invalid_address):
    """Mock chat LLM that returns advice with hallucinated address."""
    from financial_agent.schemas.finance import FinancialAdviceResponse

    response = FinancialAdviceResponse(
        analysis_summary="Investment recommendation with invalid address",
        recommended_option=sample_investment_option_invalid_address,
        alternative_options=[],
        risk_assessment="N/A",
        expected_returns="N/A",
    )

    mock_response = MagicMock()
    mock_response.content = response.model_dump_json()

    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    return mock_llm


@pytest.fixture
def mock_langfuse_client():
    """Mock Langfuse client for prompt loading."""
    mock_prompt = MagicMock()
    mock_prompt.prompt = "You are a financial expert..."
    mock_prompt.config = {"temperature": 0.2}
    mock_prompt.labels = ["production"]
    mock_prompt.version = 1

    mock_client = MagicMock()
    mock_client.get_prompt = MagicMock(return_value=mock_prompt)

    return mock_client


@pytest.fixture
def mock_langfuse_client_failing():
    """Mock Langfuse client that raises exceptions."""
    mock_client = MagicMock()
    mock_client.get_prompt = MagicMock(side_effect=Exception("Langfuse unavailable"))
    return mock_client


# ============================================================================
# Prompt Fixtures
# ============================================================================


@pytest.fixture
def prompts_dir(tmp_path) -> Path:
    """Create temporary prompts directory with local JSON files."""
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

    # Create financial_analysis_request_template.json
    template_prompt = {
        "prompt": "Tokens: {tokens}\nAmounts: {amounts}",
        "config": {},
        "labels": ["template"],
        "metadata": {"type": "template"},
    }
    (prompts / "financial_analysis_request_template.json").write_text(
        json.dumps(template_prompt)
    )

    return prompts


@pytest.fixture
def mock_prompt_container():
    """Mock PromptContainer for router tests."""
    mock = MagicMock()
    mock.financial_expert_prompt = "You are a financial expert..."
    mock.financial_analysis_request_template = "Tokens: {tokens}\nAmounts: {amounts}\nBlockchains: {blockchains}\nRisk: {risk_tolerance}\nHorizon: {investment_horizon}\nData: {aave_data}\nSchema: {response_schema}"
    mock.get_prompt_object = MagicMock(return_value=None)
    return mock


# ============================================================================
# Dependency Container Fixtures
# ============================================================================


@pytest.fixture
def mock_dependency_container(
    mock_mcp_client, mock_chat_llm, mock_prompt_container
):
    """Mock DependencyContainer for router tests."""
    from unittest.mock import MagicMock

    mock_settings = MagicMock()
    mock_settings.CHAT_MODELS = ["gpt-4"]

    container = MagicMock()
    container.mcp_client = mock_mcp_client
    container.chat_llm = mock_chat_llm
    container.prompts = mock_prompt_container
    container.settings = mock_settings

    return container
