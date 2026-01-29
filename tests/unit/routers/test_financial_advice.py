"""Unit tests for financial advice router."""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

# Import from conftest which sets up the mocks
from tests.conftest import MockMcpServerConnectionError

from financial_agent.routers.financial_advice import _verify_address, get_investment_advice
from financial_agent.schemas.finance import (
    FinancialAdviceRequest,
    FinancialAdviceResponse,
    InvestmentOption,
)

# Alias for tests - use the same class that's mocked in the vendor module
McpServerConnectionError = MockMcpServerConnectionError


class TestVerifyAddress:
    """Tests for _verify_address function."""

    def test_valid_address_found(self, sample_aave_data, sample_investment_option):
        """Verification passes when address matches symbol in AAVE data."""
        # No exception should be raised
        _verify_address(sample_investment_option, sample_aave_data)

    def test_invalid_address_not_found(self, sample_aave_data):
        """Verification fails when address not in AAVE data."""
        option = InvestmentOption(
            symbol="USDT",
            address="0x0000000000000000000000000000000000000000",
            network="Ethereum",
        )

        with pytest.raises(ValueError) as exc_info:
            _verify_address(option, sample_aave_data)

        assert "Address verification failed" in str(exc_info.value)
        assert "USDT" in str(exc_info.value)

    def test_symbol_mismatch_fails(self, sample_aave_data):
        """Verification fails when symbol doesn't match address."""
        option = InvestmentOption(
            symbol="WETH",  # Wrong symbol
            address="0xdAC17F958D2ee523a2206206994597C13D831ec7",  # USDT address
            network="Ethereum",
        )

        with pytest.raises(ValueError) as exc_info:
            _verify_address(option, sample_aave_data)

        assert "Address verification failed" in str(exc_info.value)

    def test_empty_data_fails(self, sample_aave_data_empty):
        """Verification fails with empty AAVE data."""
        option = InvestmentOption(
            symbol="USDT",
            address="0xdAC17F958D2ee523a2206206994597C13D831ec7",
            network="Ethereum",
        )

        with pytest.raises(ValueError):
            _verify_address(option, sample_aave_data_empty)

    def test_no_reserves_fails(self, sample_aave_data_no_reserves):
        """Verification fails when networks have no reserves."""
        option = InvestmentOption(
            symbol="USDT",
            address="0xdAC17F958D2ee523a2206206994597C13D831ec7",
            network="Ethereum",
        )

        with pytest.raises(ValueError):
            _verify_address(option, sample_aave_data_no_reserves)

    def test_case_sensitive_address(self, sample_aave_data):
        """Address matching is case-sensitive."""
        option = InvestmentOption(
            symbol="USDT",
            address="0xdac17f958d2ee523a2206206994597c13d831ec7",  # Lowercase
            network="Ethereum",
        )

        with pytest.raises(ValueError):
            _verify_address(option, sample_aave_data)

    def test_address_on_different_network_found(self, sample_aave_data):
        """Address is found when on different network."""
        option = InvestmentOption(
            symbol="WETH",
            address="0x7ceB23fD6bC0adD59E62ac25578270cFf1b9f619",  # Polygon WETH
            network="Polygon",
        )

        # Should not raise - address exists in Polygon reserves
        _verify_address(option, sample_aave_data)


class TestGetInvestmentAdvice:
    """Tests for get_investment_advice endpoint."""

    @pytest.fixture
    def valid_request(self):
        """Create a valid financial advice request."""
        return FinancialAdviceRequest(
            tokens=["USDT"],
            amounts=["1000"],
            blockchains=["Ethereum"],
            risk_tolerance="moderate",
        )

    @pytest.fixture
    def valid_response(self):
        """Create a valid financial advice response."""
        return FinancialAdviceResponse(
            analysis_summary="Based on your moderate risk tolerance...",
            recommended_option=InvestmentOption(
                protocol="AAVE v3",
                apy="4.85%",
                risk_level="Low",
                liquidity_score="High",
                gas_estimate="$12.50",
                description="USDT supply",
                address="0xdAC17F958D2ee523a2206206994597C13D831ec7",
                network="Ethereum",
                symbol="USDT",
            ),
            alternative_options=[],
            risk_assessment="Low",
            expected_returns="4.85%",
        )

    async def test_successful_advice_flow(
        self, valid_request, valid_response, mock_dependency_container
    ):
        """Successful end-to-end advice generation."""
        # Update mock LLM to return valid response
        mock_response = MagicMock()
        mock_response.content = valid_response.model_dump_json()
        mock_dependency_container.chat_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch("financial_agent.routers.financial_advice.get_client") as mock_langfuse:
            mock_observation = MagicMock()
            mock_observation.__enter__ = MagicMock(return_value=mock_observation)
            mock_observation.__exit__ = MagicMock(return_value=False)
            mock_observation.update = MagicMock()
            mock_langfuse.return_value.start_as_current_observation = MagicMock(
                return_value=mock_observation
            )

            result = await get_investment_advice(valid_request, mock_dependency_container)

        assert result is not None
        assert result.analysis_summary is not None
        assert result.recommended_option.symbol == "USDT"

    async def test_mcp_tool_not_found(self, valid_request, mock_mcp_client_no_tool, mock_prompt_container):
        """HTTP 500 when AAVE data tool not found."""
        mock_deps = MagicMock()
        mock_deps.mcp_client = mock_mcp_client_no_tool
        mock_deps.prompts = mock_prompt_container

        with pytest.raises(HTTPException) as exc_info:
            await get_investment_advice(valid_request, mock_deps)

        assert exc_info.value.status_code == 500
        assert "AAVE market data tool not found" in exc_info.value.detail

    async def test_mcp_connection_error(self, valid_request, mock_prompt_container):
        """HTTP 500 when MCP connection fails."""
        mock_mcp = AsyncMock()
        mock_mcp.get_all_tools_from_server = AsyncMock(
            side_effect=McpServerConnectionError("Connection failed")
        )

        mock_deps = MagicMock()
        mock_deps.mcp_client = mock_mcp
        mock_deps.prompts = mock_prompt_container

        with pytest.raises(HTTPException) as exc_info:
            await get_investment_advice(valid_request, mock_deps)

        assert exc_info.value.status_code == 500
        assert "MCP server connection error" in exc_info.value.detail

    async def test_empty_aave_data_returns_no_data_response(
        self, valid_request, mock_mcp_client_empty_data, mock_prompt_container
    ):
        """Return appropriate response when AAVE data is empty."""
        mock_deps = MagicMock()
        mock_deps.mcp_client = mock_mcp_client_empty_data
        mock_deps.prompts = mock_prompt_container

        result = await get_investment_advice(valid_request, mock_deps)

        assert result is not None
        assert "No data was able to be fetched" in result.analysis_summary

    async def test_invalid_address_returns_verification_failed(
        self, valid_request, mock_dependency_container, sample_investment_option_invalid_address
    ):
        """Return verification failed response when LLM hallucinates address."""
        invalid_response = FinancialAdviceResponse(
            analysis_summary="Test",
            recommended_option=sample_investment_option_invalid_address,
            alternative_options=[],
        )

        mock_response = MagicMock()
        mock_response.content = invalid_response.model_dump_json()
        mock_dependency_container.chat_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch("financial_agent.routers.financial_advice.get_client") as mock_langfuse:
            mock_observation = MagicMock()
            mock_observation.__enter__ = MagicMock(return_value=mock_observation)
            mock_observation.__exit__ = MagicMock(return_value=False)
            mock_observation.update = MagicMock()
            mock_langfuse.return_value.start_as_current_observation = MagicMock(
                return_value=mock_observation
            )

            result = await get_investment_advice(valid_request, mock_dependency_container)

        assert "Could not verify the investment options" in result.analysis_summary

    async def test_invalid_alternative_address_returns_verification_failed(
        self, valid_request, mock_dependency_container, sample_investment_option, sample_investment_option_invalid_address
    ):
        """Return verification failed when alternative option has invalid address."""
        response_with_invalid_alt = FinancialAdviceResponse(
            analysis_summary="Test",
            recommended_option=sample_investment_option,
            alternative_options=[sample_investment_option_invalid_address],
        )

        mock_response = MagicMock()
        mock_response.content = response_with_invalid_alt.model_dump_json()
        mock_dependency_container.chat_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch("financial_agent.routers.financial_advice.get_client") as mock_langfuse:
            mock_observation = MagicMock()
            mock_observation.__enter__ = MagicMock(return_value=mock_observation)
            mock_observation.__exit__ = MagicMock(return_value=False)
            mock_observation.update = MagicMock()
            mock_langfuse.return_value.start_as_current_observation = MagicMock(
                return_value=mock_observation
            )

            result = await get_investment_advice(valid_request, mock_dependency_container)

        assert "Could not verify" in result.analysis_summary

    async def test_llm_invoked_with_correct_messages(
        self, valid_request, valid_response, mock_dependency_container
    ):
        """LLM is invoked with system and human messages."""
        mock_response = MagicMock()
        mock_response.content = valid_response.model_dump_json()
        mock_dependency_container.chat_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch("financial_agent.routers.financial_advice.get_client") as mock_langfuse:
            mock_observation = MagicMock()
            mock_observation.__enter__ = MagicMock(return_value=mock_observation)
            mock_observation.__exit__ = MagicMock(return_value=False)
            mock_observation.update = MagicMock()
            mock_langfuse.return_value.start_as_current_observation = MagicMock(
                return_value=mock_observation
            )

            await get_investment_advice(valid_request, mock_dependency_container)

        # Verify LLM was called
        mock_dependency_container.chat_llm.ainvoke.assert_called_once()
        call_args = mock_dependency_container.chat_llm.ainvoke.call_args[0][0]

        # Should have system and human messages
        assert len(call_args) == 2

    async def test_request_with_all_optional_fields(self, mock_dependency_container):
        """Request with all optional fields populated."""
        request = FinancialAdviceRequest(
            tokens=["WETH", "USDT"],
            amounts=["100", "1000"],
            blockchains=["Ethereum", "Polygon"],
            user_id="user-123",
            risk_tolerance="aggressive",
            investment_horizon=1440,
        )

        valid_response = FinancialAdviceResponse(
            analysis_summary="Test",
            recommended_option=InvestmentOption(
                symbol="USDT",
                address="0xdAC17F958D2ee523a2206206994597C13D831ec7",
            ),
        )

        mock_response = MagicMock()
        mock_response.content = valid_response.model_dump_json()
        mock_dependency_container.chat_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch("financial_agent.routers.financial_advice.get_client") as mock_langfuse:
            mock_observation = MagicMock()
            mock_observation.__enter__ = MagicMock(return_value=mock_observation)
            mock_observation.__exit__ = MagicMock(return_value=False)
            mock_observation.update = MagicMock()
            mock_langfuse.return_value.start_as_current_observation = MagicMock(
                return_value=mock_observation
            )

            result = await get_investment_advice(request, mock_dependency_container)

        assert result is not None

    async def test_request_without_blockchains(self, mock_dependency_container):
        """Request without blockchains specified."""
        request = FinancialAdviceRequest(
            tokens=["WETH"],
            amounts=["100"],
        )

        valid_response = FinancialAdviceResponse(
            analysis_summary="Test",
            recommended_option=InvestmentOption(
                symbol="WETH",
                address="0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
            ),
        )

        mock_response = MagicMock()
        mock_response.content = valid_response.model_dump_json()
        mock_dependency_container.chat_llm.ainvoke = AsyncMock(return_value=mock_response)

        # Need to update MCP mock to return WETH data
        mock_tool = AsyncMock()
        mock_tool.name = "get_comprehensive_aave_data"
        mock_tool.ainvoke = AsyncMock(return_value=json.dumps({
            "data": [{
                "network": "Ethereum",
                "reserves": [{
                    "symbol": "WETH",
                    "address": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
                    "liquidityRate": "0.02",
                }]
            }]
        }))
        mock_dependency_container.mcp_client.get_all_tools_from_server = AsyncMock(
            return_value=[mock_tool]
        )

        with patch("financial_agent.routers.financial_advice.get_client") as mock_langfuse:
            mock_observation = MagicMock()
            mock_observation.__enter__ = MagicMock(return_value=mock_observation)
            mock_observation.__exit__ = MagicMock(return_value=False)
            mock_observation.update = MagicMock()
            mock_langfuse.return_value.start_as_current_observation = MagicMock(
                return_value=mock_observation
            )

            result = await get_investment_advice(request, mock_dependency_container)

        assert result is not None


class TestGetInvestmentAdviceErrorHandling:
    """Tests for error handling in get_investment_advice."""

    async def test_unexpected_error_returns_500(self, mock_prompt_container):
        """Unexpected errors return HTTP 500."""
        mock_mcp = AsyncMock()
        mock_mcp.get_all_tools_from_server = AsyncMock(side_effect=RuntimeError("Unexpected"))

        mock_deps = MagicMock()
        mock_deps.mcp_client = mock_mcp
        mock_deps.prompts = mock_prompt_container

        request = FinancialAdviceRequest(tokens=["WETH"], amounts=["100"])

        with pytest.raises(HTTPException) as exc_info:
            await get_investment_advice(request, mock_deps)

        assert exc_info.value.status_code == 500
        assert "Unexpected error" in exc_info.value.detail

    async def test_json_decode_error_from_mcp(self, mock_prompt_container):
        """Handle JSON decode error from MCP response."""
        mock_tool = AsyncMock()
        mock_tool.name = "get_comprehensive_aave_data"
        mock_tool.ainvoke = AsyncMock(return_value="not valid json")

        mock_mcp = AsyncMock()
        mock_mcp.get_all_tools_from_server = AsyncMock(return_value=[mock_tool])

        mock_deps = MagicMock()
        mock_deps.mcp_client = mock_mcp
        mock_deps.prompts = mock_prompt_container

        request = FinancialAdviceRequest(tokens=["WETH"], amounts=["100"])

        with pytest.raises(HTTPException) as exc_info:
            await get_investment_advice(request, mock_deps)

        assert exc_info.value.status_code == 500
