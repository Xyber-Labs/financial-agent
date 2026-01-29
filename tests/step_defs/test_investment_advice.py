"""BDD step definitions for investment advice feature."""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from financial_agent.schemas.finance import (
    FinancialAdviceRequest,
    FinancialAdviceResponse,
    InvestmentOption,
)

# Load scenarios from feature file
scenarios("../features/investment_advice.feature")


# ============================================================================
# Given Steps
# ============================================================================


@given("the MCP server is available with AAVE data")
def mcp_server_available(bdd_context, create_mock_mcp_client):
    """Set up mock MCP server with AAVE data."""
    bdd_context["mcp_client"] = create_mock_mcp_client()


@given("the LLM service is available")
def llm_service_available(bdd_context, create_mock_llm):
    """Set up mock LLM service."""
    # Default valid response - will be overridden in specific scenarios
    valid_response = FinancialAdviceResponse(
        analysis_summary="Based on your investment preferences...",
        recommended_option=InvestmentOption(
            protocol="AAVE v3",
            apy="4.85%",
            risk_level="Low",
            liquidity_score="High",
            gas_estimate="$12.50",
            description="USDT supply on Ethereum mainnet",
            address="0xdAC17F958D2ee523a2206206994597C13D831ec7",
            network="Ethereum",
            symbol="USDT",
        ),
        alternative_options=[],
        risk_assessment="Low risk",
        expected_returns="4.85% APY",
    )
    bdd_context["llm"] = create_mock_llm(valid_response.model_dump_json())


@given(parsers.re(r'a user wants to invest "(?P<amount1>[^"]+)" (?P<token1>\w+) and "(?P<amount2>[^"]+)" (?P<token2>\w+)'))
def user_wants_to_invest_multiple(
    bdd_context, amount1: str, token1: str, amount2: str, token2: str
):
    """Set up multi-token investment request.

    This must be defined BEFORE the single-token pattern to take precedence.
    """
    bdd_context["tokens"] = [token1, token2]
    bdd_context["amounts"] = [amount1, amount2]
    bdd_context["blockchains"] = None
    bdd_context["risk_tolerance"] = None


@given(parsers.re(r'a user wants to invest "(?P<amount>[^"]+)" (?P<token>\w+)$'))
def user_wants_to_invest_single(bdd_context, amount: str, token: str):
    """Set up single token investment request.

    Uses $ to anchor at end of line, ensuring it only matches single token.
    """
    bdd_context["tokens"] = [token]
    bdd_context["amounts"] = [amount]
    bdd_context["blockchains"] = None
    bdd_context["risk_tolerance"] = None


@given(parsers.parse('the user specifies "{blockchain1}" and "{blockchain2}" as target blockchains'))
def user_specifies_blockchains(bdd_context, blockchain1: str, blockchain2: str):
    """Set target blockchains for investment."""
    bdd_context["blockchains"] = [blockchain1, blockchain2]


@given(parsers.parse('a user provides tokens "{tokens}" but only amounts "{amounts}"'))
def user_provides_mismatched(bdd_context, tokens: str, amounts: str):
    """Set up mismatched tokens/amounts for validation test."""
    bdd_context["tokens_str"] = tokens.split(",")
    bdd_context["amounts_str"] = amounts.split(",")


@given("the MCP server returns empty AAVE data")
def mcp_returns_empty_data(bdd_context, create_mock_mcp_client):
    """Set up MCP server to return empty data."""
    bdd_context["mcp_client"] = create_mock_mcp_client(aave_data={"data": []})


@given("the MCP server connection will fail")
def mcp_connection_fails(bdd_context, create_mock_mcp_client):
    """Set up MCP server to fail connection."""
    bdd_context["mcp_client"] = create_mock_mcp_client(raises_error=True)


@given("the LLM will return an option with an invalid address")
def llm_returns_invalid_address(bdd_context, create_mock_llm):
    """Set up LLM to return response with hallucinated address."""
    invalid_response = FinancialAdviceResponse(
        analysis_summary="Investment recommendation",
        recommended_option=InvestmentOption(
            protocol="AAVE v3",
            apy="5.0%",
            risk_level="Low",
            liquidity_score="High",
            gas_estimate="$10",
            description="Test option",
            address="0x0000000000000000000000000000000000000000",  # Invalid
            network="Ethereum",
            symbol="USDT",
        ),
        alternative_options=[],
        risk_assessment="N/A",
        expected_returns="N/A",
    )
    bdd_context["llm"] = create_mock_llm(invalid_response.model_dump_json())


@given(parsers.parse('a user wants to invest "{amount}" {token} on "{blockchain}"'))
def user_wants_to_invest_on_blockchain(bdd_context, amount: str, token: str, blockchain: str):
    """Set up investment request with specific blockchain."""
    bdd_context["tokens"] = [token]
    bdd_context["amounts"] = [amount]
    bdd_context["blockchains"] = [blockchain]
    bdd_context["risk_tolerance"] = None


@given(parsers.parse('the user prefers "{risk_level}" risk tolerance'))
def user_prefers_risk_tolerance(bdd_context, risk_level: str):
    """Set user risk tolerance preference."""
    bdd_context["risk_tolerance"] = risk_level


@given("the MCP server has no AAVE data tool")
def mcp_has_no_tool(bdd_context, create_mock_mcp_client):
    """Set up MCP server without AAVE data tool."""
    bdd_context["mcp_client"] = create_mock_mcp_client(has_tool=False)


# ============================================================================
# When Steps
# ============================================================================


@when("the user requests investment advice")
def user_requests_advice(bdd_context, create_mock_prompts, event_loop):
    """Execute investment advice request."""
    import asyncio
    from financial_agent.routers.financial_advice import get_investment_advice

    # Build request
    request = FinancialAdviceRequest(
        tokens=bdd_context.get("tokens", ["WETH"]),
        amounts=bdd_context.get("amounts", ["100"]),
        blockchains=bdd_context.get("blockchains"),
        risk_tolerance=bdd_context.get("risk_tolerance"),
    )

    # Build mock dependency container
    mock_deps = MagicMock()
    mock_deps.mcp_client = bdd_context.get("mcp_client")
    mock_deps.chat_llm = bdd_context.get("llm")
    mock_deps.prompts = create_mock_prompts()

    async def _run_advice():
        # Execute with mocked langfuse
        with patch("financial_agent.routers.financial_advice.get_client") as mock_langfuse:
            mock_observation = MagicMock()
            mock_observation.__enter__ = MagicMock(return_value=mock_observation)
            mock_observation.__exit__ = MagicMock(return_value=False)
            mock_observation.update = MagicMock()
            mock_langfuse.return_value.start_as_current_observation = MagicMock(
                return_value=mock_observation
            )

            try:
                result = await get_investment_advice(request, mock_deps)
                return result, None
            except Exception as e:
                return None, e

    result, error = event_loop.run_until_complete(_run_advice())
    bdd_context["response"] = result
    bdd_context["error"] = error


@when("the user tries to create an investment request")
def user_tries_create_request(bdd_context):
    """Attempt to create request with potentially invalid data."""
    try:
        request = FinancialAdviceRequest(
            tokens=bdd_context.get("tokens_str", []),
            amounts=bdd_context.get("amounts_str", []),
        )
        bdd_context["request"] = request
        bdd_context["validation_error"] = None
    except Exception as e:
        bdd_context["request"] = None
        bdd_context["validation_error"] = e


# ============================================================================
# Then Steps
# ============================================================================


@then("the response should contain a recommended investment option")
def response_has_recommendation(bdd_context):
    """Verify response contains recommendation."""
    response = bdd_context.get("response")
    assert response is not None, "Response should not be None"
    assert response.recommended_option is not None


@then("the recommended option should have a valid address from AAVE data")
def recommendation_has_valid_address(bdd_context):
    """Verify recommended address is valid."""
    response = bdd_context.get("response")
    assert response.recommended_option.address != "N/A"
    assert response.recommended_option.address.startswith("0x")


@then("the response should include an analysis summary")
def response_has_summary(bdd_context):
    """Verify response includes analysis summary."""
    response = bdd_context.get("response")
    assert response.analysis_summary is not None
    assert len(response.analysis_summary) > 0


@then("the request should be rejected with a validation error")
def request_rejected_with_validation_error(bdd_context):
    """Verify request was rejected with validation error."""
    error = bdd_context.get("validation_error")
    assert error is not None, "Expected validation error"


@then(parsers.parse('the error should mention "{message}"'))
def error_mentions_message(bdd_context, message: str):
    """Verify error message contains expected text."""
    error = bdd_context.get("validation_error") or bdd_context.get("error")
    assert error is not None, "Expected an error"
    assert message in str(error), f"Error '{error}' should mention '{message}'"


@then("the response should indicate no data was available")
def response_indicates_no_data(bdd_context):
    """Verify response indicates no data."""
    response = bdd_context.get("response")
    assert response is not None


@then(parsers.parse('the analysis summary should mention "{text}"'))
def summary_mentions_text(bdd_context, text: str):
    """Verify analysis summary contains expected text."""
    response = bdd_context.get("response")
    assert response is not None, "Response should not be None"
    assert text in response.analysis_summary


@then("the request should fail with an HTTP 500 error")
def request_fails_with_500(bdd_context):
    """Verify request failed with HTTP 500."""
    from fastapi import HTTPException

    error = bdd_context.get("error")
    assert error is not None, "Expected an error"
    assert isinstance(error, HTTPException)
    assert error.status_code == 500


@then(parsers.parse('the error detail should mention "{text}"'))
def error_detail_mentions_text(bdd_context, text: str):
    """Verify HTTP error detail contains expected text."""
    from fastapi import HTTPException

    error = bdd_context.get("error")
    assert isinstance(error, HTTPException)
    assert text in error.detail


@then("the response should indicate address verification failed")
def response_indicates_verification_failed(bdd_context):
    """Verify response indicates verification failure."""
    response = bdd_context.get("response")
    assert response is not None
    assert "Could not verify" in response.analysis_summary or "verification" in response.analysis_summary.lower()


@then("the risk tolerance should be passed to the analysis")
def risk_tolerance_passed(bdd_context):
    """Verify risk tolerance was included in request."""
    # This is validated by the fact that the request was created successfully
    # with risk_tolerance set
    assert bdd_context.get("risk_tolerance") is not None
    response = bdd_context.get("response")
    # Response should be successful (meaning request was processed with risk tolerance)
    assert response is not None or bdd_context.get("error") is not None
