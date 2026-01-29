"""Unit tests for financial schemas validation."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from financial_agent.schemas.finance import (
    AAVE_ASSETS,
    AAVE_NETWORKS,
    FinancialAdviceRequest,
    FinancialAdviceResponse,
    InvestmentOption,
)


class TestFinancialAdviceRequest:
    """Tests for FinancialAdviceRequest schema validation."""

    def test_valid_request_minimal(self):
        """Valid request with only required fields."""
        request = FinancialAdviceRequest(
            tokens=["WETH"],
            amounts=["100"],
        )
        assert request.tokens == ["WETH"]
        assert request.amounts == ["100"]
        assert request.blockchains is None
        assert request.user_id is None
        assert request.risk_tolerance is None
        assert request.investment_horizon is None

    def test_valid_request_full(self):
        """Valid request with all fields populated."""
        request = FinancialAdviceRequest(
            tokens=["WETH", "USDT"],
            amounts=["100", "1000"],
            blockchains=["Ethereum", "Polygon"],
            user_id="user-123",
            risk_tolerance="moderate",
            investment_horizon=1440,
        )
        assert request.tokens == ["WETH", "USDT"]
        assert request.amounts == ["100", "1000"]
        assert request.blockchains == ["Ethereum", "Polygon"]
        assert request.user_id == "user-123"
        assert request.risk_tolerance == "moderate"
        assert request.investment_horizon == 1440

    def test_amounts_must_match_tokens_length(self):
        """Amounts list length must match tokens list length."""
        with pytest.raises(ValidationError) as exc_info:
            FinancialAdviceRequest(
                tokens=["WETH", "USDT"],
                amounts=["100"],  # Only one amount for two tokens
            )
        errors = exc_info.value.errors()
        assert any("amounts list length must match tokens list length" in str(e) for e in errors)

    def test_amounts_more_than_tokens_fails(self):
        """More amounts than tokens should fail validation."""
        with pytest.raises(ValidationError) as exc_info:
            FinancialAdviceRequest(
                tokens=["WETH"],
                amounts=["100", "200", "300"],  # Three amounts for one token
            )
        errors = exc_info.value.errors()
        assert any("amounts list length must match tokens list length" in str(e) for e in errors)

    def test_empty_tokens_list(self):
        """Empty tokens list is technically valid (no min_length constraint)."""
        # The current schema doesn't have a min_length constraint on tokens
        # This test documents the current behavior
        request = FinancialAdviceRequest(
            tokens=[],
            amounts=[],
        )
        assert request.tokens == []
        assert request.amounts == []

    def test_invalid_token_type(self):
        """Invalid token type should fail validation."""
        with pytest.raises(ValidationError):
            FinancialAdviceRequest(
                tokens=["INVALID_TOKEN"],  # Not in AAVE_ASSETS
                amounts=["100"],
            )

    def test_invalid_blockchain_type(self):
        """Invalid blockchain should fail validation."""
        with pytest.raises(ValidationError):
            FinancialAdviceRequest(
                tokens=["WETH"],
                amounts=["100"],
                blockchains=["InvalidChain"],  # Not in AAVE_NETWORKS
            )

    def test_invalid_risk_tolerance(self):
        """Invalid risk tolerance should fail validation."""
        with pytest.raises(ValidationError):
            FinancialAdviceRequest(
                tokens=["WETH"],
                amounts=["100"],
                risk_tolerance="extreme",  # Not valid literal
            )

    def test_valid_risk_tolerance_conservative(self):
        """Conservative risk tolerance is valid."""
        request = FinancialAdviceRequest(
            tokens=["WETH"],
            amounts=["100"],
            risk_tolerance="conservative",
        )
        assert request.risk_tolerance == "conservative"

    def test_valid_risk_tolerance_aggressive(self):
        """Aggressive risk tolerance is valid."""
        request = FinancialAdviceRequest(
            tokens=["WETH"],
            amounts=["100"],
            risk_tolerance="aggressive",
        )
        assert request.risk_tolerance == "aggressive"

    def test_investment_horizon_accepts_integer(self):
        """Investment horizon accepts positive integer."""
        request = FinancialAdviceRequest(
            tokens=["WETH"],
            amounts=["100"],
            investment_horizon=60,
        )
        assert request.investment_horizon == 60

    def test_multiple_valid_tokens(self):
        """Multiple valid AAVE tokens are accepted."""
        request = FinancialAdviceRequest(
            tokens=["WETH", "USDT", "USDC", "DAI", "AAVE"],
            amounts=["100", "200", "300", "400", "500"],
        )
        assert len(request.tokens) == 5
        assert len(request.amounts) == 5

    def test_all_valid_blockchains(self):
        """All AAVE networks are valid."""
        valid_networks = ["Ethereum", "Polygon", "Arbitrum", "Optimism", "Base"]
        request = FinancialAdviceRequest(
            tokens=["WETH"],
            amounts=["100"],
            blockchains=valid_networks,
        )
        assert request.blockchains == valid_networks


class TestInvestmentOption:
    """Tests for InvestmentOption schema."""

    def test_default_values(self):
        """InvestmentOption has sensible defaults."""
        option = InvestmentOption()
        assert option.protocol == "N/A"
        assert option.apy == "N/A"
        assert option.risk_level == "N/A"
        assert option.liquidity_score == "N/A"
        assert option.gas_estimate == "N/A"
        assert option.description == "No data available."
        assert option.address == "N/A"
        assert option.network == "N/A"
        assert option.symbol == "N/A"

    def test_full_option(self):
        """InvestmentOption with all fields."""
        option = InvestmentOption(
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
        assert option.protocol == "AAVE v3"
        assert option.apy == "4.85%"
        assert option.symbol == "USDT"
        assert option.address.startswith("0x")

    def test_address_format_not_enforced(self):
        """Address format is not enforced at schema level."""
        # Schema accepts any string - validation is done separately
        option = InvestmentOption(
            address="invalid-address",
            symbol="WETH",
        )
        assert option.address == "invalid-address"


class TestFinancialAdviceResponse:
    """Tests for FinancialAdviceResponse schema."""

    def test_minimal_response(self):
        """Response with only required field."""
        response = FinancialAdviceResponse(
            analysis_summary="No investment options available."
        )
        assert response.analysis_summary == "No investment options available."
        assert response.recommended_option is not None  # Has default
        assert response.alternative_options == []
        assert response.risk_assessment == "N/A"
        assert response.expected_returns == "N/A"

    def test_full_response(self):
        """Response with all fields."""
        option = InvestmentOption(
            protocol="AAVE v3",
            apy="4.85%",
            symbol="USDT",
            address="0xdAC17F958D2ee523a2206206994597C13D831ec7",
        )
        response = FinancialAdviceResponse(
            analysis_summary="Based on your preferences...",
            recommended_option=option,
            alternative_options=[option],
            risk_assessment="Low risk",
            expected_returns="4.85% APY",
        )
        assert response.recommended_option.symbol == "USDT"
        assert len(response.alternative_options) == 1

    def test_multiple_alternatives(self):
        """Response can have multiple alternative options."""
        alternatives = [
            InvestmentOption(symbol="WETH", apy="2.15%"),
            InvestmentOption(symbol="USDC", apy="5.12%"),
            InvestmentOption(symbol="DAI", apy="4.20%"),
        ]
        response = FinancialAdviceResponse(
            analysis_summary="Multiple options available",
            alternative_options=alternatives,
        )
        assert len(response.alternative_options) == 3

    def test_json_serialization(self):
        """Response can be serialized to JSON."""
        response = FinancialAdviceResponse(
            analysis_summary="Test summary",
            recommended_option=InvestmentOption(symbol="USDT"),
        )
        json_str = response.model_dump_json()
        assert "Test summary" in json_str
        assert "USDT" in json_str

    def test_schema_generation(self):
        """Response schema can be generated for LLM prompts."""
        schema = FinancialAdviceResponse.model_json_schema()
        assert "properties" in schema
        assert "analysis_summary" in schema["properties"]
        assert "recommended_option" in schema["properties"]


class TestAaveAssets:
    """Tests for AAVE_ASSETS literal type."""

    def test_common_assets_are_valid(self):
        """Common DeFi assets are in AAVE_ASSETS."""
        common_assets = ["WETH", "USDT", "USDC", "DAI", "AAVE", "LINK", "WBTC"]
        for asset in common_assets:
            request = FinancialAdviceRequest(tokens=[asset], amounts=["100"])
            assert request.tokens[0] == asset

    def test_stablecoins_are_valid(self):
        """Stablecoins are valid AAVE assets."""
        stablecoins = ["USDT", "USDC", "DAI", "LUSD", "FRAX", "GHO"]
        for coin in stablecoins:
            request = FinancialAdviceRequest(tokens=[coin], amounts=["100"])
            assert request.tokens[0] == coin

    def test_special_tokens_are_valid(self):
        """Special/wrapped tokens are valid."""
        special_tokens = ["cbETH", "cbBTC", "WETH.e", "DAI.e", "MaticX"]
        for token in special_tokens:
            request = FinancialAdviceRequest(tokens=[token], amounts=["100"])
            assert request.tokens[0] == token


class TestAaveNetworks:
    """Tests for AAVE_NETWORKS literal type."""

    def test_major_networks_are_valid(self):
        """Major blockchain networks are in AAVE_NETWORKS."""
        major_networks = ["Ethereum", "Polygon", "Arbitrum", "Optimism", "Base", "Avalanche"]
        for network in major_networks:
            request = FinancialAdviceRequest(
                tokens=["WETH"],
                amounts=["100"],
                blockchains=[network],
            )
            assert request.blockchains[0] == network

    def test_l2_networks_are_valid(self):
        """L2 networks are valid."""
        l2_networks = ["Arbitrum", "Optimism", "Base", "zkSync", "Scroll", "Linea"]
        for network in l2_networks:
            request = FinancialAdviceRequest(
                tokens=["WETH"],
                amounts=["100"],
                blockchains=[network],
            )
            assert request.blockchains[0] == network

    def test_testnet_is_valid(self):
        """Base Sepolia testnet is valid."""
        request = FinancialAdviceRequest(
            tokens=["WETH"],
            amounts=["100"],
            blockchains=["Base Sepolia"],
        )
        assert request.blockchains[0] == "Base Sepolia"
