from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

AAVE_NETWORKS = Literal[
    "Arbitrum",
    "Avalanche",
    "BSC",
    "Base",
    "Base Sepolia",
    "Celo",
    "Ethereum",
    "Gnosis",
    "Linea",
    "Metis",
    "Optimism",
    "Polygon",
    "Scroll",
    "Soneium",
    "Sonic",
    "zkSync",
]

AAVE_ASSETS = Literal[
    "1INCH",
    "AAVE",
    "AAVE.e",
    "ARB",
    "AUSD",
    "BAL",
    "BTC.b",
    "CRV",
    "DAI",
    "DAI.e",
    "DPI",
    "ENS",
    "ETHx",
    "EURA",
    "EURC",
    "EURS",
    "FBTC",
    "FRAX",
    "FXS",
    "GHST",
    "GHO",
    "JAAA",
    "JTRSY",
    "Jeur",
    "KNC",
    "LBTC",
    "LDO",
    "LINK",
    "LINK.e",
    "LUSD",
    "MAI",
    "MKR",
    "MaticX",
    "OP",
    "PT-USDe-25SEP2025",
    "PT-USDe-27NOV2025",
    "PT-USDe-31JUL2025",
    "PT-eUSDE-14AUG2025",
    "PT-eUSDE-29MAY2025",
    "PT-sUSDE-25SEP2025",
    "PT-sUSDE-27NOV2025",
    "PT-sUSDE-31JUL2025",
    "PYUSD",
    "RLUSD",
    "RPL",
    "SNX",
    "STG",
    "SUSHI",
    "UNI",
    "USCC",
    "USDC",
    "USDS",
    "USDT",
    "USDT0",
    "USD₮0",
    "USDe",
    "USDt",
    "USTB",
    "USYC",
    "WBTC",
    "WBTC.e",
    "WETH",
    "WETH.e",
    "WPOL",
    "XAUt",
    "cbBTC",
    "cbETH",
]


class FinancialAdviceRequest(BaseModel):
    """Request schema for financial investment advice."""

    tokens: list[AAVE_ASSETS] = Field(
        ..., description="List of tokens to invest", examples=[["WETH", "USDT"]]
    )
    amounts: list[str] = Field(
        ..., description="Corresponding amounts to invest", examples=[["100", "1000"]]
    )
    blockchains: list[AAVE_NETWORKS] | None = Field(
        None, description="Target blockchains", examples=[["Ethereum", "Polygon"]]
    )
    user_id: str | None = Field(None, description="ID of the requesting user")
    risk_tolerance: Literal["conservative", "moderate", "aggressive"] | None = Field(
        None, description="Risk tolerance level"
    )
    investment_horizon: int | None = Field(
        None, description="Time until reward claim in minutes"
    )

    @field_validator("amounts")
    @classmethod
    def validate_amounts_match_tokens(
        cls, v: list[str], info
    ) -> list[str]:
        """Validate that amounts list length matches tokens list length."""
        if info.data and "tokens" in info.data and len(v) != len(
            info.data["tokens"]
        ):
            raise ValueError("amounts list length must match tokens list length")
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "tokens": ["WETH", "USDT"],
                    "amounts": ["100", "1000"],
                    "blockchains": ["Ethereum", "Polygon"],
                }
            ]
        }
    }


class InvestmentOption(BaseModel):
    """Schema for a single investment option."""

    protocol: str = Field("N/A", description="DeFi protocol name")
    apy: str = Field("N/A", description="Annual Percentage Yield")
    risk_level: str = Field("N/A", description="Risk level")
    liquidity_score: str = Field("N/A", description="Liquidity score")
    gas_estimate: str = Field("N/A", description="Estimated gas cost")
    description: str = Field(
        "No data available.", description="Brief description of the option"
    )
    address: str = Field("N/A", description="Contract address for the reserve")
    network: str = Field("N/A", description="Blockchain network")
    symbol: str = Field("N/A", description="Token symbol")


class FinancialAdviceResponse(BaseModel):
    """Response schema for financial investment advice."""

    analysis_summary: str = Field(
        ..., description="Summary of the investment analysis"
    )
    recommended_option: InvestmentOption = Field(
        default_factory=InvestmentOption,
        description="Top recommended investment option",
    )
    alternative_options: list[InvestmentOption] = Field(
        [], description="Alternative investment options"
    )
    risk_assessment: str = Field("N/A", description="Overall risk assessment")
    expected_returns: str = Field(
        "N/A", description="Expected returns on the investment"
    )
