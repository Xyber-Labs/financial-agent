from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langfuse import get_client
from pydantic import ValidationError

from financial_agent.vendor.mcp_client import McpServerConnectionError, McpClient

from financial_agent.dependencies import DependencyContainer, get_dependencies
from financial_agent.schemas.finance import (
    FinancialAdviceRequest,
    FinancialAdviceResponse,
    InvestmentOption,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/get_investment_advice",
    description="Provides investment advice and yield optimization recommendations.",
    response_model=FinancialAdviceResponse,
    responses={
        200: {"description": "Successful investment advice"},
        500: {"description": "Processing error"},
    },
)
async def get_investment_advice(
    request_body: FinancialAdviceRequest,
    deps: DependencyContainer = Depends(get_dependencies),
) -> FinancialAdviceResponse:
    """Get investment advice based on Aave protocol data.

    Args:
        request_body: Investment request with tokens, amounts, and preferences
        deps: Dependency container with MCP client and LLM

    Returns:
        Financial advice response with recommended and alternative options

    Raises:
        HTTPException: On processing errors or MCP connection failures
    """
    mcp_client: McpClient = deps.mcp_client
    chat_llm = deps.chat_llm

    try:
        logger.info(
            "Received investment advice request for tokens: %s, amounts: %s",
            request_body.tokens,
            request_body.amounts,
        )

        # Fetch AAVE data from MCP
        aave_tools = await mcp_client.get_all_tools_from_server(server_name="aave")
        aave_data_tool = next(
            (t for t in aave_tools if getattr(t, "name") == "get_comprehensive_aave_data"),
            None,
        )
        if not aave_data_tool:
            raise HTTPException(
                status_code=500, detail="AAVE market data tool not found."
            )

        aave_data_str = await aave_data_tool.ainvoke(
            {"networks": request_body.blockchains, "asset_symbols": request_body.tokens}
        )
        aave_data = json.loads(aave_data_str)

        if not aave_data.get("data"):
            return FinancialAdviceResponse(
                analysis_summary="No data was able to be fetched for the specified tokens and networks."
            )

        analysis_request = deps.prompts.financial_analysis_request_template.format(
            tokens=", ".join(request_body.tokens),
            amounts=", ".join(request_body.amounts),
            blockchains=", ".join(request_body.blockchains)
            if request_body.blockchains
            else "Not specified",
            risk_tolerance=request_body.risk_tolerance or "Not specified",
            investment_horizon=request_body.investment_horizon or "Not specified",
            aave_data=json.dumps(aave_data, indent=2),
            response_schema=json.dumps(
                FinancialAdviceResponse.model_json_schema(), indent=2
            ),
        )
        langfuse = get_client()
        prompt_obj = deps.prompts.get_prompt_object("financial_expert_prompt")

        with langfuse.start_as_current_observation(
            as_type="generation",
            name="financial-advice-generation",
        ) as generation:
            if prompt_obj:
                generation.update(prompt=prompt_obj)

            llm_response = await chat_llm.ainvoke(
                [
                    SystemMessage(content=deps.prompts.financial_expert_prompt),
                    HumanMessage(content=analysis_request),
                ]
            )
            response_text = llm_response.content
            generation.update(output=response_text)

        parser = PydanticOutputParser(pydantic_object=FinancialAdviceResponse)
        parsed_response = parser.parse(response_text)

        try:
            _verify_address(parsed_response.recommended_option, aave_data)
            for opt in parsed_response.alternative_options:
                _verify_address(opt, aave_data)
        except ValueError as e:
            logger.warning(
                "Address verification failed: %s. Returning empty response.", e
            )
            return FinancialAdviceResponse(
                analysis_summary=f"Could not verify the investment options provided by the model. Reason: {e}"
            )

        logger.info("Successfully generated verified investment advice.")
        return parsed_response

    except McpServerConnectionError as e:
        logger.error("MCP connection failed: %s", e)
        raise HTTPException(
            status_code=500, detail="MCP server connection error."
        )
    except (ValidationError, ValueError) as e:
        logger.error("Validation or verification error: %s", e)
        raise HTTPException(status_code=500, detail=f"Validation error: {e}")
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")


def _verify_address(recommended_option: InvestmentOption, raw_aave_data: dict) -> None:
    """Verify that the address of the recommended option is in the AAVE data.

    Args:
        recommended_option: Investment option to verify
        raw_aave_data: Raw Aave data dictionary

    Raises:
        ValueError: If address verification fails
    """
    # Strict address verification
    all_reserves = [
        reserve
        for network in raw_aave_data.get("data", [])
        for reserve in network.get("reserves", [])
    ]

    for reserve in all_reserves:
        if (
            reserve.get("symbol") == recommended_option.symbol
            and reserve.get("address") == recommended_option.address
        ):
            return
    raise ValueError(
        f"Address verification failed for {recommended_option.symbol}. "
        f"Provided: {recommended_option.address}"
    )
