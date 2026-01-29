Feature: Investment Advice
    As a user seeking financial guidance
    I want to receive investment recommendations based on AAVE protocol data
    So that I can make informed decisions about DeFi yield opportunities

    Background:
        Given the MCP server is available with AAVE data
        And the LLM service is available

    Scenario: User requests investment advice with valid tokens
        Given a user wants to invest "100" WETH and "1000" USDT
        And the user specifies "Ethereum" and "Polygon" as target blockchains
        When the user requests investment advice
        Then the response should contain a recommended investment option
        And the recommended option should have a valid address from AAVE data
        And the response should include an analysis summary

    Scenario: User requests advice with mismatched tokens and amounts
        Given a user provides tokens "WETH,USDT" but only amounts "100"
        When the user tries to create an investment request
        Then the request should be rejected with a validation error
        And the error should mention "amounts list length must match tokens list length"

    Scenario: User requests advice with empty data response
        Given the MCP server returns empty AAVE data
        And a user wants to invest "100" WETH
        When the user requests investment advice
        Then the response should indicate no data was available
        And the analysis summary should mention "No data was able to be fetched"

    Scenario: MCP server connection fails
        Given the MCP server connection will fail
        And a user wants to invest "100" WETH
        When the user requests investment advice
        Then the request should fail with an HTTP 500 error
        And the error detail should mention "MCP server connection error"

    Scenario: LLM returns investment option with hallucinated address
        Given the LLM will return an option with an invalid address
        And a user wants to invest "100" USDT on "Ethereum"
        When the user requests investment advice
        Then the response should indicate address verification failed
        And the analysis summary should mention "Could not verify the investment options"

    Scenario: AAVE data tool not found on MCP server
        Given the MCP server has no AAVE data tool
        And a user wants to invest "100" WETH
        When the user requests investment advice
        Then the request should fail with an HTTP 500 error
        And the error detail should mention "AAVE market data tool not found"
