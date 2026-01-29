# Financial Agent

Financial Agent Service for Aave Protocol Integration. This service provides investment advice and yield optimization recommendations by analyzing Aave protocol market data through MCP (Model Context Protocol) integration.

## Features

- **Investment Advice**: Get personalized investment recommendations based on Aave protocol data
- **Yield Optimization**: Analyze APY, risk, and liquidity to suggest optimal investment strategies
- **Aave Integration**: Direct integration with Aave protocol via MCP server
- **LLM-Powered Analysis**: Uses advanced language models to analyze market data and provide insights



## API Endpoints

### POST `/finance/get_investment_advice`

Get investment advice based on Aave protocol data.

**Request Body**:
```json
{
  "tokens": ["WETH", "USDT"],
  "amounts": ["100", "1000"],
  "blockchains": ["Ethereum", "Polygon"],
  "risk_tolerance": "moderate",
  "investment_horizon": 1440
}
```

**Response**:
```json
{
  "analysis_summary": "Summary of the investment analysis",
  "recommended_option": {
    "protocol": "Aave",
    "apy": "5.2%",
    "risk_level": "Low",
    "liquidity_score": "High",
    "gas_estimate": "0.001 ETH",
    "description": "Best option for moderate risk tolerance",
    "address": "0x...",
    "network": "Ethereum",
    "symbol": "WETH"
  },
  "alternative_options": [...],
  "risk_assessment": "Overall risk assessment",
  "expected_returns": "Expected returns on the investment"
}
```

## Prerequisites

- Python 3.12+
- UV package manager
- Access to Aave MCP server
- LLM API keys (Google/Together AI)

## Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd financial-agent
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Configure environment variables**:
   ```bash
   cp env.example .env
   # Edit .env with your configuration
   ```

4. **Required environment variables**:
   - `CHAT_MODELS`: JSON array of chat model names (e.g., `["gemini-2.0-flash-exp"]`)
   - `GOOGLE_API_KEY` or `TOGETHER_API_KEY`: API keys for LLM providers
   - `MCP_SERVERS__AAVE__URL`: URL of the Aave MCP server
   - `MCP_SERVERS__AAVE__TRANSPORT`: Transport type (usually `streamable_http`)

5. **Optional environment variables**:
   - `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_BASE_URL`: For prompt management and tracing
   - `PROMPT_CACHE_TTL_MINUTES`: Cache TTL for prompts in minutes

## Running the Service

### Local Development

```bash
uvicorn financial_agent.__main__:app --reload --host 0.0.0.0 --port 8000
```

### Docker

**Production**:
```bash
docker-compose up --build
```

**Development**:
```bash
docker-compose -f docker-compose.debug.yml up --build
```

## Project Structure

```
financial-agent/
├── src/
│   └── financial_agent/
│       ├── __init__.py
│       ├── __main__.py          # FastAPI application entry point
│       ├── config.py            # Application configuration
│       ├── dependencies.py      # Dependency injection container
│       ├── logging_config.py    # Logging setup
│       ├── routers/
│       │   └── financial_advice.py  # Investment advice endpoint
│       ├── schemas/
│       │   └── finance.py       # Pydantic schemas
│       └── prompts/
│           ├── container.py     # Prompt container
│           ├── loader.py        # Prompt loader (Langfuse + local)
│           ├── models.py        # Prompt data models
│           └── local/           # Local prompt files
│               ├── financial_expert_prompt.json
│               └── financial_analysis_request_template.json
├── tests/                       # Test files
├── logs/                        # Application logs
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # Production Docker Compose
├── docker-compose.debug.yml     # Development Docker Compose
├── pyproject.toml               # Project configuration
├── env.example                  # Environment variables template
└── README.md                    # This file
```


## License

MIT
