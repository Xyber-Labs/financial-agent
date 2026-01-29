# Vendored Dependencies

This directory contains code adapted from internal tools for open-source distribution.

## Contents

### `mcp_client/`
MCP (Model Context Protocol) client for connecting to MCP servers and accessing their tools.

**Adapted from:** content-core-sdk  
**License:** MIT  
**Purpose:** Thin wrapper around `langchain-mcp-adapters` with configuration management and custom HTTP client injection support.

**Key features:**
- Environment-based configuration (MCP_SERVERS__)
- Lazy tool loading
- Custom httpx client injection (useful for payment protocols, auth, etc.)

**Usage:**
```python
from financial_agent.vendor.mcp_client import McpClient, get_mcp_client_config

config = get_mcp_client_config()
client = McpClient.from_config(config)
tools = await client.get_all_tools()
```

### `model_registry/`
Unified interface for initializing LLM models from various providers.

**Adapted from:** content-core-sdk  
**License:** MIT  
**Purpose:** Registry of supported models with factory functions for initialization.

**Key features:**
- Enum registry of models (Google, Together AI)
- Single model initialization (`get_model`)
- Cartesian product (models X keys) instantiation (`get_multiple_model_instances`)
- Environment-based API key management

**Usage:**
```python
from financial_agent.vendor.model_registry import get_multiple_model_instances

models = get_multiple_model_instances(["gemini-2.0-flash-exp"])
```

## License

MIT License
