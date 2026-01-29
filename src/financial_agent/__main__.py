"""Main entry point for financial agent FastAPI application."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from financial_agent.vendor.mcp_client import get_mcp_client
from fastapi import FastAPI

from financial_agent.config import settings
from financial_agent.dependencies import DependencyContainer
from financial_agent.logging_config import setup_logging
from financial_agent.prompts import PromptContainer, PromptLoader
from financial_agent.routers import financial_advice

setup_logging()
logger = logging.getLogger(__name__)

# Initialize FastAPI with lifespan manager
logger.info("Starting the FastAPI application for financial agent.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup application dependencies."""
    # Initialize MCP client explicitly
    mcp_client = get_mcp_client()

    # Initialize Langfuse client directly (or None if credentials missing)
    langfuse_client = None
    if all([settings.LANGFUSE_PUBLIC_KEY, settings.LANGFUSE_SECRET_KEY]):
        try:
            from langfuse import Langfuse

            langfuse_client = Langfuse(
                public_key=settings.LANGFUSE_PUBLIC_KEY,
                secret_key=settings.LANGFUSE_SECRET_KEY,
                host=settings.LANGFUSE_BASE_URL,
                timeout=settings.LANGFUSE_TIMEOUT,
            )
            logger.info("Langfuse client initialized")
        except Exception as e:
            logger.warning(
                f"Failed to initialize Langfuse: {e}. Using local prompts only."
            )
    else:
        logger.warning("Langfuse credentials not provided. Using local prompts only.")

    # Initialize PromptLoader with fallback
    prompts_dir = Path(__file__).parent / "prompts" / "local"

    # Convert minutes to seconds for PromptLoader
    cache_ttl_seconds = None
    if settings.PROMPT_CACHE_TTL_MINUTES:
        cache_ttl_seconds = settings.PROMPT_CACHE_TTL_MINUTES * 60
        logger.info(
            f"Prompt cache TTL enabled: {settings.PROMPT_CACHE_TTL_MINUTES} minutes ({cache_ttl_seconds}s)"
        )
    else:
        logger.info("Prompt cache TTL disabled (cache never expires)")

    prompt_loader = PromptLoader(
        langfuse_client=langfuse_client,
        prompts_dir=prompts_dir,
        cache_ttl_seconds=cache_ttl_seconds,
    )

    # Load all prompts
    prompts = PromptContainer.from_loader(prompt_loader)

    # Initialize all dependencies
    logger.info("Initializing application dependencies...")
    app.state.dependencies = await DependencyContainer.create(
        mcp_client,
        settings,
        prompts,
    )
    logger.info("Dependencies initialized successfully.")

    yield

    logger.info("Application shutdown complete.")


app = FastAPI(
    title="Financial Agent",
    description="Financial Agent Service for Aave Protocol Integration",
    version="0.1.0",
    lifespan=lifespan,
)

# Include the API routers
app.include_router(
    financial_advice.router, prefix="/finance", tags=["Finance"]
)
