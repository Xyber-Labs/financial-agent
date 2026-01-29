"""Model factory functions."""
from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_together import ChatTogether

from financial_agent.vendor.model_registry.chat_models import (
    SupportedGoogleModels,
    SupportedModels,
    SupportedTogetherModels,
)
from financial_agent.vendor.model_registry.config import ModelConfig

logger = logging.getLogger(__name__)


def get_model(model: SupportedModels, **model_kwargs) -> BaseChatModel:
    """
    Creates and returns an LLM instance for the given model and configuration.

    Args:
        model: The selected model from SupportedModels (e.g., SupportedModels.GEMINI_2_0_FLASH)
        **model_kwargs: Keyword arguments specific to the model's configuration.
            - For Google models: `google_api_key` (str) - Required if not set via GOOGLE_API_KEY env var
            - For Together AI models: `together_api_key` (str) - Required if not set via TOGETHER_API_KEY env var

    Returns:
        An instance of the selected BaseChatModel.

    Raises:
        ValueError: If model initialization fails (e.g., missing API key, invalid kwargs)

    Environment Variables:
        GOOGLE_API_KEY: Single Google API key (used by LangChain if google_api_key not in kwargs)
        TOGETHER_API_KEY: Single Together API key (used by LangChain if together_api_key not in kwargs)

        Note: You can also use ModelConfig with GOOGLE_API_KEYS/TOGETHER_API_KEYS (JSON arrays)
        and pass keys explicitly: get_model(..., google_api_key=config.google_api_keys[0])
    """
    try:
        llm_model = model.model_provider(model=model.model_name, **model_kwargs)
        logger.info(f"Successfully initialized model {model.model_name}.")
        return llm_model

    except TypeError as e:
        logger.error(f"Error initializing model {model.model_name}: {e}")
        raise ValueError(
            f"Error initializing model {model.model_name} with kwargs {model_kwargs}. "
            f"Ensure the arguments are valid for this model."
        ) from e


def get_multiple_model_instances(
    model_names: list[str],
    google_api_keys: list[str] | None = None,
    together_api_keys: list[str] | None = None,
) -> list[BaseChatModel]:
    """
    Creates multiple model instances - one for each API key.

    This function takes model names and creates multiple instances:
    - For Google models: creates one instance per Google API key
    - For Together AI models: creates one instance per Together API key

    Args:
        model_names: List of model names (e.g., ["gemini-2.0-flash-exp", "meta-llama/Llama-3.3-70B-Instruct-Turbo"])
        google_api_keys: List of Google API keys (e.g., ["key1", "key2"])
        together_api_keys: List of Together AI API keys (e.g., ["key1", "key2"])

    Returns:
        List of initialized model instances

    Raises:
        ValueError: If no models were successfully initialized

    Example:
        ```python
        models = get_multiple_model_instances(
            ["gemini-2.0-flash-exp"],
            google_api_keys=["key1", "key2"]
        )
        # Returns: [GEMINI_2_0_FLASH_EXP with key1, GEMINI_2_0_FLASH_EXP with key2]
        ```
    """
    if not google_api_keys and not together_api_keys:
        config = ModelConfig()
        google_api_keys = config.google_api_keys
        together_api_keys = config.together_api_keys

    model_instances = []

    for model_name in model_names:
        try:
            # Try to get the model enum - handle both enum names and model strings
            model_enum = None
            try:
                # Try as enum name first (e.g., "GEMINI_2_0_FLASH_EXP")
                model_enum = getattr(SupportedModels, model_name)
            except AttributeError:
                # Try as model string (e.g., "gemini-2.0-flash-exp")
                for enum_member in SupportedModels:
                    if enum_member.model_name == model_name:
                        model_enum = enum_member
                        break

            if model_enum is None:
                logger.warning(f"Model {model_name} not found in SupportedModels")
                continue

            if model_enum.model_provider == ChatGoogleGenerativeAI:
                # Create one instance per Google API key
                if not google_api_keys:
                    logger.warning(
                        f"No Google API keys provided for model {model_name}"
                    )
                    continue

                for api_key in google_api_keys:
                    try:
                        # Find matching Google model enum
                        google_model = None
                        for gm in SupportedGoogleModels:
                            if gm.model_name == model_enum.model_name:
                                google_model = gm
                                break

                        if google_model is None:
                            logger.warning(
                                f"Google model {model_enum.model_name} not found in SupportedGoogleModels"
                            )
                            continue

                        llm = get_model(google_model, google_api_key=api_key)
                        model_instances.append(llm)
                        logger.info(
                            f"✅ {model_name} initialized with Google API key: {api_key[:4]}..."
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to initialize {model_name} with Google API key {api_key[:4]}...: {e}"
                        )

            elif model_enum.model_provider == ChatTogether:
                # Create one instance per Together AI API key
                if not together_api_keys:
                    logger.warning(
                        f"No Together AI API keys provided for model {model_name}"
                    )
                    continue

                for api_key in together_api_keys:
                    try:
                        # Find matching Together model enum
                        together_model = None
                        for tm in SupportedTogetherModels:
                            if tm.model_name == model_enum.model_name:
                                together_model = tm
                                break

                        if together_model is None:
                            logger.warning(
                                f"Together model {model_enum.model_name} not found in SupportedTogetherModels"
                            )
                            continue

                        llm = get_model(together_model, together_api_key=api_key)
                        model_instances.append(llm)
                        logger.info(
                            f"✅ {model_name} initialized with Together AI API key: {api_key[:4]}..."
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to initialize {model_name} with Together AI API key {api_key[:4]}...: {e}"
                        )

            else:
                logger.warning(f"Unknown model provider for {model_name}")

        except AttributeError as e:
            logger.error(f"Model {model_name} not found in SupportedModels: {e}")
        except Exception as e:
            logger.error(f"Failed to process model {model_name}: {e}")

    if not model_instances:
        raise ValueError("No models were successfully initialized")

    logger.info(f"🎉 Successfully created {len(model_instances)} model instances")
    return model_instances
