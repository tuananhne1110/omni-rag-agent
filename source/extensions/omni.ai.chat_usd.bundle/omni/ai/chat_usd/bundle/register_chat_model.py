## Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
##
## NVIDIA CORPORATION and its licensors retain all intellectual property
## and proprietary rights in and to this software, related documentation
## and any modifications thereto.  Any use, reproduction, disclosure or
## distribution of this software and related documentation without an express
## license agreement from NVIDIA CORPORATION is strictly prohibited.
##

import os
from pathlib import Path
from typing import Any, Dict, Sequence

import carb.settings
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_openai import ChatOpenAI
from lc_agent import get_chat_model_registry

from .chat_models.chat_nvnim import ChatNVNIM
from .tokenizer import Tokenizer


def get_custom_payload_fn(custom_payload):
    """Return a function that adds custom payload to the payload of the model."""

    def payload_fn(payload):
        for key, value in custom_payload.items():
            payload[key] = value
        return payload

    return payload_fn


class NoThinkChatNVIDIA(ChatNVIDIA):
    """Custom ChatNVIDIA class that prepends the /no_think directive to system messages.

    This is used for models like Nemotron that support the /no_think directive,
    which instructs the model to skip internal reasoning and provide direct responses.
    """

    def _get_payload(self, inputs: Sequence[Dict], **kwargs: Any) -> dict:
        payload = super()._get_payload(inputs, **kwargs)

        messages = payload.get("messages", [])

        # Prepend /no_think directive to the first system message
        if messages:
            first_message = messages[0]
            if first_message.get("role") == "system":
                first_message["content"] = "/no_think\n" + first_message["content"]

        return payload


MODELS = {
    "meta/llama-4-maverick-17b-128e-instruct": (
        {
            "model": "meta/llama-4-maverick-17b-128e-instruct",
            "max_tokens": 4 * 1024,
            "temperature": 0.0,
            "top_p": 0.95,
        },
        256 * 1024,
        False,
        None,
        True,
    ),
    # Nemotron model with no_think mode enabled for faster direct responses
    "nvidia/llama-3.3-nemotron-super-49b-v1.5": (
        {
            "model": "nvidia/llama-3.3-nemotron-super-49b-v1.5",
            "max_tokens": 4 * 1024,
            "no_think": True,  # Enables /no_think directive for this model
        },
        128 * 1024,  # context window size
        False,  # not hidden
        None,  # use default chat model class
        True,  # devmode_only
    ),
    "openai/gpt-oss-120b": (
        {
            "model": "openai/gpt-oss-120b",
            "max_tokens": 4 * 1024,
        },
        128 * 1024,
        False,
        None,
        True,
    ),
    "openai/gpt-4o": (
        {
            "model": "gpt-4o",
            "max_tokens": 4 * 1024,
        },
        128 * 1024,
        False,
        "ChatOpenAI",
        True,
    ),
}

TOKENIZER_PATH = Path(__file__).parent.joinpath("../../../../data/Llama3-70B-tokenizer.model")


def _resolve_selfhosted_nim_endpoint() -> str:
    """
    Resolve self-hosted NIM endpoint for registering self-hosted model versions.
    
    Priority:
    1. Environment variable CHAT_USD_SELFHOSTED_NIM_ENDPOINT
    2. Extension setting (exts.omni.ai.chat_usd.bundle.nvidia_selfhosted_nim_endpoint)
    
    Returns:
        str: Self-hosted NIM endpoint URL, or empty string if not configured
    """
    # Priority 1: Check environment variable
    env_endpoint = os.getenv("CHAT_USD_SELFHOSTED_NIM_ENDPOINT")
    if env_endpoint and env_endpoint.strip():
        carb.log_info(f"[Chat USD] Using self-hosted NIM endpoint from env var: {env_endpoint}")
        return env_endpoint.strip()
    
    # Priority 2: Check extension settings
    try:
        settings = carb.settings.get_settings()
        ext_endpoint = settings.get("/exts/omni.ai.chat_usd.bundle/nvidia_selfhosted_nim_endpoint")
        if ext_endpoint and ext_endpoint.strip():
            carb.log_info(f"[Chat USD] Using self-hosted NIM endpoint from extension settings: {ext_endpoint}")
            return ext_endpoint.strip()
    except Exception as e:
        carb.log_warn(f"[Chat USD] Could not read extension settings: {e}")
    
    # Not configured
    return ""


def register_chat_model(model_names=None, api_key=None, register_all_lc_agent_models=False):
    already_registered = False
    if register_all_lc_agent_models:
        try:
            from lc_agent_chat_models import register_all

            imported_successfully = True
        except ImportError:
            print("ERROR: Failed to import lc_agent_chat_models")
            imported_successfully = False

        if imported_successfully:
            register_all()
            already_registered = True

    if already_registered:
        return

    chat_usd_developer_mode = carb.settings.get_settings().get("/exts/omni.ai.chat_usd.bundle/chat_usd_developer_mode")
    chat_usd_developer_mode = chat_usd_developer_mode or os.environ.get("USD_AGENT_DEV_MODE")

    # Resolve self-hosted NIM endpoint (required for NIM models, Cloud is disabled)
    selfhosted_endpoint = _resolve_selfhosted_nim_endpoint()
    
    # Fallback URL (only used for OpenAI models, not for NIM)
    base_url = "https://integrate.api.nvidia.com/v1"

    # API Key - Try multiple sources in priority order:
    # 1. Chat USD extension settings
    # 2. RAG extension settings (for RAG Chat agent)
    # 3. Environment variable
    if api_key is None:
        settings_interface = carb.settings.get_settings()
        
        # Try Chat USD settings first
        api_key = settings_interface.get("/exts/omni.ai.chat_usd.bundle/nvidia_api_key")
        
        # Fallback to RAG extension settings (for RAG Chat)
        if not api_key:
            api_key = settings_interface.get("/exts/omni.ai.langchain.agent.rag/nvidia_api_key")
        
        # Fallback to environment variable
        if not api_key:
            api_key = os.environ.get("NVIDIA_API_KEY")
        
        # Set environment variable for other components if we found one
        if api_key:
            os.environ.setdefault("NVIDIA_API_KEY", api_key)
        else:
            carb.log_warn(f"NVIDIA_API_KEY is required for {list(MODELS.keys())[0]} model")
            carb.log_warn("  Set it in Chat USD settings, RAG settings, or as environment variable")

    # OpenAI API Key for native OpenAI models
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        openai_api_key = carb.settings.get_settings().get("/exts/omni.ai.chat_usd.bundle/openai_api_key")

    # Func ID
    func_id = carb.settings.get_settings().get("/exts/omni.ai.chat_usd.bundle/nvidia_func_id")
    if not func_id:
        func_id = os.environ.get("NVIDIA_FUNC_ID")

    model_registry = get_chat_model_registry()

    # Get list of built-in model names to avoid duplicates
    builtin_model_names = set(MODELS.keys())
    
    # Add custom models from settings
    settings = carb.settings.get_settings()
    custom_models = settings.get("/exts/omni.ai.chat_usd.bundle/custom_chat_model")

    if not custom_models and not api_key:
        carb.log_warn("No custom models or api_key provided, skipping usdcode models registration")
        return

    if custom_models:
        # Convert string to dict with base_url
        if isinstance(custom_models, str):
            custom_models = {"base_url": custom_models}

        # Convert single dict to list
        if isinstance(custom_models, dict):
            custom_models = [custom_models]

        # Process each custom model
        for idx, model_config in enumerate(custom_models):
            # Extract and set defaults for special fields
            nice_name = model_config.pop("nice_name", None)
            context_window_size = model_config.pop("context_window_size", 128 * 1024)
            hidden = model_config.pop("hidden", False)

            # Generate model name if not provided
            if not nice_name:
                if "model" in model_config:
                    nice_name = model_config["model"]
                else:
                    nice_name = f"Custom Model {idx:02d}" if idx > 0 else "Custom Model"

            # Skip if model_names is specified and this model isn't in it
            if model_names is not None and nice_name not in model_names:
                continue
            
            # Skip custom model if it duplicates a built-in model name
            # Built-in models will be registered with self-hosted endpoint, so custom model is redundant
            if nice_name in builtin_model_names:
                carb.log_info(f"[Chat USD] Skipping custom model '{nice_name}' - already registered as built-in model")
                continue

            # Create model instance
            model_args = model_config.copy()
            if api_key and "api_key" not in model_args:
                model_args["api_key"] = api_key

            if "temperature" not in model_args:
                model_args["temperature"] = 0.1

            if "max_tokens" not in model_args:
                model_args["max_tokens"] = 4096

            if "top_p" not in model_args:
                model_args["top_p"] = 0.95

            # Handle custom URL
            custom_url = model_args.pop("custom_url", None)

            # Create a factory function for lazy initialization
            def create_custom_model(model_args=model_args, custom_url=custom_url):
                # Make a fresh copy of args at call time to avoid mutations
                model_args = model_args.copy()
                # Extract no_think flag - if True, use NoThinkChatNVIDIA instead of regular model
                no_think = model_args.pop("no_think", False)

                if custom_url:
                    # Use NoThinkChatNVIDIA for models that require /no_think directive
                    if no_think:
                        model = NoThinkChatNVIDIA(**model_args)
                    else:
                        model = ChatNVNIM(**model_args)

                    # Patching to use exact URL and streaming support
                    async def edit_url_and_post_async(
                        *args, original_post=model.async_client._post, url=custom_url, **kwargs
                    ):
                        kwargs["options"]["headers"] = {"Accept": "text/event-stream"}
                        args = (url,) + args[1:]
                        return await original_post(*args, **kwargs)

                    async def edit_url_and_post(*args, original_post=model.client._post, url=custom_url, **kwargs):
                        kwargs["options"]["headers"] = {"Accept": "text/event-stream"}
                        args = (url,) + args[1:]
                        return await original_post(*args, **kwargs)

                    model.async_client._post = edit_url_and_post_async
                    model.client._post = edit_url_and_post
                else:
                    # For non-custom URLs, still check if no_think mode is needed
                    if no_think:
                        model = NoThinkChatNVIDIA(**model_args)
                    else:
                        model = ChatNVNIM(**model_args)

                return model

            tokenizer = Tokenizer(model_path=f"{TOKENIZER_PATH}")

            # Register the model factory function
            max_tokens = context_window_size - model_args.get("max_tokens", 1024)
            model_registry.register(
                nice_name,
                create_custom_model(),
                tokenizer,
                max_tokens,
                hidden,
            )

    # Continue with built-in models
    models = MODELS
    for name, config in models.items():
        if model_names is None or name in model_names:
            args, max_tokens, hidden, chat_model_class, devmode_only = config

            # Skip OpenAI models if no OpenAI API key is available
            if chat_model_class == "ChatOpenAI" and not openai_api_key:
                carb.log_warn(
                    f"Skipping {name} registration: OPENAI_API_KEY or /exts/omni.ai.chat_usd.bundle/openai_api_key not specified"
                )
                continue

            # Skip NIM models - only register self-hosted versions (Cloud is disabled)
            # Only register OpenAI models here, NIM models will be registered as self-hosted below
            if chat_model_class != "ChatOpenAI":
                # This is a NIM model - skip Cloud registration, will register as self-hosted
                continue
            
            # For OpenAI models only, use normal flow
            if chat_model_class == "ChatOpenAI":
                hidden = hidden or (not chat_usd_developer_mode and devmode_only)
                args = args.copy()
                tokenizer = Tokenizer(model_path=f"{TOKENIZER_PATH}")

                def create_openai_model(
                    api_key=openai_api_key,
                    args=args.copy(),
                ):
                    args_copy = args.copy()
                    model = ChatOpenAI(api_key=api_key, **args_copy)
                    return model

                model_registry.register(
                    name,
                    create_openai_model(),
                    tokenizer,
                    max_tokens - args["max_tokens"],
                    hidden,
                )
                continue
    
    # Register self-hosted NIM models (Cloud models are disabled)
    if selfhosted_endpoint:
        carb.log_info(f"[Chat USD] Registering self-hosted NIM models with endpoint: {selfhosted_endpoint}")
        carb.log_info("[Chat USD] Cloud NIM models are disabled - only self-hosted versions will be available")
        
        # Register self-hosted versions for NIM models (not OpenAI models)
        for name, config in MODELS.items():
            if model_names is None or name in model_names:
                args, max_tokens, hidden, chat_model_class, devmode_only = config
                
                # Skip OpenAI models - only register NIM models as self-hosted
                if chat_model_class == "ChatOpenAI":
                    continue
                
                # Skip if model is already hidden and we're not in dev mode
                if not chat_usd_developer_mode and devmode_only:
                    continue
                
                # Use original name (no suffix) since Cloud versions are disabled
                model_name = name
                
                # Make a copy of args and extract no_think before creating closure
                model_args = args.copy()
                model_no_think = model_args.pop("no_think", False)
                
                tokenizer = Tokenizer(model_path=f"{TOKENIZER_PATH}")
                
                # Create factory function for self-hosted model
                # Use default parameters to capture values in closure
                def create_selfhosted_model(
                    captured_api_key=api_key,
                    captured_url=selfhosted_endpoint,
                    captured_args=model_args.copy(),
                    captured_no_think=model_no_think,
                ):
                    # Make a fresh copy of args at call time
                    args_copy = captured_args.copy()
                    
                    if captured_no_think:
                        # Use NoThinkChatNVIDIA for models that support /no_think
                        model = NoThinkChatNVIDIA(api_key=captured_api_key, base_url=captured_url, **args_copy)
                    else:
                        # Use ChatNVNIM for other NIM models
                        model = ChatNVNIM(api_key=captured_api_key, base_url=captured_url, **args_copy)
                    
                    return model
                
                # Register self-hosted version
                # Hidden status same as original, but visible in dev mode
                model_hidden = hidden or (not chat_usd_developer_mode and devmode_only)
                # Use model_args (which still has max_tokens) for calculation
                model_max_tokens = max_tokens - model_args.get("max_tokens", 4096)
                model_registry.register(
                    model_name,
                    create_selfhosted_model(),
                    tokenizer,
                    model_max_tokens,
                    model_hidden,
                )
                carb.log_info(f"[Chat USD] Registered self-hosted NIM model: {model_name}")
    else:
        carb.log_warn("[Chat USD] Self-hosted NIM endpoint not configured - NIM models will not be available")
        carb.log_warn("[Chat USD] Set nvidia_selfhosted_nim_endpoint in extension.toml or CHAT_USD_SELFHOSTED_NIM_ENDPOINT env var")


def unregister_chat_model(model_names=None, unregister_all_lc_agent_models=False):
    already_unregistered = False
    if unregister_all_lc_agent_models:
        try:
            from lc_agent_chat_models import unregister_all

            imported_successfully = True
        except ImportError:
            imported_successfully = False

        if imported_successfully:
            unregister_all()
            already_unregistered = True

    if already_unregistered:
        return

    model_registry = get_chat_model_registry()
    models = MODELS.keys()
    for name in models:
        if model_names is None or name in model_names:
            model_registry.unregister(name)
