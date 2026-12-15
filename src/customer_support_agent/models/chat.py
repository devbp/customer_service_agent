"""The chat model and its fallbacks, for the support agent's nodes and the issue agent."""

from langchain.agents.middleware import ModelFallbackMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from .config import CHAT_MODEL, FALLBACK_MODELS


def make_chat_model(model: str = CHAT_MODEL) -> BaseChatModel:
    """The chat model (CHAT_MODEL in config.py unless another is given)."""
    return init_chat_model(model)


def fallback_middleware() -> list[ModelFallbackMiddleware]:
    """Middleware that retries a failed model call with FALLBACK_MODELS in order; an empty
    list when fallback is turned off. Add it to an agent's middleware with *."""
    return [ModelFallbackMiddleware(*FALLBACK_MODELS)] if FALLBACK_MODELS else []
