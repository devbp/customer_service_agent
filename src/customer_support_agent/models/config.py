"""Every model the project uses, in one place. Change a name here to switch models.

Chat models are LangChain init_chat_model() strings ("<provider>:<model>"); OpenRouter models
need OPENROUTER_API_KEY in .env. Local models are Hugging Face names and download on first use.

Changing an embedding model makes its collection's old vectors unusable: the knowledge base
notices (each collection records the model it was built with) and re-embeds everything on
the next sync.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

# --- Chat (the support agent's nodes, the issue agent, summarization) ---

CHAT_MODEL = "openrouter:openai/gpt-6-luna"

# Tried in order when the chat model fails (outage, rate limit, refusal). Override with
# FALLBACK_MODELS in .env (comma-separated); set it empty (FALLBACK_MODELS=) to turn
# fallback off. (gemini-4-* models are blocked by this OpenRouter workspace's guardrails;
# 3.8 Flash is allowed.)
DEFAULT_FALLBACK_MODELS = "openrouter:anthropic/claude-sonnet-5.5,openrouter:google/gemini-3.8-flash"
FALLBACK_MODELS = [m.strip() for m in os.getenv("FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS).split(",") if m.strip()]

# --- Knowledge base: Local mode (runs on this computer) ---

LOCAL_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"  # 1024-dim
LOCAL_RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"

# --- Knowledge base: Online mode (OpenRouter) ---

ONLINE_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"  # 4096-dim
# OpenRouter's dedicated rerank models are blocked by this workspace's guardrails, so a
# chat model scores the passages instead.
ONLINE_RERANK_MODEL = CHAT_MODEL

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
