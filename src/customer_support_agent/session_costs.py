"""What each chat session costs: every paid model call is counted and added to the session's row
in the existing `session_costs` table in Supabase Postgres.

The table is shared with other apps and is not created or changed here. This app fills the chat
columns of a session's row:

    answers     user messages the agent answered in the session
    tokens      input + output tokens of every call
    agent_usd   the agent's model calls (guard, analysis, answer, issue agent, ...)
    search_usd  knowledge base search: the query embedding and the online re-ranker

(upload_*, testgen_*, eval_* belong to other apps; total_usd is computed by the database.)

How the cost is found: OpenRouter returns the price of each call with the response (chat models:
response_metadata["cost"]; embeddings: usage.cost), so no price list is needed here.

How calls are caught: a LangChain callback handler (CostTracker) is switched on for the duration
of one user message with track_session_cost(). It is registered with LangChain's configure hook,
so every chat model run started while it is on reports to it, whatever started it: the graph's
nodes, the agents inside them (and their fallback models), the security guard, the re-ranker.
Parallel nodes see it too (LangGraph copies the context into its threads). Calls tagged
SEARCH_TAG count as search. Online embeddings are not LangChain model runs, so
OpenRouterEmbeddings reports with record_cost().

    with track_session_cost("dev_1", "session-...", store) as tracker:
        app.invoke(...)
    tracker.cost_usd  # this message's cost; added to the session's row when the block ends

Local models (local embeddings, Qwen3 re-ranker) run on this computer and cost nothing here.
"""

import logging
import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from typing import Any, Literal

import psycopg
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook
from psycopg.rows import dict_row

load_dotenv()
logger = logging.getLogger(__name__)

# Give a runnable this tag (with_config(tags=[SEARCH_TAG])) to count its model calls as search.
SEARCH_TAG = "kb_search"
Kind = Literal["agent", "search"]


class CostTracker(BaseCallbackHandler):
    """Adds up the cost and tokens of the model calls made while it is switched on.
    Thread-safe: parallel graph nodes report to the same tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model_calls = 0
        self.unpriced_calls = 0  # calls that reported no cost
        self.tokens = 0
        self.agent_usd = Decimal(0)
        self.search_usd = Decimal(0)
        self.by_model: dict[str, Decimal] = {}

    @property
    def cost_usd(self) -> Decimal:
        return self.agent_usd + self.search_usd

    def record(self, model: str, cost: float | None, tokens: int = 0, kind: Kind = "agent") -> None:
        with self._lock:
            self.model_calls += 1
            self.tokens += tokens
            if cost is None:
                self.unpriced_calls += 1
                return
            amount = Decimal(str(cost))
            if kind == "search":
                self.search_usd += amount
            else:
                self.agent_usd += amount
            self.by_model[model] = self.by_model.get(model, Decimal(0)) + amount

    def on_llm_end(self, response: LLMResult, *, tags: list[str] | None = None, **kwargs: Any) -> None:
        # A failed call (e.g. a refused model before a fallback) ends in on_llm_error: not counted.
        kind: Kind = "search" if SEARCH_TAG in (tags or []) else "agent"
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if message is None:
                    continue
                meta = message.response_metadata or {}
                usage = getattr(message, "usage_metadata", None) or {}
                self.record(meta.get("model_name", "unknown"), meta.get("cost"), usage.get("total_tokens", 0), kind)


# While set, LangChain adds this tracker to every run (and its child runs) it starts.
_current: ContextVar[CostTracker | None] = ContextVar("session_cost_tracker", default=None)
register_configure_hook(_current, inheritable=True)


def record_cost(model: str, cost: float | None, tokens: int = 0, kind: Kind = "search") -> None:
    """Report a paid call that is not a LangChain model run (online embeddings). Does nothing
    when no session is being tracked."""
    if (tracker := _current.get()) is not None:
        tracker.record(model, cost, tokens, kind)


def session_uuid(session_id: str) -> uuid.UUID:
    """session_costs.session_id is a uuid. The chat app's IDs are "session-<uuid>"; any other
    ID (tests, scripts) gets a fixed uuid derived from it."""
    try:
        return uuid.UUID(session_id.removeprefix("session-"))
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, f"customer-support-agent:{session_id}")


class SessionCostStore:
    """The chat columns of the `session_costs` table: one row per session, added to after every
    user message. Rows stay when a user clears their chat history (they record what was spent);
    deleting the user deletes them (foreign key on app_users)."""

    def __init__(self, db_uri: str | None = None):
        self.db_uri = db_uri or os.environ.get("SUPABASE_DB_URL", "")
        if not self.db_uri:
            raise RuntimeError("Set SUPABASE_DB_URL in .env to the Supabase Postgres connection string.")

    def _connect(self) -> psycopg.Connection:
        # prepare_threshold=None: Supabase's pooler (transaction mode) cannot use prepared statements.
        return psycopg.connect(self.db_uri, autocommit=True, row_factory=dict_row, prepare_threshold=None)

    def add(self, username: str, session_id: str, tracker: CostTracker) -> None:
        """Add one message's costs to the session's row (created on its first message).
        Nothing is saved for a username that is not in app_users, or for a session ID that
        belongs to another user."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_costs AS s (session_id, user_id, answers, tokens, agent_usd, search_usd)
                SELECT %s, id, 1, %s, %s, %s FROM app_users WHERE username = %s
                ON CONFLICT (session_id) DO UPDATE SET
                    answers    = s.answers + 1,
                    tokens     = s.tokens + EXCLUDED.tokens,
                    agent_usd  = s.agent_usd + EXCLUDED.agent_usd,
                    search_usd = s.search_usd + EXCLUDED.search_usd,
                    updated_at = now()
                WHERE s.user_id = EXCLUDED.user_id
                """,
                (session_uuid(session_id), tracker.tokens, tracker.agent_usd, tracker.search_usd, username),
            )

    def session_cost(self, session_id: str) -> dict | None:
        """One session's row, or None before its first message."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM session_costs WHERE session_id = %s", (session_uuid(session_id),)
            ).fetchone()

    def list_sessions(self, limit: int = 5000) -> list[dict]:
        """Every session (from every app writing the table) with its user's name, most recently
        active first, for the admin view."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT c.*, u.username FROM session_costs c JOIN app_users u ON u.id = c.user_id "
                "ORDER BY c.updated_at DESC LIMIT %s",
                (limit,),
            ).fetchall()


@contextmanager
def track_session_cost(username: str, session_id: str, store: SessionCostStore | None) -> Iterator[CostTracker]:
    """Count the cost of every model call made inside the block, then add it to the session's
    row in `store` (None: count only). A failed save is logged and never breaks the chat; the
    costs are saved even when the block raises, because the calls were paid for."""
    tracker = CostTracker()
    token = _current.set(tracker)
    try:
        yield tracker
    finally:
        _current.reset(token)
        if tracker.unpriced_calls:
            logger.warning("%d model call(s) in session %s reported no cost", tracker.unpriced_calls, session_id)
        if store is not None:
            try:
                store.add(username, session_id, tracker)
            except Exception:
                logger.exception("Could not save the cost of session %s", session_id)
