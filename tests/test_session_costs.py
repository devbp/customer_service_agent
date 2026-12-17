"""Session costs: every model call made while a session is tracked is counted, wherever it runs."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from typing import Any

import pytest
from fakes import FakeCostStore
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from customer_support_agent.session_costs import (
    SEARCH_TAG,
    CostTracker,
    record_cost,
    session_uuid,
    track_session_cost,
)


class PricedModel(BaseChatModel):
    """A chat model whose replies carry an OpenRouter-style cost (None: no cost reported)."""

    cost: float | None = 0.002

    @property
    def _llm_type(self) -> str:
        return "priced-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        meta = {"model_name": "fake/model"} | ({"cost": self.cost} if self.cost is not None else {})
        message = AIMessage(
            "ok",
            response_metadata=meta,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_counts_calls_inside_the_block_only():
    model = PricedModel()
    model.invoke("before")
    with track_session_cost("alice", "s1", None) as tracker:
        model.invoke("one")
        model.invoke("two")
    model.invoke("after")
    assert tracker.model_calls == 2
    assert tracker.cost_usd == tracker.agent_usd == Decimal("0.004")
    assert tracker.tokens == 30
    assert tracker.by_model == {"fake/model": Decimal("0.004")}


def test_counts_nested_and_threaded_calls():
    model = PricedModel()
    # RunnableParallel runs its branches in threads; one call is nested inside a function.
    chain = RunnableParallel(a=model, b=RunnableLambda(lambda x: model.invoke(x)))
    with track_session_cost("alice", "s1", None) as tracker:
        chain.invoke("hi")
    assert tracker.model_calls == 2


def test_counts_parallel_langgraph_nodes():
    """The support graph runs guard, facts and analysis in parallel threads."""

    class State(TypedDict, total=False):
        a: str
        b: str

    model = PricedModel()
    graph = StateGraph(State)
    graph.add_node("left", lambda s: {"a": model.invoke("l").text})
    graph.add_node("right", lambda s: {"b": model.invoke("r").text})
    graph.add_edge(START, "left")
    graph.add_edge(START, "right")
    graph.add_edge(["left", "right"], END)
    app = graph.compile()
    with track_session_cost("alice", "s1", None) as tracker:
        app.invoke({})
    assert tracker.model_calls == 2
    assert tracker.cost_usd == Decimal("0.004")


def test_a_call_without_a_price_is_counted_as_unpriced():
    with track_session_cost("alice", "s1", None) as tracker:
        PricedModel(cost=None).invoke("hi")
    assert (tracker.model_calls, tracker.unpriced_calls, tracker.cost_usd) == (1, 1, 0)


def test_record_cost_for_embeddings():
    record_cost("emb", 1.0)  # no session tracked: ignored
    with track_session_cost("alice", "s1", None) as tracker:
        record_cost("qwen/qwen3-embedding-8b", 2e-08, 3)
    assert (tracker.model_calls, tracker.tokens) == (1, 3)
    assert tracker.search_usd == Decimal("2E-8") and tracker.agent_usd == 0


def test_tagged_calls_count_as_search():
    """The online re-ranker is tagged SEARCH_TAG; the tag reaches calls nested inside it."""
    model = PricedModel()
    reranker = RunnableLambda(lambda x: model.invoke(x)).with_config(tags=[SEARCH_TAG])
    with track_session_cost("alice", "s1", None) as tracker:
        reranker.invoke("rank these")
        model.invoke("answer")
    assert tracker.search_usd == tracker.agent_usd == Decimal("0.002")


def test_session_ids_become_uuids():
    chat_id = "session-2fe1cd46-0950-4ae4-ac6e-85a289118060"
    assert str(session_uuid(chat_id)) == "2fe1cd46-0950-4ae4-ac6e-85a289118060"
    assert str(session_uuid("2fe1cd46-0950-4ae4-ac6e-85a289118060")) == "2fe1cd46-0950-4ae4-ac6e-85a289118060"
    assert session_uuid("s1") == session_uuid("s1") != session_uuid("s2")  # fixed, distinct


def test_saved_even_when_the_message_fails():
    store = FakeCostStore()
    with pytest.raises(RuntimeError), track_session_cost("alice", "s1", store):
        PricedModel().invoke("hi")
        raise RuntimeError("graph failed")
    assert store.rows["s1"]["agent_usd"] == Decimal("0.002")


def test_a_failing_store_never_breaks_the_chat(caplog):
    class BrokenStore:
        def add(self, *args, **kwargs):
            raise ConnectionError("Supabase down")

    with track_session_cost("alice", "s1", BrokenStore()):
        PricedModel().invoke("hi")
    assert "Could not save the cost" in caplog.text


def test_tracker_is_thread_safe():
    tracker = CostTracker()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: tracker.record("m", 0.001, 1), range(400)))
    assert (tracker.model_calls, tracker.tokens) == (400, 400)
    assert tracker.cost_usd == Decimal("0.400")


def test_each_message_is_added_to_its_session(chat, models):
    from customer_support_agent.support_agent import agent as A

    chat.say("s-cost", "How do I reset my gateway?")
    chat.say("s-cost", "Thanks, and how do I pair a bulb?")
    chat.say("s-other", "Hello")
    rows = A.cost_store.rows
    assert rows["s-cost"]["answers"] == 2 and rows["s-cost"]["username"] == "alice"
    assert rows["s-other"]["answers"] == 1
