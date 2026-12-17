"""Shared test setup.

    python -m uv run pytest                  # offline tests only: no network, no databases
    python -m uv run pytest --live           # also tests that call the models (costs money)
    python -m uv run pytest --integration    # also the Streamlit apps on the real databases

Offline runs replace the ticket tracker and the knowledge base with stand-ins *before* the
agent is imported (importing it would otherwise connect to Supabase and sync Chroma), and the
`workflow` fixture scripts every model answer. Live and integration runs use the real ones.
"""

import os
import re

import pytest
from fakes import FakeCostStore, FakeTracker

def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", help="run tests that call the models (costs money)")
    parser.addoption("--integration", action="store_true", help="run tests on the real databases")


def pytest_configure(config):
    if config.getoption("--live") or config.getoption("--integration"):
        return
    # Offline: nothing may reach a real service, even at import time.
    for name, value in {
        "DATABASE_URL": "postgresql://offline@localhost/offline",
        "SUPABASE_DB_URL": "postgresql://offline@localhost/offline",
        "OPENROUTER_API_KEY": "offline-test-key",
    }.items():
        os.environ.setdefault(name, value)
    import customer_support_agent.chroma_knowledge_base as kb
    import customer_support_agent.issue_tracker as it

    class OfflineKB:
        def __init__(self, *args, **kwargs):
            pass

        def ensure_built(self, *args, **kwargs):
            return 0

        def search(self, query, k=4):
            raise RuntimeError("offline tests must patch search_faq")

    kb.RealChromaFAQKnowledgeBase = kb.ChromaFAQKnowledgeBase  # for tests of its own methods
    kb.ChromaFAQKnowledgeBase = OfflineKB
    it.IssueTracker.setup = lambda self: None
    it.IssueTracker._connect = lambda self: (_ for _ in ()).throw(RuntimeError("offline tests must use FakeTracker"))
    import customer_support_agent.session_costs as sc

    sc.SessionCostStore._connect = lambda self: (_ for _ in ()).throw(RuntimeError("offline tests must use FakeCostStore"))


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "live" in item.keywords and not config.getoption("--live"):
            item.add_marker(pytest.mark.skip(reason="calls the models: run with --live"))
        if "integration" in item.keywords and not config.getoption("--integration"):
            item.add_marker(pytest.mark.skip(reason="uses the real databases: run with --integration"))


# --- A ticket table in memory (tests/fakes.py) ---


@pytest.fixture
def tracker():
    return FakeTracker()


# --- The support workflow on in-memory storage ---


class Chat:
    """Runs the compiled workflow for one user, with the given tracker and store."""

    def __init__(self, app, store, user="alice"):
        self.app, self.store, self.user = app, store, user

    def say(self, session: str, message: str, user: str | None = None, **kwargs) -> str:
        from customer_support_agent.support_agent import agent as A

        result = A.handle_message(self.app, session, user or self.user, message, **kwargs)
        return A.reply_text(result)

    def state(self, session: str, user: str | None = None):
        from customer_support_agent.support_agent import agent as A

        return self.app.get_state(A.session_config(session, user or self.user))

    def last(self, session: str, user: str | None = None):
        return self.state(session, user).values["messages"][-1]

    @property
    def memory(self):
        from customer_support_agent.longtermmemory import LongTermMemory
        from customer_support_agent.support_agent.utils.tools import MEMORY_NAMESPACE

        return LongTermMemory(namespace=MEMORY_NAMESPACE, store=self.store)


def _patch_tracker(monkeypatch, tracker):
    from customer_support_agent.support_agent import agent as A
    from customer_support_agent.support_agent.utils import nodes as N
    from customer_support_agent.support_agent.utils import tools as T

    for module in (N, T, A):
        monkeypatch.setattr(module, "issue_tracker", tracker)
    from customer_support_agent.support_agent import agent as A

    monkeypatch.setattr(A, "cost_store", FakeCostStore())  # session costs in memory


def _compile(chat_user="alice"):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    from customer_support_agent.support_agent import agent as A

    store = InMemoryStore()
    return Chat(A.workflow.compile(checkpointer=InMemorySaver(), store=store), store, chat_user)


class ScriptedModels:
    """Offline stand-ins for the structured model calls. Tests change the attributes.

    analyze(text) -> RequestAnalysis; resolve(issue_and_problem, passages) -> Resolution;
    facts(message) -> list[str]; guard(text) -> category."""

    PASSAGES = [
        "[FAQ page 3]\nHow do I return an item? Print the return label from your account and send the parcel back.",
        "[FAQ page 7]\nShipping: we deliver within the EU in 3-5 working days.",
    ]

    def __init__(self):
        self.analyze = self.default_analyze
        self.resolve = self.default_resolve
        self.facts = lambda message: re.findall(r"My name is (\w+)", message) and [f"Name is {re.findall(r'My name is (\w+)', message)[0]}"] or []
        self.guard = lambda text: "jailbreak" if "ATTACK" in text else "safe"
        self.passages = list(self.PASSAGES)
        self.calls: list[str] = []
        self.analyzer_inputs: list[str] = []  # everything the request analyzer was sent
        self.resolver_inputs: list[str] = []  # everything the answer writer was sent

    @staticmethod
    def default_analyze(text: str) -> dict:
        last = text.strip().splitlines()[-1]
        bug = re.search(r"BUG-\d+", last)
        wants_delete = "delete" in last.lower()
        wants_list = "my tickets" in last.lower()
        description = "" if (bug or wants_list or last.lower() in {"hi", "hello"}) else last
        if wants_delete:
            description = ""
        return {"list_bugs": wants_list, "delete_bug": wants_delete, "bug_id": bug.group() if bug else "",
                "description": description, "issue_type": "question"}

    @staticmethod
    def default_resolve(problem: str, passages: list[str]) -> dict:
        if "return" in problem.lower():
            return {"solved": True, "used_passages": [1], "reply": "Print the return label and send the parcel back."}
        return {"solved": False, "used_passages": [], "reply": "Not covered."}


@pytest.fixture
def models(monkeypatch):
    """Script every model the workflow calls (offline)."""
    from customer_support_agent.security import SecurityGuard
    from customer_support_agent.support_agent.utils import nodes as N

    scripted = ScriptedModels()

    def run_agent(agent, messages):
        content = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
        if agent is N.request_analyzer:
            scripted.calls.append("analyze")
            scripted.analyzer_inputs.append(content)
            request_text = content.split("REQUEST:\n", 1)[1]
            return scripted.analyze(request_text)
        if agent is N.personal_info_extractor:
            scripted.calls.append("facts")
            return {"facts": scripted.facts(content.split("CUSTOMER MESSAGE:\n", 1)[1])}
        if agent is N.resolution_writer:
            scripted.calls.append("resolve")
            scripted.resolver_inputs.append(content)
            # What the real model reads about the problem: the ticket (ISSUE) and PROBLEM.
            problem = content.split("ISSUE:\n", 1)[1].split("\n\nCONTEXT:", 1)[0]
            return scripted.resolve(problem, scripted.passages)
        if agent is N.decision_reader:
            return {"approved": "yes" in content.split("ANSWER:", 1)[1].lower()}
        raise AssertionError(f"unexpected model call: {agent}")

    class FakeSearch:
        @staticmethod
        def invoke(args):
            scripted.calls.append("search")
            return list(scripted.passages)

    monkeypatch.setattr(N, "run_agent", run_agent)
    monkeypatch.setattr(N, "search_faq", FakeSearch)
    monkeypatch.setattr(N, "security_guard", SecurityGuard(classify=lambda text: scripted.guard(text)))
    from customer_support_agent.support_agent import agent as A

    monkeypatch.setattr(A, "security_guard", N.security_guard)
    monkeypatch.setattr(A, "run_agent", run_agent)
    return scripted


@pytest.fixture
def chat(monkeypatch, tracker, models):
    """Offline: the workflow with scripted models, a fake ticket table and in-memory storage."""
    _patch_tracker(monkeypatch, tracker)
    return _compile()


@pytest.fixture
def live_chat(monkeypatch, tracker):
    """Live: real models and knowledge base, but a fake ticket table and in-memory storage."""
    from customer_support_agent.security import SecurityGuard
    from customer_support_agent.support_agent import agent as A
    from customer_support_agent.support_agent.utils import nodes as N

    _patch_tracker(monkeypatch, tracker)
    guard = SecurityGuard()  # fresh rate limits and strikes
    monkeypatch.setattr(N, "security_guard", guard)
    monkeypatch.setattr(A, "security_guard", guard)
    return _compile()
