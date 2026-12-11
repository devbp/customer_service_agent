"""LIGHTIFY customer support agent: builds the LangGraph workflow and runs it.

Workflow for each request:
1. Ask the user for their problem or their issue (bug) ID.
   If they ask to see their bug IDs, list them with the list_user_bugs tool.
2. Bug ID given: look it up in Postgres. If found, use the stored issue to find the solution.
   If not found, say so and use the problem description (asking for one if missing).
3. Search the FAQ knowledge base and reply with the solution.
4. No solution in the knowledge base:
   - new problem: ask whether to create a bug for a next-day follow-up; create it on "yes"
     and return the bug ID.
   - existing bug: tell the user the team will follow up on that bug (no duplicate is created).

Questions to the user pause the graph with interrupt(); the user's next message resumes it.

Memory:
- Short-term (per session): the checkpointer, one thread per session ID.
- Long-term (per user): the store passed to compile(store=...), read and written by the nodes.

Layout:
    support_agent/
    ├── utils/
    │   ├── tools.py   # tools and shared resources (issue tracker, FAQ search, settings)
    │   ├── nodes.py   # node functions, prompts and models
    │   └── state.py   # graph state and structured-output schemas
    ├── agent.py       # this file: builds the graph and runs it
    └── __main__.py    # terminal chat entry point

Terminal chat:  python -m uv run python -m customer_support_agent.support_agent
"""

import uuid

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy

from customer_support_agent.longtermmemory import LongTermMemory

from .utils.nodes import (
    GREETING,
    analyze_request,
    ask_user,
    create_issue,
    draft_resolution,
    extract_personal_info,
    list_bugs,
    load_memory,
    lookup_issue,
    offer_bug,
    read_message,
    save_memory,
    search_knowledge,
    send_reply,
)
from .utils.state import SupportChatState
from .utils.tools import DB_URI, MEMORY_NAMESPACE


def build_workflow() -> StateGraph:
    """Wire the nodes into the support workflow (uncompiled)."""
    workflow = StateGraph(SupportChatState)

    workflow.add_node("read_message", read_message)
    workflow.add_node("load_memory", load_memory)
    workflow.add_node("extract_personal_info", extract_personal_info)
    workflow.add_node("analyze_request", analyze_request)
    workflow.add_node("ask_user", ask_user)
    workflow.add_node("list_bugs", list_bugs, retry_policy=RetryPolicy(max_attempts=3))
    workflow.add_node("lookup_issue", lookup_issue, retry_policy=RetryPolicy(max_attempts=3))
    workflow.add_node("search_knowledge", search_knowledge, retry_policy=RetryPolicy(max_attempts=3))
    workflow.add_node("draft_resolution", draft_resolution)
    workflow.add_node("offer_bug", offer_bug)
    # No retry policy: a retried INSERT could create the same bug twice.
    workflow.add_node("create_issue", create_issue)
    workflow.add_node("send_reply", send_reply)
    workflow.add_node("save_memory", save_memory)

    # Fixed edges; the rest of the routing is done by the nodes with Command(goto=...).
    workflow.add_edge(START, "read_message")
    workflow.add_edge("read_message", "load_memory")
    workflow.add_edge("load_memory", "extract_personal_info")
    workflow.add_edge("extract_personal_info", "analyze_request")
    workflow.add_edge("send_reply", "save_memory")
    workflow.add_edge("save_memory", END)
    return workflow


workflow = build_workflow()


# --- Running it ---


def session_config(session_id: str, user_id: str) -> dict:
    """Checkpointer config: one thread per session; user_id is saved with each checkpoint
    so a user's sessions can be listed."""
    return {"configurable": {"thread_id": session_id}, "metadata": {"user_id": user_id}}


def pending_question(app, session_id: str, user_id: str) -> str | None:
    """The question the agent is waiting on in this session, if any."""
    snapshot = app.get_state(session_config(session_id, user_id))
    return snapshot.interrupts[0].value["question"] if snapshot.interrupts else None


def handle_message(app, session_id: str, user_id: str, message: str) -> dict:
    """Send one user message. If the agent asked a question, the message answers it;
    otherwise it starts a new request. Long-term memory is handled inside the graph
    (compile it with store=...).

    Returns the graph result: result["__interrupt__"] holds a new question, else
    result["response"] is the reply.
    """
    config = session_config(session_id, user_id)
    if pending_question(app, session_id, user_id):
        return app.invoke(Command(resume=message), config)
    return app.invoke({"message": message, "user_id": user_id}, config)


def reply_text(result: dict) -> str:
    """The agent's question or reply from a graph result."""
    if "__interrupt__" in result:
        return result["__interrupt__"][0].value["question"]
    return result["response"]


def chat(user_id: str = "demo-user", session_id: str | None = None) -> None:
    """Terminal chat. Type 'quit' to exit."""
    session_id = session_id or f"session-{uuid.uuid4()}"

    # Everything that uses the checkpointer and store must stay inside this block.
    with (
        PostgresSaver.from_conn_string(DB_URI) as checkpointer,
        LongTermMemory(namespace=MEMORY_NAMESPACE) as memory,
    ):
        checkpointer.setup()  # create the checkpoint tables if missing
        # checkpointer: per-session history; store: per-user long-term memory for the nodes.
        app = workflow.compile(checkpointer=checkpointer, store=memory.store)

        print(f"Agent: {GREETING.replace('**', '')}")
        while True:
            try:
                message = input("\nYou: ").strip()
            except EOFError:  # input closed (Ctrl+Z / Ctrl+D or piped input ended)
                break
            if not message or message.lower() in {"quit", "exit"}:
                break
            result = handle_message(app, session_id, user_id, message)
            print(f"Agent: {reply_text(result)}")
