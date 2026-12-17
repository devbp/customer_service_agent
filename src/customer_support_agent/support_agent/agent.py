"""Customer support agent (answers from an FAQ knowledge base): builds the LangGraph workflow and runs it.

Workflow for each request:
0. Three model calls run at the same time on every customer message (new requests and
   answers): the security guard, personal-info extraction and request analysis (which also
   sees the last few messages, to resolve "it" or "that ticket"). apply_guard waits for all
   three: a blocked message gets a fixed reply and the other two results are dropped, so
   nothing is saved or acted on.
1. Ask the user for their problem or their issue (bug) ID.
   If they ask to see their bug IDs, the issue agent lists them (list_user_bugs tool).
2. Bug ID given: look it up in the issue table. If found, use the stored issue to find the solution.
   If not found, say so and use the problem description (asking for one if missing).
3. Search the FAQ knowledge base and reply with the solution.
   If it answers an existing issue that is still open (or in progress), that issue is marked
   resolved, not closed (resolve_issue): the model's own judgement never closes a ticket. The
   customer confirms the fix (confirm_resolution, the chat app's buttons) and only then is it
   closed; if it isn't fixed, it is reopened. A resolved ticket that comes back without a
   solution is reopened too (reopen_issue). An answer counts as a solution only if it names
   the knowledge base passages it is based on.
   Asked to delete a bug: the issue agent calls delete_bug, which also pauses for approval.
   Only if the user turned "Let the assistant delete my tickets" on in Settings; otherwise
   the model never sees the tool.
4. No solution in the knowledge base:
   - new problem: the issue agent calls create_bug, which pauses for the user's approval
     (HumanInTheLoopMiddleware) and, on "yes", creates the bug and returns its ID.
   - existing bug: tell the user the team will follow up on that bug (no duplicate is created).

Questions to the user pause the graph with interrupt(); the user's next message resumes it.
A create_bug approval is answered the same way: handle_message turns the reply into an
approve/reject decision.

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
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy

from customer_support_agent.longtermmemory import LongTermMemory
from customer_support_agent.security import clean_text
from customer_support_agent.session_costs import SessionCostStore, track_session_cost

from .utils.nodes import (
    RESOLVABLE_STATUSES,
    GREETING,
    MAX_QUESTIONS,
    analyze_request,
    apply_guard,
    ask_user,
    next_day,
    reopen_issue,
    resolve_issue,
    decision_reader,
    draft_resolution,
    extract_personal_info,
    give_up,
    guard,
    load_memory,
    lookup_issue,
    manage_issues,
    mark_blocked,
    read_message,
    run_agent,
    save_memory,
    search_knowledge,
    security_guard,
    send_reply,
)
from .utils.state import SupportChatState
from .utils.tools import DB_URI, MEMORY_NAMESPACE, issue_tracker

# What each session costs (Supabase session_costs); the table is created on first use.
cost_store = SessionCostStore()


# --- Routers: read the state a node just wrote and name the next node ---


def route_after_guard(
    state: SupportChatState,
) -> Literal["send_reply", "manage_issues", "lookup_issue", "search_knowledge", "give_up", "ask_user"]:
    """After apply_guard: refuse a blocked message; else go where the analysis points."""
    if state.get("blocked"):
        return "send_reply"
    return route_request(state)


def route_request(
    state: SupportChatState,
) -> Literal["manage_issues", "lookup_issue", "search_knowledge", "give_up", "ask_user"]:
    """After the analysis: list bugs, look up the bug ID, search, or ask for more."""
    request = state["request"]
    # A bug ID we already know is missing must not send us back to lookup_issue.
    bug_id = request["bug_id"] if request["bug_id"] != state.get("missing_bug_id") else ""
    # Deleting comes first: "delete one of my tickets" may also read as a list request, and
    # manage_issues acts on delete_bug.
    if request.get("delete_bug"):
        if bug_id:
            return "manage_issues"  # the issue agent deletes it (after the user approves)
        return "give_up" if state.get("questions_asked", 0) >= MAX_QUESTIONS else "ask_user"
    if request.get("list_bugs"):
        return "manage_issues"  # the issue agent lists them
    if bug_id:
        return "lookup_issue"
    if request["description"]:
        return "search_knowledge"
    if state.get("questions_asked", 0) >= MAX_QUESTIONS:
        return "give_up"
    return "ask_user"


def route_lookup(state: SupportChatState) -> Literal["search_knowledge", "ask_user"]:
    """After lookup_issue: search if we have the issue or a description, else ask for one."""
    if state.get("found_issue") or state["request"]["description"]:
        return "search_knowledge"
    return "ask_user"


def route_resolution(
    state: SupportChatState,
) -> Literal["resolve_issue", "reopen_issue", "send_reply", "manage_issues"]:
    """After draft_resolution: mark the user's open issue resolved if the knowledge base
    answered it; reopen a resolved issue that still has no solution; reply if solved or the
    bug already exists; else the issue agent offers a new bug."""
    issue = state.get("found_issue")
    if state.get("solved") and issue and issue["status"] in RESOLVABLE_STATUSES:
        return "resolve_issue"
    if not state.get("solved") and issue and issue["status"] == "resolved":
        return "reopen_issue"
    if state.get("solved") or issue:
        return "send_reply"
    return "manage_issues"


def build_workflow() -> StateGraph:
    """Wire the nodes into the support workflow (uncompiled)."""
    workflow = StateGraph(SupportChatState)

    workflow.add_node("read_message", read_message)
    workflow.add_node("load_memory", load_memory)
    # These three run at the same time (one model call each), then apply_guard joins them.
    workflow.add_node("guard", guard)  # no retry: each run counts towards the rate limit
    workflow.add_node("extract_personal_info", extract_personal_info)
    workflow.add_node("analyze_request", analyze_request)
    workflow.add_node("apply_guard", apply_guard)
    workflow.add_node("give_up", give_up)
    workflow.add_node("ask_user", ask_user)
    workflow.add_node("lookup_issue", lookup_issue, retry_policy=RetryPolicy(max_attempts=3))
    workflow.add_node("search_knowledge", search_knowledge, retry_policy=RetryPolicy(max_attempts=3))
    workflow.add_node("draft_resolution", draft_resolution)
    # Setting the same status twice is harmless, so a retry is safe.
    workflow.add_node("resolve_issue", resolve_issue, retry_policy=RetryPolicy(max_attempts=3))
    workflow.add_node("reopen_issue", reopen_issue, retry_policy=RetryPolicy(max_attempts=3))
    # Issue agent (list / create bugs). No retry policy: a retried run could create the same bug twice.
    workflow.add_node("manage_issues", manage_issues)
    workflow.add_node("send_reply", send_reply)
    workflow.add_node("save_memory", save_memory)

    # Fixed edges
    workflow.add_edge(START, "read_message")
    workflow.add_edge("read_message", "load_memory")
    workflow.add_edge("ask_user", "load_memory")  # an answer goes through the same checks
    # Fan out: the guard checks the message while the other two read it...
    for node in ("guard", "extract_personal_info", "analyze_request"):
        workflow.add_edge("load_memory", node)
    # ...and apply_guard waits for all three before anything is saved or acted on.
    workflow.add_edge(["guard", "extract_personal_info", "analyze_request"], "apply_guard")
    workflow.add_edge("give_up", "send_reply")
    workflow.add_edge("search_knowledge", "draft_resolution")
    workflow.add_edge("manage_issues", "send_reply")
    workflow.add_edge("resolve_issue", "send_reply")
    workflow.add_edge("reopen_issue", "send_reply")
    workflow.add_edge("send_reply", "save_memory")
    workflow.add_edge("save_memory", END)

    # Conditional edges: the router reads the state and returns the next node's name.
    workflow.add_conditional_edges("apply_guard", route_after_guard)
    workflow.add_conditional_edges("lookup_issue", route_lookup)
    workflow.add_conditional_edges("draft_resolution", route_resolution)
    return workflow


workflow = build_workflow()


# --- Running it ---


def session_config(session_id: str, user_id: str) -> dict:
    """Checkpointer config: one thread per session; user_id is saved with each checkpoint
    so a user's sessions can be listed."""
    return {"configurable": {"thread_id": session_id}, "metadata": {"user_id": user_id}}


def is_approval(value: dict) -> bool:
    """True for a HumanInTheLoopMiddleware request (create_bug waiting for approval)."""
    return "action_requests" in value


def interrupt_question(value: dict) -> str:
    """The text to show for an interrupt: a node's ask() question or a tool approval request."""
    if is_approval(value):
        return approval_request(value)["description"]
    return value["question"]


def pending_question(app, session_id: str, user_id: str) -> str | None:
    """The question the agent is waiting on in this session, if any."""
    snapshot = app.get_state(session_config(session_id, user_id))
    return interrupt_question(snapshot.interrupts[0].value) if snapshot.interrupts else None


def approval_request(value: dict) -> dict:
    """The tool call waiting for approval: {"name": ..., "args": {...}, "description": ...}."""
    return value["action_requests"][0]


def handle_message(
    app, session_id: str, user_id: str, message: str, decision: str | None = None
) -> dict:
    """Send one user message. If the agent asked a question, the message answers it;
    otherwise it starts a new request. Long-term memory is handled inside the graph
    (compile it with store=...).

    For a create_bug approval, pass decision="approve" or "reject" (e.g. from buttons);
    without it, the message text is read as yes/no.

    Returns the graph result: result["__interrupt__"] holds a new question, else
    result["response"] is the reply.

    Every model call made for the message is counted, and its cost is added to the session's
    row in the session_costs table (session_costs.py).
    """
    with track_session_cost(user_id, session_id, cost_store):
        return _handle_message(app, session_id, user_id, message, decision)


def _handle_message(app, session_id: str, user_id: str, message: str, decision: str | None) -> dict:
    config = session_config(session_id, user_id)
    snapshot = app.get_state(config)
    if not snapshot.interrupts:
        return app.invoke({"message": message, "user_id": user_id}, config)

    value = snapshot.interrupts[0].value
    if not is_approval(value):
        return app.invoke(Command(resume=message), config)  # answer to ask()

    # create_bug is waiting for approval: read the free-text reply as yes/no and resume the
    # issue agent with the matching decision. The question and answer go into the chat history.
    question = interrupt_question(value)
    message = clean_text(message)
    reply = HumanMessage(message)
    if decision is None and security_guard.check_content(user_id, message):
        decision = "reject"  # never create a ticket because of a blocked message
        reply = mark_blocked(reply)
    if decision is None:
        read = run_agent(decision_reader, [{"role": "user", "content": f"QUESTION: {question}\nANSWER: {message}"}])
        decision = "approve" if read["approved"] else "reject"
    answer = {"type": "approve"} if decision == "approve" else {"type": "reject", "message": "The customer said no."}
    return app.invoke(
        Command(
            resume={"decisions": [answer]},
            update={"messages": [AIMessage(question), reply]},
        ),
        config,
    )


def confirm_resolution(app, session_id: str, user_id: str, bug_id: str, fixed: bool) -> str | None:
    """The customer's answer to "did this fix it?" for a ticket marked resolved: close it, or
    reopen it for the support team. The reply is added to the session's history. Returns the
    reply, or None if the user has no such ticket or it is no longer waiting for confirmation."""
    issue = issue_tracker.get_issue(bug_id, username=user_id)  # their own tickets only
    if issue is None or issue["status"] != "resolved":
        return None
    if fixed:
        issue_tracker.update_status(bug_id, "closed")
        reply = f"Glad that fixed it! I've closed **{bug_id}**."
        outcome = "issue closed by customer"
    else:
        issue_tracker.update_status(bug_id, "open")
        reply = f"Sorry it didn't help. I've reopened **{bug_id}**, and our support team will follow up with you by {next_day()}."
        outcome = "issue reopened by customer"
    # Recorded as if the last node wrote it, so the thread stays finished (no node runs).
    app.update_state(
        session_config(session_id, user_id),
        {"messages": [AIMessage(reply, response_metadata={"outcome": outcome, "bug_id": bug_id})]},
        as_node="save_memory",
    )
    return reply


def reply_text(result: dict) -> str:
    """The agent's question or reply from a graph result."""
    if "__interrupt__" in result:
        return interrupt_question(result["__interrupt__"][0].value)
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
