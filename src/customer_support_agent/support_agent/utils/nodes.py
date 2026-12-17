"""Node functions for the support agent graph, plus the prompts and models they use."""

import re
from datetime import date, timedelta

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    SummarizationMiddleware,
    wrap_model_call,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from customer_support_agent.branding import for_product
from customer_support_agent.longtermmemory import LongTermMemory
from customer_support_agent.models.chat import fallback_middleware, make_chat_model
from customer_support_agent.security import UNTRUSTED_TEXT_RULE, SecurityGuard, clean_text, guard_reply

from .reply_styles import DEFAULT_REPLY_STYLE, REPLY_STYLE_SETTING, style_instruction
from .state import Decision, PersonalInfo, RequestAnalysis, Resolution, SupportChatState, SupportContext
from .tools import (
    DELETE_TICKETS_SETTING,
    ISSUES,
    MEMORY_NAMESPACE,
    PROFILE,
    create_bug,
    delete_bug,
    issue_tracker,
    list_user_bugs,
    search_faq,
)

MAX_QUESTIONS = 3  # follow-up questions per request before giving up

# --- Messages and prompts ---

GREETING = (
    "Hi! Please describe your **problem**, or give your **issue ID** (e.g. BUG-00001) "
    "if you already have one."
)
ASK_PROBLEM = "Please describe your problem, or give your issue ID (e.g. BUG-00001)."
NOTHING_TO_GO_ON = (
    "I still couldn't identify a problem or issue ID. Start a new message whenever you're ready "
    "to describe it."
)

ANALYZE_PROMPT = """You read a customer's support chat request.

list_bugs: true if they ask to see, list or look up their existing bugs, issues, tickets or
  issue IDs (e.g. "what are my bug IDs?", "show my open issues"); otherwise false.
  Asking about one specific issue ID (e.g. "what about BUG-00007?") is NOT list_bugs.
delete_bug: true if they ask to delete or remove one of their bugs/issues/tickets (e.g.
  "delete BUG-00007", "remove my ticket 7"); otherwise false. Closing is NOT deleting.
bug_id: the issue ID they gave (formats like BUG-00001, bug 1, #1); "" if none.
description: the problem they describe, in their words; "" if they have not described a
  problem (greetings like "hi" or "I need help" are not a problem description). A how-to
  question about the product (e.g. "How do I reset my gateway?") IS a description.
issue_type: question, bug (broken/erroring), billing, feature (request), or complex.
Consider the whole REQUEST, including answers to follow-up questions; later lines win.

EARLIER CONVERSATION (if given) is the end of this chat session before the REQUEST. Use it only
to understand what the REQUEST refers to:
- If the REQUEST points back to something earlier ("it", "that ticket", "step 3", "still not
  working", "the other lamp"), fill in bug_id and description from it, so description makes
  sense on its own (e.g. "Step 3 of returning an item: where do I get the return label?").
- If the REQUEST is a new topic, ignore EARLIER CONVERSATION: never copy a bug ID or problem
  from it into an unrelated request."""

PERSONAL_INFO_PROMPT = """Extract personal information the customer states about themselves
in their message: name, email, phone, location, devices or products they own, setup details,
preferences. Write each as a short third-person fact, e.g. "Name is Anna", "Owns 2 of the products".

Return only NEW facts that are not already in KNOWN FACTS. Do not include the problem they are
reporting, guesses, or anything they did not say. Return an empty list if there is nothing new."""

RESOLUTION_PROMPT = f"""You are a customer support chat agent{for_product()}.
Write the solution to the customer's problem.

Rules:
- Base the solution ONLY on the CONTEXT below. Do not invent steps, products or policies.
- solved: true only if the CONTEXT contains steps or an answer that specifically fixes or
  answers THIS problem. Related but general information (e.g. a full system reset for an
  unrelated symptom) does not count. If your reply would have to say the context doesn't
  cover the problem, solved must be false (the reply is then not shown).
- used_passages: the numbers of the CONTEXT passages ([1], [2], ...) your reply is based on.
  If no passage supports the reply, solved must be false. Don't write the numbers in the reply.
- If an ISSUE is given, mention its ID, but not its status: the system adds what happens
  to the issue after your reply.
- If NOT FOUND names an issue ID, say briefly that it was not found.
- Use CUSTOMER PROFILE only to personalise the reply (e.g. their name, products they own).
- Earlier messages are this chat session's history (possibly summarized). Use them only for
  continuity (e.g. don't repeat steps already given); the solution still comes from CONTEXT.
- Write in the REPLY STYLE given after the CONTEXT. The style changes only the wording:
  every fact, figure, condition and step the answer needs stays in, and nothing is added to
  sound warmer or more complete. If the customer's latest message asks for another tone or
  length (e.g. "explain in more detail"), follow that for this reply.
- Use numbered steps for procedures, each step on its own line, in every style.
- No subject or signature.
{UNTRUSTED_TEXT_RULE}"""

DECISION_PROMPT = "Did the customer agree to the question? Answer approved true or false."

ISSUE_AGENT_PROMPT = f"""You manage a customer's support issues (bugs) in the database.
- To show the customer's bugs, call list_user_bugs. Pass a status filter only if they ask
  for one (open, in_progress, resolved, closed).
- To log a new bug, call create_bug right away with the description and issue type you are
  given, and a short title you write for it (at most 10 words, no bug ID). Do NOT ask the customer for permission yourself: the system shows them an approval
  question before the tool runs. If they reject it, do not try again.
- To delete a bug, call delete_bug with the bug ID you are given. The system asks the
  customer to approve it first. Never delete a bug the customer did not name.
- Call each tool at most once. After the tool result, reply in one short sentence.
{UNTRUSTED_TEXT_RULE}"""

# Replies must not quote these (guard_reply).
PRIVATE_PROMPTS = [ANALYZE_PROMPT, PERSONAL_INFO_PROMPT, RESOLUTION_PROMPT, ISSUE_AGENT_PROMPT]

# --- Agents ---

# The chat model and its fallbacks are defined in customer_support_agent/models
# (names in models/config.py; FALLBACK_MODELS in .env overrides the fallbacks).
model = make_chat_model()
fallback = fallback_middleware()

# Long sessions: once the messages sent to an agent pass ~1000 tokens, older ones are
# replaced by a summary and the 20 most recent are kept as they are.
summarization = SummarizationMiddleware(model=model, trigger=("tokens", 1000), keep=("messages", 20))

# Each agent needs one model call per run (two if it must retry a malformed structured
# answer). Anything past 5 means it is looping: stop with an error instead of spending more.
# run_limit counts per invoke(); the summarization call is not counted.
call_limit = ModelCallLimitMiddleware(run_limit=5, exit_behavior="error")


def structured_agent(schema: type, system_prompt: str):
    """An agent (no tools) that answers with `schema`; long inputs are summarized first,
    and a run is stopped after 5 model calls."""
    return create_agent(
        model=model,
        tools=[],
        system_prompt=system_prompt,
        # The bare schema lets each model use its own structured output (provider-native
        # where supported). ToolStrategy forces a tool call, which Claude via OpenRouter rejects,
        # so a Claude fallback would fail.
        response_format=schema,
        middleware=[call_limit, *fallback, summarization],
    )


def run_agent(agent, messages: list) -> dict:
    """Invoke an agent and return its structured answer."""
    return agent.invoke({"messages": messages})["structured_response"]


request_analyzer = structured_agent(RequestAnalysis, ANALYZE_PROMPT)
resolution_writer = structured_agent(Resolution, RESOLUTION_PROMPT)
decision_reader = structured_agent(Decision, DECISION_PROMPT)
personal_info_extractor = structured_agent(PersonalInfo, PERSONAL_INFO_PROMPT)


def bug_offer_question(*_) -> str:
    """The question the user sees when create_bug waits for approval."""
    return (
        "I couldn't find a solution for this in our knowledge base. Would you like me to "
        f"create a new bug so our support team can follow up with you by {next_day()}?"
    )


def delete_offer_question(tool_call, *_) -> str:
    """The question the user sees when delete_bug waits for approval."""
    return (
        f"Do you want me to permanently delete {tool_call['args'].get('bug_id', 'this bug')}? "
        "This can't be undone."
    )


@wrap_model_call
def hide_delete_unless_enabled(request: ModelRequest, handler):
    """The model sees delete_bug only when the customer turned ticket deletion on."""
    if not request.runtime.context.can_delete:
        request = request.override(tools=[t for t in request.tools if getattr(t, "name", "") != "delete_bug"])
    return handler(request)


# Issue agent: the only agent that touches the issue table. It lists the user's bugs, creates
# new ones and (if the user turned it on) deletes them; create_bug and delete_bug pause for
# the user's approval first. Run inside a graph node,
# it uses the graph's checkpointer, so the pause survives between chat messages.
issue_agent = create_agent(
    model=model,
    tools=[list_user_bugs, create_bug, delete_bug],
    system_prompt=ISSUE_AGENT_PROMPT,
    context_schema=SupportContext,
    middleware=[
        call_limit,
        *fallback,
        hide_delete_unless_enabled,
        HumanInTheLoopMiddleware(
            interrupt_on={
                "create_bug": {"allowed_decisions": ["approve", "reject"], "description": bug_offer_question},
                "delete_bug": {"allowed_decisions": ["approve", "reject"], "description": delete_offer_question},
                "list_user_bugs": False,  # read-only: no approval needed
            }
        ),
    ],
)

# Checks every customer message before the other nodes use it (see security.py).
security_guard = SecurityGuard()

# --- Helpers ---


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) or "(none)"


def normalize_bug_id(raw: str) -> str:
    """'bug 1', '#1', 'BUG-1' -> 'BUG-00001'; '' if there is no number."""
    digits = re.search(r"\d+", raw or "")
    return f"BUG-{int(digits.group()):05d}" if digits else ""


def next_day() -> str:
    return (date.today() + timedelta(days=1)).strftime("%A, %d %B %Y")


def user_memory(runtime: Runtime) -> LongTermMemory | None:
    """LongTermMemory helpers over the store given to compile(store=...); None without a store."""
    if runtime.store is None:
        return None
    return LongTermMemory(namespace=MEMORY_NAMESPACE, store=runtime.store)


def ask(question: str) -> tuple[str, list[AnyMessage]]:
    """Pause the graph with a question; returns the user's answer and the Q&A messages."""
    answer = clean_text(interrupt({"question": question}))
    return answer, [AIMessage(question), HumanMessage(answer)]


def source_labels(passages: list[str]) -> list[str]:
    """Each passage's source label ("[FAQ page 3]" -> "FAQ page 3"), once each, in order."""
    return list(dict.fromkeys(p.split("\n", 1)[0].strip().removeprefix("[").removesuffix("]") for p in passages))


def mark_blocked(message: HumanMessage) -> HumanMessage:
    """The same message, flagged: it stays visible in the chat but no agent reads it again."""
    return message.model_copy(update={"additional_kwargs": {**message.additional_kwargs, "blocked": True}})


def safe_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    """The conversation without the messages the security guard stopped."""
    return [m for m in messages if not m.additional_kwargs.get("blocked")]


HISTORY_MESSAGES = 6  # earlier messages the request analyzer sees
HISTORY_CHARS = 500  # per message; agent replies can be long


def earlier_conversation(state: SupportChatState) -> str:
    """The last few messages of the session before this request (blocked ones left out),
    as text for the request analyzer."""
    earlier = safe_history(state.get("messages", [])[: state.get("history_start", 0)])[-HISTORY_MESSAGES:]
    lines = []
    for m in earlier:
        speaker = "Customer" if isinstance(m, HumanMessage) else "Agent"
        text = " ".join(m.text.split())
        lines.append(f"{speaker}: {text[:HISTORY_CHARS]}{'...' if len(text) > HISTORY_CHARS else ''}")
    return "\n".join(lines)


# --- Nodes ---


def read_message(state: SupportChatState) -> dict:
    """Start a new request: add the message to the history and clear per-request results."""
    message = clean_text(state["message"])
    return {
        "message": message,
        "messages": [HumanMessage(message)],
        "request_text": message,
        "history_start": len(state.get("messages") or []),
        "blocked": None,
        "personal_facts": None,
        "request": None,
        "questions_asked": 0,
        "found_issue": None,
        "missing_bug_id": None,
        "created_issue": None,
        "deleted_issue": None,
        "resolved_issue": None,
        "reopened_issue": None,
        "search_results": None,
        "cited_sources": None,
        "solved": None,
        "listed_bugs": None,
        "response": None,
    }


def guard(state: SupportChatState) -> dict:
    """Security guard: check the newest customer message (a new request or an answer to a
    follow-up question). Runs at the same time as extract_personal_info and analyze_request;
    apply_guard then discards their results if the message is blocked, before anything is
    saved, searched or created. A blocked request gets a fixed reply."""
    message = state["messages"][-1]
    blocked = security_guard.check_message(state.get("user_id", ""), message.text, context=state["request_text"])
    if blocked is None:
        return {}
    return {
        "blocked": blocked.category,
        "response": blocked.reply,
        "messages": [mark_blocked(message)],  # same ID: replaces the message
    }


def apply_guard(state: SupportChatState, runtime: Runtime) -> dict:
    """Runs once guard, extract_personal_info and analyze_request have all finished. A blocked
    message: drop what the other two found (route_after_guard in agent.py sends it to
    send_reply). Otherwise save the new personal facts; the request goes on as analyzed."""
    if state.get("blocked"):
        return {"request": None, "personal_facts": None}
    facts = state.get("personal_facts") or []
    if facts and (memory := user_memory(runtime)):
        for fact in facts:
            memory.save(state.get("user_id", ""), fact, PROFILE)
    # Keep the profile in state current for the reply later in this run.
    return {"user_profile": (state.get("user_profile") or []) + facts}


def load_memory(state: SupportChatState, runtime: Runtime) -> dict:
    """Read the user's profile and recent issues from the long-term store."""
    memory = user_memory(runtime)
    if memory is None:
        return {"user_profile": [], "past_issues": [], "reply_style": DEFAULT_REPLY_STYLE}
    user_id = state.get("user_id", "")
    return {
        "user_profile": memory.get(user_id, PROFILE),
        "past_issues": memory.get(user_id, ISSUES)[-5:],
        # Read on every message, so a change on the Settings page applies to the next reply.
        "reply_style": memory.get_setting(user_id, REPLY_STYLE_SETTING, DEFAULT_REPLY_STYLE),
    }


def extract_personal_info(state: SupportChatState) -> dict:
    """Pick out new personal information in the newest customer message. Not saved here:
    apply_guard saves it once the guard has passed the message."""
    info = run_agent(
        personal_info_extractor,
        [
            {
                "role": "user",
                "content": f"KNOWN FACTS:\n{_bullets(state.get('user_profile') or [])}\n\n"
                f"CUSTOMER MESSAGE:\n{state['messages'][-1].text}",
            }
        ],
    )
    return {"personal_facts": info.get("facts", [])}


def analyze_request(state: SupportChatState) -> dict:
    """Find the problem and/or bug ID (route_request in agent.py decides what's next)."""
    earlier = earlier_conversation(state)
    content = (f"EARLIER CONVERSATION:\n{earlier}\n\n" if earlier else "") + f"REQUEST:\n{state['request_text']}"
    request = run_agent(request_analyzer, [{"role": "user", "content": content}])
    request["bug_id"] = normalize_bug_id(request.get("bug_id", ""))
    return {"request": request}


def give_up(state: SupportChatState) -> dict:
    """Too many follow-up questions without a problem or bug ID."""
    return {"response": NOTHING_TO_GO_ON}


def ask_user(state: SupportChatState) -> dict:
    """Ask for the problem or bug ID; the answer is re-analyzed."""
    missing = state.get("missing_bug_id")
    if (state.get("request") or {}).get("delete_bug"):
        question = "Which ticket do you want to delete? Please give its ID (e.g. BUG-00001)."
    elif missing:
        question = f"I couldn't find issue {missing} in your issues. Please describe the problem so I can help."
    else:
        question = ASK_PROBLEM
    answer, messages = ask(question)
    return {
        "messages": messages,
        "request_text": f"{state['request_text']}\n{answer}",
        "questions_asked": state.get("questions_asked", 0) + 1,
    }


def lookup_issue(state: SupportChatState) -> dict:
    """Find the bug ID in the issue table (the user's own issues only)."""
    request = state["request"]
    issue = issue_tracker.get_issue(request["bug_id"], username=state.get("user_id", ""))
    if issue:
        return {"found_issue": {**issue, "created_date": issue["created_date"].isoformat()}}
    return {"missing_bug_id": request["bug_id"]}


def search_knowledge(state: SupportChatState) -> dict:
    """Search the FAQ knowledge base for the problem using the search_faq tool."""
    issue = state.get("found_issue")
    request = state.get("request") or {}
    query = "\n".join(
        part for part in (issue["issue_description"] if issue else "", request.get("description", "")) if part
    ) or state["request_text"]
    results = search_faq.invoke({"query": query, "k": 4})
    return {"search_results": results}


def draft_resolution(state: SupportChatState) -> dict:
    """Write the solution from the knowledge base, and report whether it actually has one."""
    issue = state.get("found_issue")
    request = state.get("request") or {}
    results = state.get("search_results") or []
    issue_text = (
        f"{issue['bug_id']} \"{issue['title']}\" ({issue['issue_type']}, status {issue['status']}, "
        f"created {issue['created_date'][:10]}): {issue['issue_description']}"
        if issue
        else "(none)"
    )
    # The session's conversation so far (summarized by the middleware once it gets long),
    # then the request with its knowledge base context. The last message is left out: it is
    # the current request (or the latest answer), already in PROBLEM / request_text.
    resolution = run_agent(
        resolution_writer,
        [
            *safe_history(state.get("messages", [])[:-1]),
            {
                "role": "user",
                "content": (
                    f"CUSTOMER PROFILE:\n{_bullets(state.get('user_profile') or [])}\n\n"
                    f"ISSUE:\n{issue_text}\n\n"
                    f"NOT FOUND: {state.get('missing_bug_id') or '(none)'}\n\n"
                    f"PROBLEM:\n{request.get('description') or state['request_text']}\n\n"
                    f"CONTEXT:\n" + ("\n\n---\n\n".join(f"[{n}] {r}" for n, r in enumerate(results, 1)) or "(no context found)")
                    # Last, so the style is fresh when the model starts writing.
                    + f"\n\nREPLY STYLE:\n{style_instruction(state.get('reply_style'))}"
                ),
            },
        ]
    )

    # The model's own "solved" counts only if it names passages that exist: an answer that
    # rests on nothing in the knowledge base is never treated as a solution.
    cited = sorted({n for n in resolution.get("used_passages") or [] if isinstance(n, int) and 1 <= n <= len(results)})
    if resolution["solved"] and cited:
        return {"solved": True, "response": resolution["reply"], "cited_sources": [results[n - 1] for n in cited]}
    if issue:
        # The bug is already logged; no duplicate. The team follows up on it.
        response = (
            f"I couldn't find a solution for {issue['bug_id']} in our knowledge base yet. "
            f"The issue is **{issue['status']}**, and our support team will follow up with you "
            f"by {next_day()}."
        )
        return {"solved": False, "response": response}
    return {"solved": False}  # route_resolution sends this to manage_issues (offer a new bug)


RESOLVABLE_STATUSES = ("open", "in_progress")
# send_reply's outcome for a ticket waiting for the customer to confirm the fix; the chat
# app shows its confirm buttons under replies with this outcome.
AWAITING_CONFIRMATION = "solved from knowledge base, awaiting confirmation"


def resolve_issue(state: SupportChatState) -> dict:
    """The knowledge base answered an existing open issue: mark it resolved, not closed. Only
    the customer closes it, by confirming the fix (confirm_resolution in agent.py), or an admin.
    (route_resolution in agent.py sends only solved, still-open issues here.)"""
    issue = state["found_issue"]
    resolved = issue_tracker.update_status(issue["bug_id"], "resolved")
    if resolved is None:  # deleted meanwhile: just give the answer
        return {}
    resolved = {**resolved, "created_date": resolved["created_date"].isoformat()}
    note = (
        f"I've marked **{resolved['bug_id']}** (\"{resolved['title']}\") as resolved. If this "
        "fixed it, confirm and I'll close the ticket. If it didn't, tell me and I'll reopen it "
        "for our support team."
    )
    return {"resolved_issue": resolved, "found_issue": resolved, "response": f"{state['response']}\n\n{note}"}


def reopen_issue(state: SupportChatState) -> dict:
    """A ticket marked resolved came back without a solution: set it to open again, so the
    support team sees it. (route_resolution in agent.py sends only such tickets here.)"""
    issue = state["found_issue"]
    reopened = issue_tracker.update_status(issue["bug_id"], "open")
    if reopened is None:
        return {}
    reopened = {**reopened, "created_date": reopened["created_date"].isoformat()}
    response = (
        f"I've reopened **{reopened['bug_id']}**, since the earlier answer didn't solve it. "
        f"Our support team will follow up with you by {next_day()}."
    )
    return {"reopened_issue": reopened, "found_issue": reopened, "response": response}


def deletion_enabled(runtime: Runtime, user_id: str) -> bool:
    """The user's "delete tickets" setting (Settings page of the chat app); off by default."""
    memory = user_memory(runtime)
    return bool(memory and memory.get_setting(user_id, DELETE_TICKETS_SETTING, False))


def manage_issues(state: SupportChatState, runtime: Runtime) -> dict:
    """Database work through the issue agent: list the user's bugs, delete one, or (no
    solution found) create a new bug. create_bug and delete_bug pause for the user's approval
    (HumanInTheLoopMiddleware); handle_message in agent.py turns their yes/no into the
    approve/reject decision."""
    request = state.get("request") or {}
    user_id = state.get("user_id", "")
    # Read on every run (also when resuming an approval), so turning it off takes effect at once.
    can_delete = deletion_enabled(runtime, user_id)
    if request.get("delete_bug"):
        if not can_delete:
            return {
                "response": "Deleting tickets is turned off for your account. You can turn it on "
                "under **Settings**, or ask me to look at the ticket instead."
            }
        if issue_tracker.get_issue(request["bug_id"], username=user_id) is None:
            # Not theirs (or no such ticket): don't ask them to confirm a deletion that can't happen.
            return {"response": f"You don't have a ticket {request['bug_id']}, so nothing was deleted."}
        task = f"The customer asks to delete their bug {request['bug_id']}. Delete it."
    elif request.get("list_bugs"):
        task = f"The customer asks:\n{state['request_text']}\n\nList their bugs."
    else:
        task = (
            "No solution was found in the knowledge base. Create a bug for this problem.\n"
            f"Description: {request.get('description') or state['request_text']}\n"
            f"Issue type: {request.get('issue_type', 'complex')}"
        )
    result = issue_agent.invoke(
        {"messages": [{"role": "user", "content": task}]},
        context=SupportContext(user_id=user_id, can_delete=can_delete),
    )

    # Build the reply from what the tools actually did.
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    for msg in tool_messages:
        if msg.name == "list_user_bugs":
            text = f"{msg.content}\n\nGive me a bug ID to see its solution, or describe a new problem."
            return {"response": text, "listed_bugs": True}
        if msg.name == "create_bug" and msg.artifact:
            issue = msg.artifact
            response = (
                f"I've created a new bug for you.\n\n"
                f"- **Bug ID:** {issue['bug_id']}\n"
                f"- **Title:** {issue['title']}\n"
                f"- **Type:** {issue['issue_type']}\n"
                f"- **Status:** {issue['status']}\n"
                f"- **Created:** {issue['created_date'][:16].replace('T', ' ')}\n\n"
                f"Our support team will follow up with you by {next_day()}. "
                f"You can ask about it any time with the bug ID."
            )
            return {"created_issue": issue, "response": response}
        if msg.name == "delete_bug":
            if msg.artifact:
                issue = msg.artifact
                return {"deleted_issue": issue, "response": f"I've deleted **{issue['bug_id']}** (\"{issue['title']}\")."}
            if msg.status == "error":  # the user rejected it
                return {"response": "Okay, I haven't deleted anything."}
            return {"response": msg.content}  # not their bug, or deletion turned off
    if any(msg.name == "create_bug" for msg in tool_messages):  # the user rejected it
        return {"response": "Okay, I haven't created a bug. Let me know if there's anything else I can help with."}
    return {"response": result["messages"][-1].text}


def send_reply(state: SupportChatState) -> dict:
    """Check the reply and add it to the conversation history (the caller displays it)."""
    response = guard_reply(state["response"], PRIVATE_PROMPTS)
    issue = state.get("created_issue") or state.get("deleted_issue") or state.get("found_issue")
    if state.get("blocked"):
        outcome = "blocked by security guard"
    elif state.get("listed_bugs"):
        outcome = "listed bug IDs"
    elif state.get("created_issue"):
        outcome = "bug created"
    elif state.get("deleted_issue"):
        outcome = "bug deleted"
    elif state.get("resolved_issue"):
        outcome = AWAITING_CONFIRMATION
    elif state.get("reopened_issue"):
        outcome = "issue reopened"
    elif state.get("solved"):
        outcome = "solved from knowledge base"
    elif state.get("solved") is False:
        outcome = "no solution found"
    else:
        outcome = None
    reply = AIMessage(
        response,
        response_metadata={
            "outcome": outcome,
            "bug_id": issue["bug_id"] if issue else None,
            # Only the passages the answer used (all that were searched when there's no answer).
            "sources": source_labels(state.get("cited_sources") or state.get("search_results") or []),
        },
    )
    return {"messages": [reply], "response": response}


def save_memory(state: SupportChatState, runtime: Runtime) -> dict:
    """Request finished: record the user ID and this issue in the long-term store."""
    memory = user_memory(runtime)
    if memory is None:
        return {}
    user_id = state.get("user_id", "")
    memory.register_user(user_id)
    request = state.get("request") or {}
    if issue := state.get("created_issue"):
        memory.save(user_id, f"Created {issue['bug_id']} ({issue['issue_type']}): {issue['title']}", ISSUES)
    elif issue := state.get("deleted_issue"):
        memory.save(user_id, f"Deleted {issue['bug_id']}: {issue['title']}", ISSUES)
    elif issue := state.get("resolved_issue"):
        memory.save(user_id, f"{issue['bug_id']} ({issue['title']}) answered from the knowledge base, marked resolved", ISSUES)
    elif issue := state.get("reopened_issue"):
        memory.save(user_id, f"{issue['bug_id']} ({issue['title']}) still not solved, reopened", ISSUES)
    elif issue := state.get("found_issue"):
        memory.save(user_id, f"Asked about {issue['bug_id']}: {issue['title']}", ISSUES)
    elif request.get("description") and not state.get("listed_bugs") and not request.get("delete_bug"):
        status = "solved" if state.get("solved") else "no solution found"
        memory.save(user_id, f"{request['description']} ({status})", ISSUES)
    return {}
