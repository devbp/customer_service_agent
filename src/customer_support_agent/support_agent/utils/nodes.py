"""Node functions for the support agent graph, plus the prompts and models they use."""

import re
from datetime import date, timedelta
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from customer_support_agent.longtermmemory import LongTermMemory

from .state import Decision, PersonalInfo, RequestAnalysis, Resolution, SupportChatState
from .tools import ISSUES, MEMORY_NAMESPACE, PROFILE, issue_tracker, list_user_bugs, search_faq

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
bug_id: the issue ID they gave (formats like BUG-00001, bug 1, #1); "" if none.
description: the problem they describe, in their words; "" if they have not described a
  problem (greetings like "hi" or "I need help" are not a problem description).
issue_type: question, bug (broken/erroring), billing, feature (request), or complex.
Consider the whole REQUEST, including answers to follow-up questions; later lines win."""

PERSONAL_INFO_PROMPT = """Extract personal information the customer states about themselves
in their message: name, email, phone, location, devices or products they own, setup details,
preferences. Write each as a short third-person fact, e.g. "Name is Anna", "Owns 6 LIGHTIFY bulbs".

Return only NEW facts that are not already in KNOWN FACTS. Do not include the problem they are
reporting, guesses, or anything they did not say. Return an empty list if there is nothing new."""

RESOLUTION_PROMPT = """You are a customer support chat agent for OSRAM LIGHTIFY smart lighting.
Write the solution to the customer's problem.

Rules:
- Base the solution ONLY on the CONTEXT below. Do not invent steps, products or policies.
- solved: true only if the CONTEXT contains steps or an answer that specifically fixes or
  answers THIS problem. Related but general information (e.g. a full system reset for an
  unrelated symptom) does not count. If your reply would have to say the context doesn't
  cover the problem, solved must be false (the reply is then not shown).
- If an ISSUE is given, mention its ID and status.
- If NOT FOUND names an issue ID, say briefly that it was not found.
- Use CUSTOMER PROFILE only to personalise the reply (e.g. their name, devices they own).
- Be concise and friendly, as in a chat. Use numbered steps for procedures.
- No subject or signature."""

DECISION_PROMPT = "Did the customer agree to the question? Answer approved true or false."

# --- Models ---

model = init_chat_model("openrouter:openai/gpt-6-luna")
request_analyzer = model.with_structured_output(RequestAnalysis)
resolution_writer = model.with_structured_output(Resolution)
decision_reader = model.with_structured_output(Decision)
personal_info_extractor = model.with_structured_output(PersonalInfo)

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
    answer = interrupt({"question": question})
    return answer, [AIMessage(question), HumanMessage(answer)]


# --- Nodes ---


def read_message(state: SupportChatState) -> dict:
    """Start a new request: add the message to the history and clear per-request results."""
    return {
        "messages": [HumanMessage(state["message"])],
        "request_text": state["message"],
        "personal_facts": None,
        "request": None,
        "questions_asked": 0,
        "found_issue": None,
        "missing_bug_id": None,
        "created_issue": None,
        "search_results": None,
        "solved": None,
        "listed_bugs": None,
        "response": None,
    }


def load_memory(state: SupportChatState, runtime: Runtime) -> dict:
    """Read the user's profile and recent issues from the long-term store."""
    memory = user_memory(runtime)
    if memory is None:
        return {"user_profile": [], "past_issues": []}
    user_id = state.get("user_id", "")
    return {
        "user_profile": memory.get(user_id, PROFILE),
        "past_issues": memory.get(user_id, ISSUES)[-5:],
    }


def extract_personal_info(state: SupportChatState, runtime: Runtime) -> dict:
    """Pick out new personal information and save it to the long-term store."""
    info = personal_info_extractor.invoke(
        [
            {"role": "system", "content": PERSONAL_INFO_PROMPT},
            {
                "role": "user",
                "content": f"KNOWN FACTS:\n{_bullets(state.get('user_profile') or [])}\n\n"
                f"CUSTOMER MESSAGE:\n{state['message']}",
            },
        ]
    )
    facts = info.get("facts", [])
    if facts and (memory := user_memory(runtime)):
        for fact in facts:
            memory.save(state.get("user_id", ""), fact, PROFILE)
    # Keep the profile in state current for the reply later in this run.
    return {"personal_facts": facts, "user_profile": (state.get("user_profile") or []) + facts}


def analyze_request(
    state: SupportChatState,
) -> Command[Literal["ask_user", "list_bugs", "lookup_issue", "search_knowledge", "send_reply"]]:
    """Find the problem and/or bug ID; ask for them if neither is given."""
    request = request_analyzer.invoke(
        [
            {"role": "system", "content": ANALYZE_PROMPT},
            {"role": "user", "content": f"REQUEST:\n{state['request_text']}"},
        ]
    )
    request["bug_id"] = normalize_bug_id(request.get("bug_id", ""))
    update: dict = {"request": request}

    # A bug ID we already know is missing must not send us back to lookup_issue.
    bug_id = request["bug_id"] if request["bug_id"] != state.get("missing_bug_id") else ""

    if request.get("list_bugs"):
        goto = "list_bugs"
    elif bug_id:
        goto = "lookup_issue"
    elif request["description"]:
        goto = "search_knowledge"
    elif state.get("questions_asked", 0) >= MAX_QUESTIONS:
        update["response"] = NOTHING_TO_GO_ON
        goto = "send_reply"
    else:
        goto = "ask_user"
    return Command(update=update, goto=goto)


def ask_user(state: SupportChatState) -> Command[Literal["analyze_request"]]:
    """Ask for the problem or bug ID, then re-analyze with the answer."""
    missing = state.get("missing_bug_id")
    question = (
        f"I couldn't find issue {missing} in your issues. Please describe the problem so I can help."
        if missing
        else ASK_PROBLEM
    )
    answer, messages = ask(question)
    return Command(
        update={
            "messages": messages,
            "request_text": f"{state['request_text']}\n{answer}",
            "questions_asked": state.get("questions_asked", 0) + 1,
        },
        goto="analyze_request",
    )


def list_bugs(state: SupportChatState) -> Command[Literal["send_reply"]]:
    """Show the user's existing bug IDs using the list_user_bugs tool."""
    text = list_user_bugs.invoke({"user_id": state.get("user_id", "")})
    text += "\n\nGive me a bug ID to see its solution, or describe a new problem."
    return Command(update={"response": text, "listed_bugs": True}, goto="send_reply")


def lookup_issue(state: SupportChatState) -> Command[Literal["search_knowledge", "ask_user"]]:
    """Find the bug ID in Postgres (the user's own issues only)."""
    request = state["request"]
    issue = issue_tracker.get_issue(request["bug_id"], user_id=state.get("user_id", ""))
    if issue:
        issue = {**issue, "created_date": issue["created_date"].isoformat()}
        return Command(update={"found_issue": issue}, goto="search_knowledge")
    # Not found: carry on with the problem description, or ask for one.
    update = {"missing_bug_id": request["bug_id"]}
    return Command(update=update, goto="search_knowledge" if request["description"] else "ask_user")


def search_knowledge(state: SupportChatState) -> Command[Literal["draft_resolution"]]:
    """Search the Lightify FAQ knowledge base for the problem using the search_faq tool."""
    issue = state.get("found_issue")
    request = state.get("request") or {}
    query = "\n".join(
        part for part in (issue["issue_description"] if issue else "", request.get("description", "")) if part
    ) or state["request_text"]
    results = search_faq.invoke({"query": query, "k": 4})
    return Command(update={"search_results": results}, goto="draft_resolution")


def draft_resolution(state: SupportChatState) -> Command[Literal["send_reply", "offer_bug"]]:
    """Write the solution from the knowledge base, and report whether it actually has one."""
    issue = state.get("found_issue")
    request = state.get("request") or {}
    issue_text = (
        f"{issue['bug_id']} ({issue['issue_type']}, status {issue['status']}, created "
        f"{issue['created_date'][:10]}): {issue['issue_description']}"
        if issue
        else "(none)"
    )
    resolution = resolution_writer.invoke(
        [
            {"role": "system", "content": RESOLUTION_PROMPT},
            {
                "role": "user",
                "content": (
                    f"CUSTOMER PROFILE:\n{_bullets(state.get('user_profile') or [])}\n\n"
                    f"ISSUE:\n{issue_text}\n\n"
                    f"NOT FOUND: {state.get('missing_bug_id') or '(none)'}\n\n"
                    f"PROBLEM:\n{request.get('description') or state['request_text']}\n\n"
                    f"CONTEXT:\n" + "\n\n---\n\n".join(state.get("search_results") or ["(no context found)"])
                ),
            },
        ]
    )

    if resolution["solved"]:
        return Command(update={"solved": True, "response": resolution["reply"]}, goto="send_reply")
    if issue:
        # The bug is already logged; no duplicate. The team follows up on it.
        response = (
            f"I couldn't find a solution for {issue['bug_id']} in our knowledge base yet. "
            f"The issue is **{issue['status']}**, and our support team will follow up with you "
            f"by {next_day()}."
        )
        return Command(update={"solved": False, "response": response}, goto="send_reply")
    return Command(update={"solved": False}, goto="offer_bug")


def offer_bug(state: SupportChatState) -> Command[Literal["create_issue", "send_reply"]]:
    """No solution found: ask whether to create a bug for a next-day follow-up."""
    question = (
        "I couldn't find a solution for this in our knowledge base. Would you like me to "
        f"create a new bug so our support team can follow up with you by {next_day()}?"
    )
    answer, messages = ask(question)
    decision = decision_reader.invoke(
        [
            {"role": "system", "content": DECISION_PROMPT},
            {"role": "user", "content": f"QUESTION: {question}\nANSWER: {answer}"},
        ]
    )
    if decision["approved"]:
        return Command(update={"messages": messages}, goto="create_issue")
    return Command(
        update={
            "messages": messages,
            "response": "Okay, I haven't created a bug. Let me know if there's anything else I can help with.",
        },
        goto="send_reply",
    )


def create_issue(state: SupportChatState) -> Command[Literal["send_reply"]]:
    """Insert the new bug (status 'open') into Postgres and return its ID."""
    request = state["request"]
    issue = issue_tracker.create_issue(
        user_id=state.get("user_id", ""),
        issue_description=request["description"] or state["request_text"],
        issue_type=request["issue_type"],
    )
    response = (
        f"I've created a new bug for you.\n\n"
        f"- **Bug ID:** {issue['bug_id']}\n"
        f"- **Type:** {issue['issue_type']}\n"
        f"- **Status:** {issue['status']}\n"
        f"- **Created:** {issue['created_date']:%Y-%m-%d %H:%M}\n\n"
        f"Our support team will follow up with you by {next_day()}. "
        f"You can ask about it any time with the bug ID."
    )
    issue = {**issue, "created_date": issue["created_date"].isoformat()}
    return Command(update={"created_issue": issue, "response": response}, goto="send_reply")


def send_reply(state: SupportChatState) -> dict:
    """Add the reply to the conversation history (the caller displays it)."""
    issue = state.get("created_issue") or state.get("found_issue")
    if state.get("listed_bugs"):
        outcome = "listed bug IDs"
    elif state.get("created_issue"):
        outcome = "bug created"
    elif state.get("solved"):
        outcome = "solved from knowledge base"
    elif state.get("solved") is False:
        outcome = "no solution found"
    else:
        outcome = None
    reply = AIMessage(
        state["response"],
        response_metadata={
            "outcome": outcome,
            "bug_id": issue["bug_id"] if issue else None,
            "sources": [r.split("\n", 1)[0] for r in state.get("search_results") or []],
        },
    )
    return {"messages": [reply]}


def save_memory(state: SupportChatState, runtime: Runtime) -> dict:
    """Request finished: record the user ID and this issue in the long-term store."""
    memory = user_memory(runtime)
    if memory is None:
        return {}
    user_id = state.get("user_id", "")
    memory.register_user(user_id)
    request = state.get("request") or {}
    if issue := state.get("created_issue"):
        memory.save(user_id, f"Created {issue['bug_id']} ({issue['issue_type']}): {issue['issue_description']}", ISSUES)
    elif issue := state.get("found_issue"):
        memory.save(user_id, f"Asked about {issue['bug_id']}: {issue['issue_description']}", ISSUES)
    elif request.get("description") and not state.get("listed_bugs"):
        status = "solved" if state.get("solved") else "no solution found"
        memory.save(user_id, f"{request['description']} ({status})", ISSUES)
    return {}
