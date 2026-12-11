import os

from dotenv import load_dotenv
from typing_extensions import TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.postgres import PostgresSaver
from typing import Literal

from langgraph.types import Command, interrupt

from langgraph.types import RetryPolicy

from langchain.chat_models import init_chat_model

from customer_support_agent.chroma_knowledge_base import ChromaFAQKnowledgeBase
from customer_support_agent.email_classifier import EmailClassification, EmailClassifier


class EmailAgentState(TypedDict):
    email_content: str
    sender_email: str
    email_id: str
    classification: EmailClassification | None
    search_results: list[str] | None  # Docs or ticket context
    draft_response: str | None


load_dotenv()
# Set in .env, e.g. postgresql://postgres:<password>@localhost:5432/postgres?sslmode=disable
DB_URI = os.environ["DATABASE_URL"]

email_classifier = EmailClassifier()

# Lightify FAQ vectors in ./chroma_db. Build once if the collection is empty.
faq_kb = ChromaFAQKnowledgeBase()
faq_kb.ensure_built()  # embeds the PDF only if the collection is empty

reply_model = init_chat_model("openrouter:openai/gpt-6-luna")

REPLY_PROMPT = """You are a customer support agent for OSRAM LIGHTIFY smart lighting.
Write a reply email to the customer.

Rules:
- Base factual statements ONLY on the CONTEXT below. Do not invent steps, products or policies.
- If the context doesn't answer the question, say so honestly and tell the customer a
  support specialist will follow up.
- Be concise and friendly. Use numbered steps for procedures.
- Write only the email body (no subject line). Sign off as "LIGHTIFY Support"."""


def read_email(state: EmailAgentState) -> dict:
    """Parse and normalize the incoming email.

    Clears per-email results so nothing from an earlier run on this thread leaks in
    (e.g. old FAQ passages being used as context for a billing email).
    """
    return {"classification": None, "search_results": None, "draft_response": None}


def classify_intent(
    state: EmailAgentState,
) -> Command[Literal["search_documentation", "bug_tracking", "draft_response"]]:
    """Classify intent and urgency, then route to gather context or draft."""
    classification = email_classifier.classify(
        state["email_content"], state.get("sender_email", "")
    )

    if classification["intent"] in ("question", "feature"):
        goto = "search_documentation"
    elif classification["intent"] == "bug":
        goto = "bug_tracking"
    else:
        goto = "draft_response"

    return Command(update={"classification": classification}, goto=goto)


def search_documentation(
    state: EmailAgentState,
) -> Command[Literal["draft_response"]]:
    """Search the Lightify FAQ knowledge base (Chroma) for passages relevant to the email."""
    classification = state.get("classification") or {}
    # Search with the email itself plus the classifier's topic for a sharper query.
    query = f"{classification.get('topic', '')}\n{state['email_content']}".strip()
    docs = faq_kb.search(query, k=4)
    faq_results = [
        f"[FAQ page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}" for doc in docs
    ]
    # Keep anything gathered earlier in this run (e.g. the bug ticket from bug_tracking).
    results = (state.get("search_results") or []) + faq_results
    return Command(update={"search_results": results}, goto="draft_response")


def bug_tracking(state: EmailAgentState) -> Command[Literal["search_documentation"]]:
    """Create or update a bug tracking ticket, then look up troubleshooting steps in the FAQ."""
    ticket_id = "BUG-12345"
    return Command(
        update={"search_results": [f"[Bug ticket]\n{ticket_id} created for this issue."]},
        goto="search_documentation",
    )


def draft_response(
    state: EmailAgentState,
) -> Command[Literal["human_review", "send_reply"]]:
    """Draft a reply grounded in the retrieved FAQ context, then route to review or send."""
    classification = state.get("classification") or {}
    context = state.get("search_results") or []
    context_text = "\n\n---\n\n".join(context) if context else "(no context found)"

    reply = reply_model.invoke(
        [
            {"role": "system", "content": REPLY_PROMPT},
            {
                "role": "user",
                "content": (
                    f"CUSTOMER EMAIL (from {state.get('sender_email', '')}):\n"
                    f"{state['email_content']}\n\n"
                    f"CLASSIFICATION: {classification}\n\n"
                    f"CONTEXT:\n{context_text}"
                ),
            },
        ]
    )
    draft = reply.text

    needs_review = (
        classification.get("intent") in ("billing", "complex")
        or classification.get("urgency") in ("high", "critical")
    )
    goto = "human_review" if needs_review else "send_reply"
    return Command(update={"draft_response": draft}, goto=goto)


def human_review(
    state: EmailAgentState,
) -> Command[Literal["send_reply", "__end__"]]:  # "__end__" is the value of END
    """Pause for human review, then send or end."""
    classification = state.get("classification") or {}

    # Nodes re-run from the start on resume. Keep work before interrupt() idempotent.
    human_decision = interrupt(
        {
            "email_id": state.get("email_id", ""),
            "original_email": state.get("email_content", ""),
            "draft_response": state.get("draft_response", ""),
            "urgency": classification.get("urgency"),
            "intent": classification.get("intent"),
            "action": "Please review and approve/edit this response",
        }
    )

    if human_decision.get("approved"):
        return Command(
            update={
                "draft_response": human_decision.get(
                    "edited_response", state.get("draft_response", "")
                )
            },
            goto="send_reply",
        )
    # Rejection: human handles the email outside the graph
    return Command(update={}, goto=END)


def send_reply(state: EmailAgentState) -> dict:
    """Send the email response."""
    return {}




workflow = StateGraph(EmailAgentState)

workflow.add_node("read_email", read_email)
workflow.add_node("classify_intent", classify_intent)
workflow.add_node(
    "search_documentation",
    search_documentation,
    retry_policy=RetryPolicy(max_attempts=3),
)
workflow.add_node(
    "bug_tracking",
    bug_tracking,
    retry_policy=RetryPolicy(max_attempts=3),
)
workflow.add_node("draft_response", draft_response)
workflow.add_node("human_review", human_review)
workflow.add_node("send_reply", send_reply)

workflow.add_edge(START, "read_email")
workflow.add_edge("read_email", "classify_intent")
workflow.add_edge("send_reply", END)

def process_email(app, email_id: str, sender_email: str, email_content: str) -> dict:
    """Run one incoming email on its own thread (thread_id = email_id).

    Each email gets its own checkpointed state, and a paused review can be
    resumed later by its email_id.
    """
    return app.invoke(
        {"email_content": email_content, "sender_email": sender_email, "email_id": email_id},
        {"configurable": {"thread_id": email_id}},
    )


def print_result(email_id: str, result: dict) -> None:
    print(f"\n=== {email_id} ===")
    print("Classification:", result.get("classification"))
    print("Sources:", [r.split("\n", 1)[0] for r in result.get("search_results") or []])
    if "__interrupt__" in result:
        # Billing/complex/high-urgency drafts pause in human_review.
        print("Paused for human review. Draft:\n" + result["__interrupt__"][0].value["draft_response"])
    else:
        print("Draft reply:\n" + result["draft_response"])


# from_conn_string() returns a context manager, not the saver itself:
# `with ... as checkpointer` opens the DB connection and gives you the saver.
# Everything that uses it must stay inside this block.
with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()  # create the checkpoint tables if missing
    app = workflow.compile(checkpointer=checkpointer)

    incoming_emails = [
        ("email_301", "alice@example.com",
         "Hi, my LIGHTIFY gateway stopped responding. How do I reset it?"),
        ("email_302", "bob@example.com",
         "Bug: my lights keep disconnecting from the app and show as unreachable."),
    ]
    for email_id, sender, content in incoming_emails:
        print_result(email_id, process_email(app, email_id, sender, content))

    # To resume a paused email later, reuse its email_id as the thread_id:
    # app.invoke(Command(resume={"approved": True}), {"configurable": {"thread_id": "email_302"}})

