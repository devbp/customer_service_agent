"""Tools and shared resources for the support agent graph: the issue tracker (Supabase Postgres),
the FAQ knowledge base (Chroma) and long-term memory settings."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from customer_support_agent.chroma_knowledge_base import DEFAULT_PDF, ChromaFAQKnowledgeBase
from customer_support_agent.issue_tracker import IssueTracker

from .state import IssueType, SupportContext

load_dotenv()
# Set in .env, e.g. postgresql://postgres:<password>@localhost:5432/postgres?sslmode=disable
DB_URI = os.environ["DATABASE_URL"]

# Long-term memory: LongTermMemory namespace and categories.
MEMORY_NAMESPACE = "customer_support"
PROFILE = "profile"
ISSUES = "issues"
# Per-user setting (LongTermMemory.get_setting): may the agent delete the user's tickets?
DELETE_TICKETS_SETTING = "delete_tickets"

# Issues live in the support_issues table in Supabase Postgres (SUPABASE_DB_URL);
# checkpoints and long-term memory stay in the local DATABASE_URL.
issue_tracker = IssueTracker()
issue_tracker.setup()

# FAQ vectors in ./chroma_db. The model loads on first use.
faq_kb = ChromaFAQKnowledgeBase()
faq_kb.ensure_built()  # embeds only sources the collection is missing


# --- Issue agent tools (the user ID comes from the run context, not from the model) ---


@tool
def list_user_bugs(runtime: ToolRuntime[SupportContext], status: str = "") -> str:
    """List the customer's bugs in the support_issues table, newest first.

    Args:
        status: Optional filter: open, in_progress, resolved or closed. Empty for all.
    """
    issues = issue_tracker.list_issues(runtime.context.user_id, status=status or None)
    if not issues:
        return "You don't have any bugs on record yet."
    lines = [
        f"- **{i['bug_id']}** · {i['issue_type']} · {i['status']} · "
        f"{i['created_date']:%Y-%m-%d} · {i['title']}"
        for i in issues
    ]
    return f"You have {len(issues)} bug(s) on record:\n\n" + "\n".join(lines)


@tool(response_format="content_and_artifact")
def create_bug(
    runtime: ToolRuntime[SupportContext], title: str, issue_description: str, issue_type: IssueType
) -> tuple[str, dict]:
    """Create a new bug (status open) for the customer in the support_issues table.
    The customer must approve this before it runs.

    Args:
        title: A short title for the problem, at most 10 words, e.g. "App crashes when opening settings".
        issue_description: The customer's problem, in their words.
        issue_type: question, bug, billing, feature or complex.
    """
    # runtime.context.user_id is the logged-in username; the tracker stores its app_users ID.
    issue = issue_tracker.create_issue(runtime.context.user_id, title, issue_description, issue_type)
    issue = {**issue, "created_date": issue["created_date"].isoformat()}
    return f"Created {issue['bug_id']} (status {issue['status']}).", issue


@tool(response_format="content_and_artifact")
def delete_bug(runtime: ToolRuntime[SupportContext], bug_id: str) -> tuple[str, dict | None]:
    """Delete one of the customer's own bugs from the support_issues table, for good.
    Only when the customer asks to delete it; they must approve this before it runs.

    Args:
        bug_id: The bug's ID, e.g. "BUG-00012".
    """
    # Checked here as well: the tool is hidden from the model unless deletion is turned on,
    # but this holds even if the model calls it anyway.
    if not runtime.context.can_delete:
        return "Deleting tickets is turned off for this customer.", None
    issue = issue_tracker.delete_issue(bug_id.strip().upper(), runtime.context.user_id)
    if issue is None:
        return f"You don't have a ticket {bug_id}, so nothing was deleted.", None
    return f"Deleted {issue['bug_id']}.", issue


@tool
def search_faq(query: str, k: int = 4) -> list[str]:
    """Search the FAQ knowledge base; returns passages labelled with their source.

    Args:
        query: What to look for, e.g. the customer's problem.
        k: Number of passages to return.
    """
    docs = faq_kb.search(query, k=k)
    return [f"[{_source_label(doc.metadata)}]\n{doc.page_content}" for doc in docs]


def _source_label(meta: dict) -> str:
    """'FAQ page 9' for the built-in FAQ, the page URL for websites, else the file name
    (plus page for PDFs)."""
    if meta.get("kind") == "website":
        return str(meta.get("url") or meta.get("source", "website"))
    name = Path(str(meta.get("source", ""))).name
    page = f"page {meta['page'] + 1}" if "page" in meta else ""
    if name in ("", DEFAULT_PDF.name):
        return f"FAQ {page}".strip()
    return f"{name} {page}".strip()
