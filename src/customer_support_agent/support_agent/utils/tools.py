"""Tools and shared resources for the support agent graph: the issue tracker (Supabase Postgres),
the FAQ knowledge base (Chroma) and long-term memory settings."""

import os

from dotenv import load_dotenv
from langchain_core.tools import tool

from customer_support_agent.chroma_knowledge_base import ChromaFAQKnowledgeBase
from customer_support_agent.issue_tracker import IssueTracker

load_dotenv()
# Set in .env, e.g. postgresql://postgres:<password>@localhost:5432/postgres?sslmode=disable
DB_URI = os.environ["DATABASE_URL"]

# Long-term memory: LongTermMemory namespace and categories.
MEMORY_NAMESPACE = "customer_support"
PROFILE = "profile"
ISSUES = "issues"

# Issues live in the support_issues table in Supabase Postgres (SUPABASE_DB_URL);
# checkpoints and long-term memory stay in the local DATABASE_URL.
issue_tracker = IssueTracker()
issue_tracker.setup()

# Lightify FAQ vectors in ./chroma_db. The model loads on first use.
faq_kb = ChromaFAQKnowledgeBase()
faq_kb.ensure_built()  # embeds the PDF only if the collection is empty


@tool
def list_user_bugs(user_id: str, status: str = "") -> str:
    """List the bug IDs a user has in the support_issues table, newest first.

    Args:
        user_id: The customer's user ID.
        status: Optional filter: open, in_progress, resolved or closed. Empty for all.
    """
    issues = issue_tracker.list_issues(user_id, status=status or None)
    if not issues:
        return "You don't have any bugs on record yet."
    lines = [
        f"- **{i['bug_id']}** · {i['issue_type']} · {i['status']} · "
        f"{i['created_date']:%Y-%m-%d} · {i['issue_description'].splitlines()[0]}"
        for i in issues
    ]
    return f"You have {len(issues)} bug(s) on record:\n\n" + "\n".join(lines)


@tool
def search_faq(query: str, k: int = 4) -> list[str]:
    """Search the LIGHTIFY FAQ knowledge base; returns passages labelled with their page.

    Args:
        query: What to look for, e.g. the customer's problem.
        k: Number of passages to return.
    """
    docs = faq_kb.search(query, k=k)
    return [f"[FAQ page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}" for doc in docs]
