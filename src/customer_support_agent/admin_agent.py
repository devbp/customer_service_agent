"""Admin assistant: a chat agent that answers questions about the support tickets.

Ask in plain language: "show the oldest open ticket", "closed tickets from last week",
"list all users", "how many tickets per type?", "which user has the most open tickets?".
The agent picks a read-only tool, and the admin app shows the tool's result as a table
next to the agent's answer.

It only reads. Ticket statuses are changed in the admin app's Issues table.

    agent = build_admin_agent(IssueTracker())
    answer, tables = ask(agent, "show only the oldest ticket", thread_id="admin-session-1")
"""

from datetime import date, datetime
from typing import Literal

import pandas as pd
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from customer_support_agent.issue_tracker import IssueStatus, IssueTracker, IssueType
from customer_support_agent.models.chat import fallback_middleware, make_chat_model
from customer_support_agent.security import UNTRUSTED_TEXT_RULE, strip_images

MAX_ROWS_FOR_MODEL = 40  # rows the model reads; the admin sees the full table

ADMIN_AGENT_PROMPT = f"""You are an assistant for the support team's admin. You answer questions
about support tickets (issues) and app users by calling your tools.

- Always call a tool for data; never invent tickets, users or numbers.
- find_tickets filters and sorts tickets. "Oldest" = sort oldest first; "latest/newest" =
  newest first; "only the oldest/latest ticket" = limit 1. Dates are YYYY-MM-DD; work out
  relative dates ("last week", "this month") from TODAY.
- ticket_stats counts tickets grouped by status, type, user or date.
- list_users lists app users with their ticket counts.
- The admin sees each tool's result as a table, so don't repeat whole tables: answer in one
  to three sentences, pointing out what matters (counts, the ticket asked for, patterns).
- You can only read. If asked to change a ticket, say that statuses are changed in the
  Issues table.
{UNTRUSTED_TEXT_RULE}"""


def _table(rows: list[dict], title: str) -> dict:
    """A tool artifact: what the admin app shows as a table."""
    return {"title": title, "rows": rows}


def _as_text(df: pd.DataFrame) -> str:
    """The first rows as CSV, for the model to read."""
    shown = df.head(MAX_ROWS_FOR_MODEL)
    text = shown.to_csv(index=False).strip()
    if len(df) > len(shown):
        text += f"\n... and {len(df) - len(shown)} more rows (shown to the admin)."
    return text


def _issues_frame(tracker: IssueTracker) -> pd.DataFrame:
    columns = ["bug_id", "title", "username", "user_id", "issue_type", "status", "created_date", "issue_description"]
    df = pd.DataFrame(tracker.list_all_issues(), columns=columns)
    df["created_date"] = pd.to_datetime(df["created_date"], utc=True).dt.tz_convert(None)
    return df


def _parse_day(value: str) -> pd.Timestamp | None:
    return pd.Timestamp(value) if value.strip() else None


def build_tools(tracker: IssueTracker) -> list:
    """The agent's read-only tools, reading from this tracker."""

    @tool(response_format="content_and_artifact")
    def find_tickets(
        status: list[IssueStatus] | None = None,
        issue_type: list[IssueType] | None = None,
        usernames: list[str] | None = None,
        text: str = "",
        created_from: str = "",
        created_to: str = "",
        sort: Literal["newest", "oldest"] = "newest",
        limit: int = 0,
    ) -> tuple[str, dict]:
        """Find support tickets. Every filter is optional; with none, all tickets are returned.

        Args:
            status: Only these statuses (open, in_progress, resolved, closed).
            issue_type: Only these types (question, bug, billing, feature, complex).
            usernames: Only tickets of these usernames.
            text: Words that must appear in the title or description.
            created_from: Created on or after this day, YYYY-MM-DD.
            created_to: Created on or before this day, YYYY-MM-DD.
            sort: newest first or oldest first, by creation time.
            limit: At most this many tickets (0 = all), e.g. 1 for "the oldest ticket".
        """
        df = _issues_frame(tracker)
        if status:
            df = df[df["status"].isin(status)]
        if issue_type:
            df = df[df["issue_type"].isin(issue_type)]
        if usernames:
            wanted = {u.lower() for u in usernames}
            df = df[df["username"].str.lower().isin(wanted)]
        if text.strip():
            haystack = df["title"] + "\n" + df["issue_description"]
            df = df[haystack.str.contains(text.strip(), case=False, regex=False)]
        if (start := _parse_day(created_from)) is not None:
            df = df[df["created_date"] >= start]
        if (end := _parse_day(created_to)) is not None:
            df = df[df["created_date"] < end + pd.Timedelta(days=1)]  # the whole end day
        df = df.sort_values("created_date", ascending=(sort == "oldest"))
        if limit > 0:
            df = df.head(limit)

        filters = [
            f"status {', '.join(status)}" if status else "",
            f"type {', '.join(issue_type)}" if issue_type else "",
            f"users {', '.join(usernames)}" if usernames else "",
            f'text "{text.strip()}"' if text.strip() else "",
            f"from {created_from}" if created_from.strip() else "",
            f"to {created_to}" if created_to.strip() else "",
        ]
        title = f"Tickets ({len(df)}, {sort} first" + "".join(f"; {f}" for f in filters if f) + ")"
        if df.empty:
            return "No tickets match.", _table([], title)
        rows = df.assign(created_date=df["created_date"].dt.strftime("%Y-%m-%d %H:%M")).to_dict("records")
        model_view = df[["bug_id", "title", "username", "issue_type", "status", "created_date"]]
        return f"{len(df)} ticket(s):\n{_as_text(model_view)}", _table(rows, title)

    @tool(response_format="content_and_artifact")
    def ticket_stats(
        group_by: Literal["status", "issue_type", "user", "day", "week", "month"],
        status: list[IssueStatus] | None = None,
    ) -> tuple[str, dict]:
        """Count tickets per group.

        Args:
            group_by: status, issue_type, user, or creation day / week / month.
            status: Count only tickets with these statuses (optional).
        """
        df = _issues_frame(tracker)
        if status:
            df = df[df["status"].isin(status)]
        if group_by in ("day", "week", "month"):
            period = {"day": "D", "week": "W", "month": "M"}[group_by]
            key = df["created_date"].dt.to_period(period).astype(str)
        else:
            key = df["username" if group_by == "user" else group_by]
        counts = key.value_counts().rename_axis(group_by).reset_index(name="tickets")
        if group_by in ("day", "week", "month"):
            counts = counts.sort_values(group_by)
        title = f"Tickets per {group_by}" + (f" (status {', '.join(status)})" if status else "")
        return f"{len(df)} ticket(s) in total.\n{_as_text(counts)}", _table(counts.to_dict("records"), title)

    @tool(response_format="content_and_artifact")
    def list_users(
        role: Literal["any", "customer", "admin"] = "any",
        only_with_tickets: bool = False,
        sort: Literal["account_created", "most_tickets", "most_open"] = "account_created",
    ) -> tuple[str, dict]:
        """List app users with their ticket counts (tickets, open, in_progress, resolved_or_closed).

        Args:
            role: Only customers, only admins, or any.
            only_with_tickets: Only users who have at least one ticket.
            sort: By account creation, most tickets, or most open tickets.
        """
        df = pd.DataFrame(
            tracker.list_users(),
            columns=["user_id", "username", "role", "created_at", "tickets", "open", "in_progress", "resolved_or_closed"],
        )
        if role != "any":
            df = df[df["role"] == role]
        if only_with_tickets:
            df = df[df["tickets"] > 0]
        if sort == "most_tickets":
            df = df.sort_values("tickets", ascending=False, kind="stable")
        elif sort == "most_open":
            df = df.sort_values("open", ascending=False, kind="stable")
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True).dt.strftime("%Y-%m-%d")
        title = f"Users ({len(df)})"
        return f"{len(df)} user(s):\n{_as_text(df)}", _table(df.to_dict("records"), title)

    return [find_tickets, ticket_stats, list_users]


def build_admin_agent(tracker: IssueTracker):
    """The admin assistant. Conversations are kept in memory per thread_id (one per admin
    session), so follow-ups like "now only the closed ones" work."""
    return create_agent(
        model=make_chat_model(),
        tools=build_tools(tracker),
        system_prompt=ADMIN_AGENT_PROMPT,
        checkpointer=InMemorySaver(),
        # A question needs a few tool calls at most; more means it is looping.
        middleware=[ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"), *fallback_middleware()],
    )


def ask(agent, question: str, thread_id: str) -> tuple[str, list[dict]]:
    """Send the admin's question. Returns the answer and the tables the tools produced for it."""
    config = {"configurable": {"thread_id": thread_id}}
    before = len(agent.get_state(config).values.get("messages", []))
    result = agent.invoke(
        {"messages": [{"role": "user", "content": f"TODAY: {date.today():%Y-%m-%d} ({datetime.now():%A})\n\n{question}"}]},
        config,
    )
    new = result["messages"][before:]
    tables = [m.artifact for m in new if isinstance(m, ToolMessage) and m.artifact]
    # Ticket text comes from customers: don't let it load images in the admin's browser.
    return strip_images(result["messages"][-1].text), tables
