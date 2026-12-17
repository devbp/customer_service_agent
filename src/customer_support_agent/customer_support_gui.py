"""Simple chat GUI for the customer support agent.

The title shows SUPPORT_PRODUCT_NAME from .env when set (see branding.py).

- Message history: one checkpointer thread per session (session ID), read back from Postgres.
- Long-term memory: user ID, personal information and past issues, kept across sessions.
- "Clear history" deletes all of the user's sessions and long-term memory (tickets and
  settings are kept).
- Pages: Chat, and Settings, where the user lets the assistant delete their tickets (off by
  default; saved per user in the long-term store).

Login goes through the auth API (auth_api.py), which must be running:
    python -m uv run uvicorn customer_support_agent.auth_api:app --port 8000

Run with:
    python -m uv run streamlit run src/customer_support_agent/customer_support_gui.py
"""

from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import dict_row

from customer_support_agent.auth_client import log_out, require_login
from customer_support_agent.branding import APP_TITLE
from customer_support_agent.longtermmemory import SETTINGS_CATEGORY, LongTermMemory
from customer_support_agent.security import MAX_MESSAGE_CHARS
from customer_support_agent.status_colors import status_badge
from customer_support_agent.support_agent.agent import (
    confirm_resolution,
    approval_request,
    handle_message,
    interrupt_question,
    is_approval,
    session_config,
    workflow,
)
from customer_support_agent.support_agent.utils.nodes import AWAITING_CONFIRMATION, GREETING
from customer_support_agent.support_agent.utils.reply_styles import DEFAULT_REPLY_STYLE, REPLY_STYLE_SETTING, REPLY_STYLES
from customer_support_agent.support_agent.utils.tools import (
    DB_URI,
    DELETE_TICKETS_SETTING,
    ISSUES,
    MEMORY_NAMESPACE,
    PROFILE,
    issue_tracker,
)

st.set_page_config(page_title=APP_TITLE, page_icon=":material/support_agent:")

MAX_SESSIONS = 15
# create_bug / delete_bug args on the approval card
ARG_LABELS = {"title": "Title", "issue_description": "Description", "issue_type": "Type", "bug_id": "Ticket"}


# Streamlit reruns this script on every interaction, so open the Postgres
# connections once and reuse them.
@st.cache_resource
def get_memory() -> LongTermMemory:
    return LongTermMemory(namespace=MEMORY_NAMESPACE).__enter__()  # also creates the store tables


@st.cache_resource
def get_app():
    conn = Connection.connect(DB_URI, autocommit=True, prepare_threshold=0, row_factory=dict_row)
    checkpointer = PostgresSaver(conn)
    checkpointer.setup()
    # checkpointer: per-session history; store: per-user long-term memory, read inside the nodes.
    return workflow.compile(checkpointer=checkpointer, store=get_memory().store)


memory = get_memory()  # the sidebar still reads it directly to display profile and issues
app = get_app()


def new_session() -> None:
    st.session_state.session_id = f"session-{uuid4()}"
    st.session_state.go_to_chat = True


def open_session(session_id: str) -> None:
    st.session_state.session_id = session_id
    st.session_state.go_to_chat = True


def user_sessions(user_id: str) -> list[str]:
    """The user's session IDs in the checkpointer, most recently active first."""
    session_ids: list[str] = []
    for checkpoint in app.checkpointer.list(None, filter={"user_id": user_id}):
        session_id = checkpoint.config["configurable"]["thread_id"]
        if session_id not in session_ids:
            session_ids.append(session_id)
            if len(session_ids) == MAX_SESSIONS:
                break
    return session_ids


def clear_user_data(user_id: str) -> tuple[int, int]:
    """Delete all of the user's sessions (every checkpoint and pending write of each thread,
    including the issue agent's) and their long-term memory. Support tickets and settings are kept.
    Returns (sessions deleted, memory items deleted)."""
    thread_ids = {c.config["configurable"]["thread_id"] for c in app.checkpointer.list(None, filter={"user_id": user_id})}
    for thread_id in thread_ids:
        app.checkpointer.delete_thread(thread_id)
    return len(thread_ids), memory.clear(user_id, keep=(SETTINGS_CATEGORY,))


def clear_history(user_id: str) -> None:
    sessions, facts = clear_user_data(user_id)
    new_session()
    st.toast(f"Deleted {sessions} session(s) and {facts} saved memory item(s).", icon=":material/delete:")


def session_messages(session_id: str, user_id: str) -> list:
    return app.get_state(session_config(session_id, user_id)).values.get("messages", [])


def describe(message: AIMessage) -> str:
    """One-line summary of how the agent handled the message."""
    meta = message.response_metadata or {}
    if not meta.get("outcome"):
        return ""  # follow-up questions carry no metadata
    parts = [meta["outcome"]]
    if meta.get("bug_id"):
        parts.append(meta["bug_id"])
    if meta.get("sources"):
        parts.append("sources: " + ", ".join(meta["sources"]))
    return " · ".join(parts)


# --- Login through the auth API; the username is the user ID everywhere below ---
user_id = require_login(title=f":material/support_agent: {APP_TITLE}")
if st.session_state.get("user_id") != user_id:
    # First run after logging in: start a new session for this user.
    st.session_state.user_id = user_id
    new_session()

session_id = st.session_state.session_id
config = session_config(session_id, user_id)

# --- Sidebar: user, sessions, long-term memory ---
with st.sidebar:
    st.header("Customer")
    st.markdown(f"Signed in as **{user_id}**")
    st.button("Log out", icon=":material/logout:", width="stretch", on_click=log_out)
    st.button("New session", icon=":material/edit_square:", width="stretch", on_click=new_session)
    with st.popover("Clear history", icon=":material/delete_sweep:", width="stretch"):
        st.markdown(
            "Delete **all your chat sessions** and everything the agent remembers about you "
            "(personal information and issue history). Your support tickets and settings are kept."
        )
        st.caption("This can't be undone.")
        st.button(
            "Delete everything", icon=":material/delete_forever:", type="primary", width="stretch",
            key="confirm_clear", on_click=clear_history, args=(user_id,),
        )
    st.caption(f"Session ID: `{session_id}`")

    st.subheader("Sessions")
    with st.container(gap=None):
        sessions = user_sessions(user_id)
        for past_id in sessions:
            first = next((m for m in session_messages(past_id, user_id) if isinstance(m, HumanMessage)), None)
            label = first.text[:40] if first else "(empty session)"
            st.button(
                f"**{label}**" if past_id == session_id else label,
                type="tertiary",
                wrap=False,
                key=f"session_{past_id}",
                on_click=open_session,
                args=(past_id,),
            )
        if not sessions:
            st.caption("No saved sessions yet.")

    st.subheader("Personal information")
    profile = memory.get(user_id, PROFILE)
    st.markdown("\n".join(f"- {fact}" for fact in profile) or "_Nothing saved yet._")

    st.subheader("Tickets")
    tickets = issue_tracker.list_issues(user_id, limit=10)
    st.markdown(
        "\n".join(
            f"- **{t['bug_id']}** · {t['issue_type']} · {status_badge(t['status'])} · "
            f"{t['created_date']:%Y-%m-%d}  \n  {t['title']}"
            for t in tickets
        )
        or "_No issues yet. Ask the agent to create one._"
    )

    st.subheader("Issue history")
    issues = memory.get(user_id, ISSUES)
    st.markdown("\n".join(f"- {issue}" for issue in reversed(issues[-10:])) or "_No issues yet._")

# --- Pages ---


def confirm_buttons(msg) -> None:
    """Under a reply that marked a ticket resolved: let the customer close or reopen it.
    Shown only while the ticket still waits for their confirmation."""
    meta = getattr(msg, "response_metadata", None) or {}
    bug_id = meta.get("bug_id")
    if meta.get("outcome") != AWAITING_CONFIRMATION or not bug_id:
        return
    ticket = issue_tracker.get_issue(bug_id, username=user_id)
    if ticket is None or ticket["status"] != "resolved":
        return
    with st.container(border=True):
        st.markdown(f":material/help: **Did this fix your problem?** {bug_id} stays resolved until you confirm.")
        with st.container(horizontal=True):
            fixed = st.button(f"Yes, close {bug_id}", icon=":material/check:", type="primary", key=f"fixed_{bug_id}")
            not_fixed = st.button("No, it's still a problem", icon=":material/undo:", key=f"not_fixed_{bug_id}")
    if fixed or not_fixed:
        confirm_resolution(app, session_id, user_id, bug_id, fixed=fixed)
        st.rerun()


def chat_page() -> None:
    """This session's history, read from the checkpointer, and the chat input."""
    st.title(f":material/support_agent: {APP_TITLE}")

    # Every session opens by asking what the user wants (shown, not stored).
    with st.chat_message("assistant"):
        st.markdown(GREETING)

    snapshot = app.get_state(config)
    messages = snapshot.values.get("messages", [])
    for msg in messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(msg.text)
            if isinstance(msg, AIMessage) and (meta := describe(msg)):
                st.caption(meta)
            if msg is messages[-1] and not snapshot.interrupts:
                confirm_buttons(msg)

    # A question the agent is waiting on (the graph is paused); the next message answers it.
    decision = None
    if snapshot.interrupts:
        value = snapshot.interrupts[0].value
        with st.chat_message("assistant"):
            st.markdown(interrupt_question(value))
            # Human-in-the-loop: the issue agent's create_bug call is paused until approved.
            if is_approval(value):
                request = approval_request(value)
                with st.container(border=True):
                    st.markdown(f":material/approval: **Approval needed** · tool `{request['name']}`")
                    st.markdown(
                        "\n".join(f"- **{ARG_LABELS.get(k, k)}:** {v}" for k, v in request["args"].items())
                    )
                    with st.container(horizontal=True):
                        if st.button("Approve", icon=":material/check:", type="primary"):
                            decision = "approve"
                        if st.button("Reject", icon=":material/close:"):
                            decision = "reject"
                    st.caption("Or reply yes / no in the chat.")

    if decision:
        with st.chat_message("assistant"), st.spinner("Working on it..."):
            handle_message(app, session_id, user_id, decision.capitalize(), decision=decision)
        st.rerun()

    if message := st.chat_input("Type your message...", submit_mode="disable", max_chars=MAX_MESSAGE_CHARS):
        with st.chat_message("user"):
            st.markdown(message)
        with st.chat_message("assistant"), st.spinner("Working on it..."):
            handle_message(app, session_id, user_id, message)
        st.rerun()  # redraw from the checkpointer and refresh the sidebar


def save_reply_style() -> None:
    memory.set_setting(user_id, REPLY_STYLE_SETTING, st.session_state.setting_reply_style)


def settings_page() -> None:
    """The customer's own settings, saved in the long-term store."""
    st.title(":material/settings: Settings")
    with st.container(border=True):
        st.markdown("**Replies**")
        saved = memory.get_setting(user_id, REPLY_STYLE_SETTING, DEFAULT_REPLY_STYLE)
        style = st.segmented_control(
            "Reply style",
            list(REPLY_STYLES),
            default=saved if saved in REPLY_STYLES else DEFAULT_REPLY_STYLE,
            format_func=lambda name: REPLY_STYLES[name].label,
            required=True,
            key="setting_reply_style",
            on_change=save_reply_style,
        )
        st.caption(
            f"{REPLY_STYLES[style].description} Applies to the assistant's answers from your next "
            "message on. You can still ask for more detail or a shorter answer in the chat."
        )
    with st.container(border=True):
        st.markdown("**Support tickets**")
        st.toggle(
            "Let the assistant delete my tickets",
            value=bool(memory.get_setting(user_id, DELETE_TICKETS_SETTING, False)),
            key="setting_delete_tickets",
            on_change=lambda: memory.set_setting(
                user_id, DELETE_TICKETS_SETTING, st.session_state.setting_delete_tickets
            ),
        )
        st.caption(
            "When this is on, you can ask the assistant to delete a ticket, e.g. \"delete "
            "BUG-00012\". It asks you to confirm first, and a deleted ticket can't be restored. "
            "When it's off, the assistant can't delete tickets."
        )


CHAT = st.Page(
    chat_page, title="Chat", icon=":material/chat:", default=True,
    help="Ask the support assistant about a problem or one of your tickets.",
)
SETTINGS = st.Page(
    settings_page, title="Settings", icon=":material/settings:",
    help="Choose what the support assistant may do for your account, such as deleting tickets.",
)
page = st.navigation([CHAT, SETTINGS], position="top")
if st.session_state.pop("go_to_chat", False) and page.url_path != CHAT.url_path:
    st.switch_page(CHAT)  # a session was opened from the sidebar while on Settings
page.run()
