"""The Streamlit apps on the real databases (run with --integration; the auth API is not
needed: the tests sign in through session state).

Reads: tickets and session costs in Supabase (admin app), chat history and memory in DATABASE_URL.
Writes, then removes: one chat thread and one setting for the user "pytest-app-user".
Tickets shown in the chat app are in memory (tests/apps/fake_tickets.py)."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.integration

APPS = Path(__file__).parent / "apps"
USER = "pytest-app-user"
SESSION = "session-pytest-app"


def signed_in(script: str, role: str) -> AppTest:
    app = AppTest.from_file(str(APPS / script), default_timeout=120)
    app.session_state.auth_username = USER if role == "customer" else "pytest-admin"
    app.session_state.auth_role = role
    if role == "customer":  # already signed in: don't start a new session or jump to Chat
        app.session_state.user_id = USER
        app.session_state.session_id = SESSION
    return app


@pytest.fixture
def memory():
    from customer_support_agent.longtermmemory import LongTermMemory
    from customer_support_agent.support_agent.utils.tools import MEMORY_NAMESPACE

    with LongTermMemory(namespace=MEMORY_NAMESPACE) as m:
        yield m
        m.clear(USER)


@pytest.fixture
def thread():
    """A chat thread in the real checkpointer that ends with a reply awaiting confirmation."""
    import sys

    sys.path.insert(0, str(APPS))
    import fake_tickets
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.postgres import PostgresSaver

    from customer_support_agent.support_agent.agent import session_config, workflow
    from customer_support_agent.support_agent.utils.nodes import AWAITING_CONFIRMATION
    from customer_support_agent.support_agent.utils.tools import DB_URI

    fake_tickets.reset()
    with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
        app = workflow.compile(checkpointer=checkpointer)
        reply = AIMessage(
            "Print the return label. I've marked **BUG-90009** as resolved.",
            response_metadata={"outcome": AWAITING_CONFIRMATION, "bug_id": "BUG-90009", "sources": ["FAQ page 1"]},
        )
        app.update_state(session_config(SESSION, USER), {"messages": [HumanMessage("BUG-90009"), reply]}, as_node="save_memory")
        try:
            yield app, fake_tickets
        finally:
            checkpointer.delete_thread(SESSION)


def test_admin_app_loads_and_colors_tickets():
    app = signed_in("admin_app.py", "admin")
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    table = app.dataframe[0]
    statuses = set(table.value["status"])
    styles = table.proto.arrow_data.styler.styles
    if "closed" in statuses:
        assert "33, 195, 84" in styles  # green
    if statuses - {"closed"}:
        assert "255, 75, 75" in styles  # red


def test_admin_costs_view_shows_sessions_per_user():
    """Reads the real session_costs table; writes nothing."""
    app = signed_in("admin_app.py", "admin")
    app.session_state.admin_view = ":material/payments: Costs"
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    if app.info:  # no costs recorded yet
        return
    labels = [m.label for m in app.metric]
    assert labels == ["Total cost", "Chat and search", "Sessions", "Users"]
    per_user, per_session = app.dataframe[0].value, app.dataframe[1].value
    assert per_user["sessions"].sum() == len(per_session) == int(app.metric[2].value)
    assert abs(per_user["total_usd"].sum() - per_session["total_usd"].sum()) < 1e-9


def test_confirm_buttons_close_the_ticket(thread):
    graph, tickets = thread
    app = signed_in("chat_app.py", "customer")
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    labels = [b.label for b in app.button]
    assert "Yes, close BUG-90009" in labels and "No, it's still a problem" in labels
    next(b for b in app.button if b.label == "Yes, close BUG-90009").click().run()
    assert tickets.db["BUG-90009"]["status"] == "closed"
    assert "Yes, close BUG-90009" not in [b.label for b in app.button]


def test_settings_toggle_saves_the_setting(memory, monkeypatch):
    from customer_support_agent.support_agent.utils.tools import DELETE_TICKETS_SETTING

    monkeypatch.setenv("PYTEST_PAGE", "Settings")
    app = signed_in("chat_app.py", "customer")
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    (toggle,) = app.toggle
    assert toggle.label == "Let the assistant delete my tickets" and toggle.value is False
    toggle.set_value(True).run()
    assert memory.get_setting(USER, DELETE_TICKETS_SETTING) is True
    app.toggle[0].set_value(False).run()
    assert memory.get_setting(USER, DELETE_TICKETS_SETTING) is False


def test_reply_style_setting_is_saved(memory, monkeypatch):
    from customer_support_agent.support_agent.utils.reply_styles import REPLY_STYLE_SETTING

    monkeypatch.setenv("PYTEST_PAGE", "Settings")
    app = signed_in("chat_app.py", "customer")
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    style = app.button_group(key="setting_reply_style")
    assert style.value == "friendly"  # the default before anything is saved
    style.set_value("formal").run()
    assert memory.get_setting(USER, REPLY_STYLE_SETTING) == "formal"
    assert "Polite and professional" in app.caption[0].value
