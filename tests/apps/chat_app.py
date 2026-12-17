"""Runs the chat app with tickets in memory (fake_tickets.py). Set PYTEST_PAGE=Settings to
open the Settings page instead of Chat."""

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import fake_tickets  # noqa: E402

from customer_support_agent.support_agent.utils import tools  # noqa: E402

tools.issue_tracker.get_issue = fake_tickets.get_issue
tools.issue_tracker.update_status = fake_tickets.update_status
tools.issue_tracker.list_issues = fake_tickets.list_issues

if os.environ.get("PYTEST_PAGE") == "Settings":
    _page = st.Page
    st.Page = lambda page, **kwargs: _page(page, **{**kwargs, "default": kwargs.get("title") == "Settings"})

app_file = Path(__file__).parents[2] / "src" / "customer_support_agent" / "customer_support_gui.py"
exec(compile(app_file.read_text(encoding="utf-8"), str(app_file), "exec"))
