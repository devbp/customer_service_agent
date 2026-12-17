"""Runs the admin app with ticket status changes blocked: it reads the real tickets only."""

from pathlib import Path

from customer_support_agent.issue_tracker import IssueTracker


def _blocked(*args, **kwargs):
    raise RuntimeError("the admin app test must not change tickets")


IssueTracker.update_status = _blocked

app_file = Path(__file__).parents[2] / "src" / "customer_support_agent" / "admin_gui.py"
exec(compile(app_file.read_text(encoding="utf-8"), str(app_file), "exec"))
