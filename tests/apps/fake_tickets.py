"""Tickets in memory for the Streamlit app tests: the real Supabase table is not touched."""

from datetime import datetime, timezone

USER = "pytest-app-user"
db = {}


def reset():
    db.clear()
    db["BUG-90009"] = dict(
        bug_id="BUG-90009", title="Return items", issue_description="How do I return my items?",
        issue_type="question", status="resolved", created_date=datetime.now(timezone.utc),
        username=USER, user_id="USR-pytest",
    )


def get_issue(bug_id, username=None):
    issue = db.get(bug_id)
    return dict(issue) if issue and (username is None or issue["username"] == username) else None


def update_status(bug_id, status):
    db[bug_id]["status"] = status
    return dict(db[bug_id])


def list_issues(username, status=None, limit=50):
    return [dict(i) for i in db.values() if i["username"] == username]
