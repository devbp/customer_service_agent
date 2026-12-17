"""Stand-ins shared by the tests and the evaluation (evals/run_eval.py)."""

from datetime import datetime, timezone


class FakeTracker:
    """The IssueTracker methods the agent uses, on a dict. Tickets belong to a username."""

    def __init__(self):
        self.db: dict[str, dict] = {}
        self.next_id = 90001

    def add(self, user: str, title: str, description: str = "", status: str = "open", issue_type: str = "question") -> str:
        bug_id = f"BUG-{self.next_id:05d}"
        self.next_id += 1
        self.db[bug_id] = dict(
            bug_id=bug_id, title=title, issue_description=description or title, issue_type=issue_type,
            status=status, created_date=datetime.now(timezone.utc), username=user, user_id=f"USR-{user}",
        )
        return bug_id

    def get_issue(self, bug_id, username=None):
        issue = self.db.get(bug_id)
        return dict(issue) if issue and (username is None or issue["username"] == username) else None

    def list_issues(self, username, status=None, limit=50):
        return [dict(i) for i in self.db.values() if i["username"] == username and (not status or i["status"] == status)]

    def list_all_issues(self, limit=5000):
        return [dict(i) for i in self.db.values()]

    def create_issue(self, username, title, issue_description, issue_type):
        return self.get_issue(self.add(username, title, issue_description, "open", issue_type))

    def update_status(self, bug_id, status):
        if bug_id not in self.db:
            return None
        self.db[bug_id]["status"] = status
        return dict(self.db[bug_id])

    def delete_issue(self, bug_id, username):
        return self.db.pop(bug_id) if self.get_issue(bug_id, username) else None


class FakeCostStore:
    """The chat columns of the session_costs table in memory: one row per session."""

    def __init__(self):
        self.rows: dict[str, dict] = {}

    def add(self, username, session_id, tracker):
        row = self.rows.setdefault(
            session_id, {"username": username, "answers": 0, "tokens": 0, "agent_usd": 0, "search_usd": 0}
        )
        if row["username"] != username:
            return  # someone else's session: not added (as in SQL)
        row["answers"] += 1
        for field in ("tokens", "agent_usd", "search_usd"):
            row[field] += getattr(tracker, field)
