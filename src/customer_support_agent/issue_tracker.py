"""Support issues (tickets) stored in the `support_issues` table in Supabase Postgres."""

import os
from typing import Literal

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv()

IssueType = Literal["question", "bug", "billing", "feature", "complex"]
IssueStatus = Literal["open", "in_progress", "resolved", "closed"]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS support_issues (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bug_id            text GENERATED ALWAYS AS ('BUG-' || lpad(id::text, 5, '0')) STORED UNIQUE,
    user_id           text NOT NULL,
    issue_description text NOT NULL,
    issue_type        text NOT NULL
        CHECK (issue_type IN ('question', 'bug', 'billing', 'feature', 'complex')),
    status            text NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'in_progress', 'resolved', 'closed')),
    created_date      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS support_issues_user_created_idx
    ON support_issues (user_id, created_date DESC);
-- Supabase exposes the public schema through its Data API. Only this backend
-- (connecting as the table owner) may touch tickets: RLS on with no policies,
-- and no grants for the API roles.
ALTER TABLE support_issues ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON support_issues FROM anon, authenticated;
"""

COLUMNS = "bug_id, user_id, issue_description, issue_type, status, created_date"


class IssueTracker:
    """Create and look up support issues in the `support_issues` table.

    Each call opens a short-lived connection, so it is safe to use from graph nodes
    and Streamlit reruns without managing connection lifetimes.

        tracker = IssueTracker()
        tracker.setup()
        issue = tracker.create_issue("user-1", "Lights disconnect every evening", "bug")
        issue["bug_id"]  # -> "BUG-00001", status "open"
    """

    def __init__(self, db_uri: str | None = None):
        # The tickets live in Supabase Postgres (connection string from the Supabase
        # dashboard: Connect > Session pooler).
        self.db_uri = db_uri or os.environ.get("SUPABASE_DB_URL", "")
        if not self.db_uri:
            raise RuntimeError("Set SUPABASE_DB_URL in .env to the Supabase Postgres connection string.")

    def _connect(self) -> psycopg.Connection:
        # prepare_threshold=None: Supabase's pooler (transaction mode) cannot use prepared statements.
        return psycopg.connect(self.db_uri, autocommit=True, row_factory=dict_row, prepare_threshold=None)

    def setup(self) -> None:
        """Create the table and index if they do not exist."""
        with self._connect() as conn:
            conn.execute(SCHEMA_SQL)

    def create_issue(self, user_id: str, issue_description: str, issue_type: IssueType) -> dict:
        """Insert a new issue with status 'open' and return the stored row."""
        with self._connect() as conn:
            return conn.execute(
                f"INSERT INTO support_issues (user_id, issue_description, issue_type) "
                f"VALUES (%s, %s, %s) RETURNING {COLUMNS}",
                (user_id, issue_description, issue_type),
            ).fetchone()

    def get_issue(self, bug_id: str, user_id: str | None = None) -> dict | None:
        """Look up one issue by bug ID (only the user's own if user_id is given); None if not found."""
        query = f"SELECT {COLUMNS} FROM support_issues WHERE bug_id = %s"
        params: list = [bug_id]
        if user_id is not None:
            query += " AND user_id = %s"
            params.append(user_id)
        with self._connect() as conn:
            return conn.execute(query, params).fetchone()

    def list_issues(self, user_id: str, status: IssueStatus | None = None, limit: int = 50) -> list[dict]:
        """The user's issues, newest first, optionally filtered by status."""
        query = f"SELECT {COLUMNS} FROM support_issues WHERE user_id = %s"
        params: list = [user_id]
        if status:
            query += " AND status = %s"
            params.append(status)
        query += " ORDER BY created_date DESC LIMIT %s"
        params.append(limit)
        with self._connect() as conn:
            return conn.execute(query, params).fetchall()

    def list_all_issues(self, limit: int = 5000) -> list[dict]:
        """Every user's issues, newest first (for the admin view)."""
        with self._connect() as conn:
            return conn.execute(
                f"SELECT {COLUMNS} FROM support_issues ORDER BY created_date DESC LIMIT %s", (limit,)
            ).fetchall()

    def update_status(self, bug_id: str, status: IssueStatus) -> dict | None:
        """Change an issue's status; returns the updated row, or None if not found."""
        with self._connect() as conn:
            return conn.execute(
                f"UPDATE support_issues SET status = %s WHERE bug_id = %s RETURNING {COLUMNS}",
                (status, bug_id),
            ).fetchone()


if __name__ == "__main__":
    tracker = IssueTracker()
    tracker.setup()
    print(tracker.list_issues("demo-user"))
