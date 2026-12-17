"""Support issues (tickets) stored in the `support_issues` table in Supabase Postgres.

support_issues.user_id is the user's ID from app_users (USR-000012), with a foreign key.
The apps identify users by username (login, memory, chat sessions), so the methods here take
the username, look up the ID in the same query, and return both (user_id and username).
"""

import os
from typing import Literal

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv()

IssueType = Literal["question", "bug", "billing", "feature", "complex"]
IssueStatus = Literal["open", "in_progress", "resolved", "closed"]

# Fresh installs. An existing table is changed with sql/support_issues_user_fk_title.sql.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS support_issues (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bug_id            text GENERATED ALWAYS AS ('BUG-' || lpad(id::text, 5, '0')) STORED UNIQUE,
    user_id           text NOT NULL REFERENCES app_users (id) ON DELETE CASCADE,
    title             text NOT NULL CHECK (length(title) BETWEEN 1 AND 120),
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

COLUMNS = "i.bug_id, i.user_id, u.username, i.title, i.issue_description, i.issue_type, i.status, i.created_date"
# Every read joins app_users for the username.
FROM = "support_issues i JOIN app_users u ON u.id = i.user_id"
TITLE_MAX = 120


class IssueTracker:
    """Create and look up support issues in the `support_issues` table.

    Each call opens a short-lived connection, so it is safe to use from graph nodes
    and Streamlit reruns without managing connection lifetimes.

        tracker = IssueTracker()
        tracker.setup()
        issue = tracker.create_issue("dev_1", "Lights disconnect", "Lights disconnect every evening", "bug")
        issue["bug_id"], issue["user_id"]  # -> "BUG-00016", "USR-000012"; status "open"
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

    def create_issue(self, username: str, title: str, issue_description: str, issue_type: IssueType) -> dict:
        """Insert a new issue with status 'open' for the user and return the stored row.
        Raises ValueError if the username is not in app_users."""
        title = " ".join(title.split())[:TITLE_MAX] or issue_description.strip().splitlines()[0][:TITLE_MAX]
        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO support_issues (user_id, title, issue_description, issue_type) "
                "SELECT id, %s, %s, %s FROM app_users WHERE username = %s RETURNING bug_id",
                (title, issue_description, issue_type, username),
            ).fetchone()
            if row is None:
                raise ValueError(f"No user {username!r} in app_users.")
            return conn.execute(f"SELECT {COLUMNS} FROM {FROM} WHERE i.bug_id = %s", (row["bug_id"],)).fetchone()

    def get_issue(self, bug_id: str, username: str | None = None) -> dict | None:
        """Look up one issue by bug ID (only the user's own if username is given); None if not found."""
        query = f"SELECT {COLUMNS} FROM {FROM} WHERE i.bug_id = %s"
        params: list = [bug_id]
        if username is not None:
            query += " AND u.username = %s"
            params.append(username)
        with self._connect() as conn:
            return conn.execute(query, params).fetchone()

    def list_issues(self, username: str, status: IssueStatus | None = None, limit: int = 50) -> list[dict]:
        """The user's issues, newest first, optionally filtered by status."""
        query = f"SELECT {COLUMNS} FROM {FROM} WHERE u.username = %s"
        params: list = [username]
        if status:
            query += " AND i.status = %s"
            params.append(status)
        query += " ORDER BY i.created_date DESC LIMIT %s"
        params.append(limit)
        with self._connect() as conn:
            return conn.execute(query, params).fetchall()

    def list_all_issues(self, limit: int = 5000) -> list[dict]:
        """Every user's issues, newest first (for the admin view)."""
        with self._connect() as conn:
            return conn.execute(
                f"SELECT {COLUMNS} FROM {FROM} ORDER BY i.created_date DESC LIMIT %s", (limit,)
            ).fetchall()

    def list_users(self) -> list[dict]:
        """Every app user (never the password hash) with their ticket counts, oldest account first."""
        query = """
            SELECT u.id AS user_id, u.username, u.role, u.created_at,
                   count(i.id) AS tickets,
                   count(i.id) FILTER (WHERE i.status = 'open') AS open,
                   count(i.id) FILTER (WHERE i.status = 'in_progress') AS in_progress,
                   count(i.id) FILTER (WHERE i.status IN ('resolved', 'closed')) AS resolved_or_closed
            FROM app_users u LEFT JOIN support_issues i ON i.user_id = u.id
            GROUP BY u.id, u.username, u.role, u.created_at
            ORDER BY u.created_at"""
        with self._connect() as conn:
            return conn.execute(query).fetchall()

    def update_status(self, bug_id: str, status: IssueStatus) -> dict | None:
        """Change an issue's status; returns the updated row, or None if not found."""
        with self._connect() as conn:
            updated = conn.execute(
                "UPDATE support_issues SET status = %s WHERE bug_id = %s RETURNING bug_id", (status, bug_id)
            ).fetchone()
            if updated is None:
                return None
            return conn.execute(f"SELECT {COLUMNS} FROM {FROM} WHERE i.bug_id = %s", (bug_id,)).fetchone()

    def delete_issue(self, bug_id: str, username: str) -> dict | None:
        """Delete one of the user's own issues for good; returns the deleted issue, or None if
        the user has no issue with that ID."""
        with self._connect() as conn:
            return conn.execute(
                "DELETE FROM support_issues i USING app_users u "
                "WHERE u.id = i.user_id AND i.bug_id = %s AND u.username = %s "
                "RETURNING i.bug_id, i.title, i.issue_type, i.status",
                (bug_id, username),
            ).fetchone()


if __name__ == "__main__":
    tracker = IssueTracker()
    tracker.setup()
    print(tracker.list_issues("dev_1"))
