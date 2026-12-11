"""One-time copy of support_issues from the local Postgres (DATABASE_URL) to Supabase (SUPABASE_DB_URL).

Keeps every row's id, so BUG-00001 stays BUG-00001, then moves the id sequence past
the highest copied id so new tickets continue the numbering. Safe to run again:
rows already in Supabase are skipped. The local table is left untouched.

    python -m uv run python -m customer_support_agent.migrate_issues_to_supabase
"""

import os

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from customer_support_agent.issue_tracker import IssueTracker

load_dotenv()


def main() -> None:
    target = IssueTracker()
    target.setup()  # creates the table, index and RLS in Supabase

    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as local:
        rows = local.execute(
            "SELECT id, user_id, issue_description, issue_type, status, created_date "
            "FROM support_issues ORDER BY id"
        ).fetchall()
    print(f"{len(rows)} issue(s) in the local database")

    with target._connect() as conn, conn.transaction():
        copied = 0
        for row in rows:
            cur = conn.execute(
                "INSERT INTO support_issues (id, user_id, issue_description, issue_type, status, created_date) "
                "OVERRIDING SYSTEM VALUE VALUES (%(id)s, %(user_id)s, %(issue_description)s, "
                "%(issue_type)s, %(status)s, %(created_date)s) ON CONFLICT (id) DO NOTHING",
                row,
            )
            copied += cur.rowcount
        conn.execute(
            "SELECT setval(pg_get_serial_sequence('support_issues', 'id'), "
            "COALESCE((SELECT max(id) FROM support_issues), 0) + 1, false)"
        )
        total = conn.execute("SELECT count(*) AS n FROM support_issues").fetchone()["n"]
    print(f"copied {copied} new issue(s); Supabase now has {total}")


if __name__ == "__main__":
    main()
