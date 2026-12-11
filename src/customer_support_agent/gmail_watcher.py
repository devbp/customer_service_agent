"""Watch a Gmail inbox for new emails through Google's Gmail MCP server.

MCP has no push notifications, so GmailInboxWatcher polls `search_threads` every
`poll_interval` seconds, fetches each unseen inbox message with `get_message`,
and hands it to your callback.

Setup (once):
  1. In Google Cloud: enable `gmail.googleapis.com` and `gmailmcp.googleapis.com`,
     configure the OAuth consent screen (add yourself as a test user), and create an
     OAuth client of type "Desktop app". Download its JSON as `google_client_secret.json`
     in the project root (gitignored).
  2. Run this file. A browser opens once for consent; the token is cached in
     `google_token.json` (gitignored) and refreshed automatically after that.

Run:  python -m uv run python src/customer_support_agent/gmail_watcher.py
"""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastmcp.client import Client
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GMAIL_MCP_URL = "https://gmailmcp.googleapis.com/mcp/v1"
# Read-only: the watcher only searches and reads; it never modifies the mailbox.
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


@dataclass
class IncomingEmail:
    message_id: str
    thread_id: str
    sender: str
    subject: str
    body: str
    date: str


class GmailInboxWatcher:
    """Polls the Gmail MCP server and calls `on_new_email` once per new inbox message."""

    def __init__(
        self,
        on_new_email: Callable[[IncomingEmail], Any] | None = None,
        poll_interval: float = 60,
        query: str = "in:inbox newer_than:2d",
        client_secret_file: Path | str | None = None,
        token_file: Path | str | None = None,
        seen_file: Path | str | None = None,
        process_existing: bool = False,
    ):
        """
        Args:
            on_new_email: called with each new IncomingEmail (sync or async function).
            poll_interval: seconds between inbox checks.
            query: Gmail search query that defines which messages count as "inbox".
            process_existing: if False, emails already in the inbox on the very first run
                are marked as seen without processing, so only emails arriving afterwards
                trigger the callback.
        """
        self.on_new_email = on_new_email or (lambda email: print(email))
        self.poll_interval = poll_interval
        self.query = query
        self.client_secret_file = Path(
            client_secret_file
            or os.environ.get("GOOGLE_CLIENT_SECRET_FILE", PROJECT_ROOT / "google_client_secret.json")
        )
        self.token_file = Path(token_file or PROJECT_ROOT / "google_token.json")
        self.seen_file = Path(seen_file or PROJECT_ROOT / "gmail_seen_ids.json")
        self.process_existing = process_existing
        self._creds: Credentials | None = None
        self._seen: set[str] = self._load_seen()

    # ---------- auth ----------

    def _access_token(self) -> str:
        """Return a valid OAuth access token, refreshing or running the browser flow if needed."""
        creds = self._creds
        if creds is None and self.token_file.exists():
            creds = Credentials.from_authorized_user_file(str(self.token_file), GMAIL_SCOPES)
        if creds and creds.valid:
            self._creds = creds
            return creds.token
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not self.client_secret_file.exists():
                raise FileNotFoundError(
                    f"OAuth client file not found: {self.client_secret_file}. "
                    "Download your Desktop OAuth client JSON from Google Cloud (see module docstring)."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(self.client_secret_file), GMAIL_SCOPES)
            creds = flow.run_local_server(port=0)  # opens the browser for consent
        self.token_file.write_text(creds.to_json())
        self._creds = creds
        return creds.token

    # ---------- seen-message bookkeeping ----------

    def _load_seen(self) -> set[str]:
        if self.seen_file.exists():
            return set(json.loads(self.seen_file.read_text()))
        return set()

    def _save_seen(self) -> None:
        self.seen_file.write_text(json.dumps(sorted(self._seen)))

    # ---------- MCP calls ----------

    @staticmethod
    def _result_json(result) -> dict:
        """Tool results arrive as structured content or as JSON text; normalize to a dict."""
        if result.structured_content:
            return result.structured_content
        for block in result.content:
            text = getattr(block, "text", None)
            if text:
                return json.loads(text)
        return {}

    async def _list_inbox_message_ids(self, client: Client) -> list[tuple[str, str]]:
        """Return (message_id, thread_id) for inbox messages matching the query, oldest first."""
        ids: list[tuple[str, str]] = []
        page_token = None
        while True:
            args = {"query": self.query, "pageSize": 50}
            if page_token:
                args["pageToken"] = page_token
            data = self._result_json(await client.call_tool("search_threads", args))
            for thread in data.get("threads", []):
                for msg in thread.get("messages", []):
                    # Skip messages you sent yourself in the same thread.
                    if "INBOX" in msg.get("labelIds", ["INBOX"]):
                        ids.append((msg["id"], thread["id"]))
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return list(reversed(ids))

    async def _get_email(self, client: Client, message_id: str, thread_id: str) -> IncomingEmail:
        msg = self._result_json(
            await client.call_tool(
                "get_message", {"messageId": message_id, "messageFormat": "PLAIN_TEXT"}
            )
        )
        return IncomingEmail(
            message_id=message_id,
            thread_id=msg.get("threadId", thread_id),
            sender=msg.get("sender", ""),
            subject=msg.get("subject", ""),
            body=msg.get("plaintextBody") or msg.get("snippet", ""),
            date=msg.get("date", ""),
        )

    # ---------- public API ----------

    async def check_once(self) -> list[IncomingEmail]:
        """Check the inbox once; call on_new_email for each unseen message. Returns them."""
        first_run = not self.seen_file.exists()
        new_emails: list[IncomingEmail] = []
        async with Client(GMAIL_MCP_URL, auth=self._access_token()) as client:
            for message_id, thread_id in await self._list_inbox_message_ids(client):
                if message_id in self._seen:
                    continue
                if first_run and not self.process_existing:
                    self._seen.add(message_id)  # baseline: ignore mail that was already there
                    continue
                email = await self._get_email(client, message_id, thread_id)
                outcome = self.on_new_email(email)
                if asyncio.iscoroutine(outcome):
                    await outcome
                # Mark seen only after the callback succeeds, so a failure is retried next poll.
                self._seen.add(message_id)
                self._save_seen()
                new_emails.append(email)
        self._save_seen()
        return new_emails

    async def watch(self) -> None:
        """Poll forever (Ctrl+C to stop). Errors on one poll are logged and retried next time."""
        print(f"Watching Gmail ({self.query!r}) every {self.poll_interval}s. Ctrl+C to stop.")
        while True:
            try:
                emails = await self.check_once()
                if emails:
                    print(f"Processed {len(emails)} new email(s).")
            except Exception as exc:  # keep watching through transient network/API errors
                print(f"Poll failed: {exc!r}")
            await asyncio.sleep(self.poll_interval)

    def run(self) -> None:
        """Blocking entry point for scripts."""
        asyncio.run(self.watch())


def main() -> None:
    def show(email: IncomingEmail) -> None:
        print(f"\nNew email {email.message_id} from {email.sender}: {email.subject}")
        print(email.body[:300])

    GmailInboxWatcher(on_new_email=show, poll_interval=30).run()


if __name__ == "__main__":
    main()
