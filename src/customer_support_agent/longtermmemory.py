import os
import uuid
from contextlib import ExitStack

from dotenv import load_dotenv
from langgraph.store.base import BaseStore
from langgraph.store.postgres import PostgresStore

load_dotenv()

SETTINGS_CATEGORY = "settings"  # get_setting / set_setting; kept by clear(keep=...)


class LongTermMemory:
    """Per-user long-term memory backed by LangGraph's PostgresStore.

    Use it as a context manager so one connection is opened and reused:

        with LongTermMemory() as memory:
            memory.save("user-1", "Prefers email replies.")
            print(memory.get("user-1"))
    """

    def __init__(
        self,
        db_uri: str | None = None,
        namespace: str = "memories",
        limit: int = 1000,
        store: BaseStore | None = None,
    ):
        """Pass `store` to wrap an already-open store (e.g. `runtime.store` inside a
        LangGraph node) instead of opening a connection with `with`."""
        self.db_uri = db_uri or os.environ.get("DATABASE_URL", "")
        self.namespace = namespace
        self.limit = limit
        self._stack: ExitStack | None = None
        self.store: BaseStore | None = store

    def __enter__(self) -> "LongTermMemory":
        self._stack = ExitStack()
        self.store = self._stack.enter_context(PostgresStore.from_conn_string(self.db_uri))
        self.store.setup()  # creates the store tables if they do not exist
        return self

    def __exit__(self, *exc) -> None:
        if self._stack:
            self._stack.close()
        self._stack = None
        self.store = None

    def _require_store(self) -> BaseStore:
        if self.store is None:
            raise RuntimeError("Use LongTermMemory inside a 'with' block.")
        return self.store

    def _user_namespace(self, user_id: str, category: str | None = None) -> tuple[str, ...]:
        """Each user's memories live under their own namespace, optionally split by category
        (e.g. "profile" for personal information, "issues" for reported problems)."""
        base = (self.namespace, user_id)
        return base + (category,) if category else base

    def register_user(self, user_id: str, **info) -> None:
        """Record the user ID (plus any account details); keeps the original first-seen record."""
        namespace = self._user_namespace(user_id, "account")
        store = self._require_store()
        if store.get(namespace, "user") is None:
            store.put(namespace, "user", {"user_id": user_id, **info})

    def get_setting(self, user_id: str, name: str, default=None):
        """One of the user's settings (e.g. "delete_tickets"); `default` if never set."""
        item = self._require_store().get(self._user_namespace(user_id, SETTINGS_CATEGORY), name)
        return item.value["value"] if item else default

    def set_setting(self, user_id: str, name: str, value) -> None:
        self._require_store().put(self._user_namespace(user_id, SETTINGS_CATEGORY), name, {"value": value})

    def users(self) -> list[str]:
        """Every user ID that has anything stored under this memory's namespace."""
        namespaces = self._require_store().list_namespaces(
            prefix=(self.namespace,), max_depth=2, limit=self.limit
        )
        return sorted({ns[1] for ns in namespaces if len(ns) > 1})

    def save(self, user_id: str, fact: str, category: str | None = None) -> str:
        """Store a fact for the user and return its key."""
        key = str(uuid.uuid4())
        self._require_store().put(self._user_namespace(user_id, category), key, {"fact": fact})
        return key

    def get(self, user_id: str, category: str | None = None) -> list[str]:
        """Return the user's facts in that category, oldest first."""
        namespace = self._user_namespace(user_id, category)
        items = self._require_store().search(namespace, limit=self.limit)
        # search() matches by prefix, so drop items from deeper sub-categories.
        items = [item for item in items if tuple(item.namespace) == namespace]
        items.sort(key=lambda item: item.created_at)
        return [item.value["fact"] for item in items]

    def delete(self, user_id: str, key: str, category: str | None = None) -> None:
        """Remove one fact by its key."""
        self._require_store().delete(self._user_namespace(user_id, category), key)

    def clear(self, user_id: str, keep: tuple[str, ...] = ()) -> int:
        """Delete everything stored for the user, except the categories in `keep` (e.g.
        ("settings",)). Returns the items deleted."""
        store = self._require_store()
        prefix = self._user_namespace(user_id)
        # search() matches the namespace prefix, so this covers profile, issues, account, ...
        # Collect first, then delete: deleting while paging would skip items.
        items, offset = [], 0
        while page := store.search(prefix, limit=self.limit, offset=offset):
            items += page
            offset += len(page)
        doomed = [item for item in items if tuple(item.namespace)[len(prefix) : len(prefix) + 1] not in {(c,) for c in keep}]
        for item in doomed:
            store.delete(tuple(item.namespace), item.key)
        return len(doomed)


if __name__ == "__main__":
    with LongTermMemory() as memory:
        key = memory.save("demo-user", "Prefers email replies in the morning.")
        print(memory.get("demo-user"))
        memory.delete("demo-user", key)  # keep the demo from piling up duplicates
        print(memory.get("demo-user"))
