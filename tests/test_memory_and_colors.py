"""Per-user settings and "Clear history" in the long-term store; ticket colors."""

from langgraph.store.memory import InMemoryStore

from customer_support_agent.longtermmemory import SETTINGS_CATEGORY, LongTermMemory
from customer_support_agent.status_colors import ROW_COLORS, color_rows, status_badge, status_label


def memory():
    return LongTermMemory(namespace="test", store=InMemoryStore())


def test_settings_default_save_and_change():
    m = memory()
    assert m.get_setting("u", "delete_tickets", False) is False
    m.set_setting("u", "delete_tickets", True)
    assert m.get_setting("u", "delete_tickets") is True
    assert m.get_setting("other", "delete_tickets", False) is False


def test_clear_keeps_settings_when_asked():
    m = memory()
    m.save("u", "Name is Anna", "profile")
    m.save("u", "Asked about returns", "issues")
    m.set_setting("u", "delete_tickets", True)
    assert m.clear("u", keep=(SETTINGS_CATEGORY,)) == 2
    assert m.get("u", "profile") == [] and m.get_setting("u", "delete_tickets") is True
    assert m.clear("u") == 1 and m.get_setting("u", "delete_tickets") is None


def test_clear_removes_more_items_than_one_page():
    m = LongTermMemory(namespace="test", store=InMemoryStore(), limit=3)
    for i in range(10):
        m.save("u", f"fact {i}", "profile")
    assert m.clear("u") == 10 and m.get("u", "profile") == []


def test_status_colors():
    assert status_badge("closed") == ":green-badge[closed]"
    for status in ("open", "in_progress", "resolved"):
        assert status_badge(status) == f":red-badge[{status}]"
    assert status_label("closed").startswith("🟢") and status_label("open").startswith("🔴")


def test_rows_are_tinted_by_status():
    import pandas as pd

    html = color_rows(pd.DataFrame({"status": ["open", "closed"], "title": ["a", "b"]})).to_html()
    assert html.count(ROW_COLORS["red"]) and html.count(ROW_COLORS["green"])
