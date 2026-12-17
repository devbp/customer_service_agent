"""The customer's reply style (Settings page) reaches the answer writer's prompt."""

import pytest

from customer_support_agent.longtermmemory import LongTermMemory
from customer_support_agent.support_agent.utils.reply_styles import (
    REPLY_STYLE_SETTING,
    REPLY_STYLES,
    style_instruction,
)
from customer_support_agent.support_agent.utils.tools import MEMORY_NAMESPACE


def set_style(chat, style):
    LongTermMemory(namespace=MEMORY_NAMESPACE, store=chat.store).set_setting(chat.user, REPLY_STYLE_SETTING, style)


def sent_style(models) -> str:
    return models.resolver_inputs[-1].split("REPLY STYLE:\n", 1)[1]


def test_friendly_is_the_default(chat, models):
    chat.say("s1", "How do I return an item?")
    assert sent_style(models) == REPLY_STYLES["friendly"].instruction


@pytest.mark.parametrize("style", ["formal", "concise", "friendly"])
def test_the_saved_style_is_sent(chat, models, style):
    set_style(chat, style)
    chat.say("s1", "How do I return an item?")
    assert sent_style(models) == REPLY_STYLES[style].instruction


def test_a_change_applies_to_the_next_message(chat, models):
    chat.say("s1", "How do I return an item?")
    set_style(chat, "concise")
    chat.say("s1", "How do I return an item again?")
    assert sent_style(models) == REPLY_STYLES["concise"].instruction


def test_unknown_style_falls_back_to_the_default():
    assert style_instruction("pirate") == style_instruction(None) == REPLY_STYLES["friendly"].instruction


def test_the_style_comes_after_the_knowledge_base_context(chat, models):
    """Last in the message, so it is fresh when the model writes; the passages stay untouched."""
    chat.say("s1", "How do I return an item?")
    content = models.resolver_inputs[-1]
    assert content.index("CONTEXT:\n") < content.index("REPLY STYLE:\n")
