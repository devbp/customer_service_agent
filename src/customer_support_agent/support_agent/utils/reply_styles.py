"""How the agent words its answers: friendly, formal or concise, chosen by each customer on the
chat app's Settings page and saved as the setting "reply_style" in the long-term store.

The style is sent to the answer writer (RESOLUTION_PROMPT in nodes.py) with every request. It
changes only the wording of answers from the knowledge base; the fixed messages (ticket created,
deleted, reopened, ...) are already short and stay as they are.
"""

from dataclasses import dataclass

REPLY_STYLE_SETTING = "reply_style"


@dataclass(frozen=True)
class ReplyStyle:
    label: str  # shown on the Settings page
    description: str  # shown under the choice on the Settings page
    instruction: str  # sent to the answer writer


REPLY_STYLES = {
    "friendly": ReplyStyle(
        label="Friendly",
        description="Warm and conversational, like chatting with a helpful person.",
        instruction=(
            "Friendly. Write warmly and conversationally, like a helpful person in a chat: plain "
            "words, contractions are fine. Use the customer's name if CUSTOMER PROFILE gives it. "
            "Keep it chat-length: what they asked, the steps they need, and any condition that "
            "applies to them, without background they didn't ask for. At most one short "
            "friendly line before or after the answer. No emoji, and no exclamation mark in "
            "every sentence."
        ),
    ),
    "formal": ReplyStyle(
        label="Formal",
        description="Polite and professional, like a letter from customer service.",
        instruction=(
            "Formal. Write politely and professionally, as a company's customer service would: "
            "complete sentences, no contractions (\"do not\", not \"don't\"), no slang, emoji or "
            "exclamation marks. Address the customer courteously; use their name only with "
            "\"Dear\" if CUSTOMER PROFILE gives it. Be thorough but not wordy: no filler phrases."
        ),
    ),
    "concise": ReplyStyle(
        label="Concise",
        description="Just the answer, as short as possible.",
        instruction=(
            "Concise. Give the shortest reply that fully answers. Start with the answer itself: no "
            "greeting, thanks, apology, repeat of the question or closing offer. At most three "
            "short sentences, or a numbered list with one short line per step."
        ),
    ),
}
DEFAULT_REPLY_STYLE = "friendly"


def style_instruction(name: str | None) -> str:
    """The writer's instruction for a saved style; the default for a missing or unknown one."""
    return REPLY_STYLES.get(name or "", REPLY_STYLES[DEFAULT_REPLY_STYLE]).instruction
