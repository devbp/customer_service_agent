"""State and structured-output schemas for the support agent graph."""

from dataclasses import dataclass
from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

IssueType = Literal["question", "bug", "billing", "feature", "complex"]


class RequestAnalysis(TypedDict):
    """The problem and/or issue ID in the customer's messages so far."""

    list_bugs: bool  # the customer asks to see their existing bugs / issue IDs
    delete_bug: bool  # the customer asks to delete one of their bugs
    bug_id: str  # issue ID the customer gave, e.g. "BUG-00001"; "" if none
    description: str  # the problem in the customer's words; "" if they have not described one
    issue_type: IssueType


class Resolution(TypedDict):
    """Answer drafted from the knowledge base."""

    solved: bool  # True only if the CONTEXT actually contains a solution
    used_passages: list[int]  # numbers of the CONTEXT passages the reply is based on
    reply: str


class Decision(TypedDict):
    """Whether the customer agreed."""

    approved: bool


class PersonalInfo(TypedDict):
    """New personal information the customer shared about themselves."""

    facts: list[str]


@dataclass
class SupportContext:
    """Run context for the issue agent. Its tools read the user ID from here, never from
    the model, so the model cannot list or create bugs for another user."""

    user_id: str
    can_delete: bool = False  # the customer turned on ticket deletion in Settings


class SupportChatState(TypedDict):
    # Conversation history for this session; the checkpointer saves it per thread_id.
    messages: Annotated[list[AnyMessage], add_messages]
    message: str  # the user's message that started this request
    request_text: str  # that message plus the user's answers to follow-up questions
    history_start: int  # how many messages the session had before this request
    user_id: str
    user_profile: list[str]  # personal info from long-term memory
    past_issues: list[str]  # earlier issues from long-term memory
    reply_style: str  # the customer's reply style setting (reply_styles.py)
    personal_facts: list[str] | None  # new personal info found in this message
    blocked: str | None  # why the security guard stopped the request (its category), if it did
    request: RequestAnalysis | None
    questions_asked: int
    found_issue: dict | None  # existing issue row from Postgres
    missing_bug_id: str | None  # bug ID the user gave that is not in the database
    created_issue: dict | None  # new issue row inserted into Postgres
    deleted_issue: dict | None  # issue the customer deleted
    resolved_issue: dict | None  # existing issue marked resolved: the knowledge base answered it
    reopened_issue: dict | None  # resolved issue set back to open: still no solution
    search_results: list[str] | None  # knowledge base passages
    cited_sources: list[str] | None  # the passages the answer is based on
    solved: bool | None  # whether the knowledge base had a solution
    listed_bugs: bool | None  # the user's bug list was shown
    response: str | None
