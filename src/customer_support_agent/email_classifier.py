"""LLM-based classifier for customer support emails."""

from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from typing_extensions import TypedDict


class EmailClassification(TypedDict):
    """Classification of a customer support email."""

    intent: Literal["question", "bug", "billing", "feature", "complex"]
    urgency: Literal["low", "medium", "high", "critical"]
    topic: str
    summary: str


DEFAULT_MODEL = "openrouter:openai/gpt-6-luna"

DEFAULT_PROMPT = """You classify customer support emails.

intent:
- question: how-to or general product question
- bug: something is broken, erroring or crashing
- billing: charges, refunds, invoices, subscriptions, payments
- feature: request for new functionality
- complex: multiple issues, legal/security concerns, or anything that needs a senior agent

urgency:
- low: no time pressure
- medium: affects the customer's work but has a workaround
- high: blocks the customer, involves money, or the customer says it is urgent
- critical: outage, data loss, security incident, or many users affected

topic: a few words naming the subject (e.g. "duplicate charge", "login error").
summary: one sentence describing what the customer needs."""


class EmailClassifier:
    """Classifies an email's intent, urgency, topic and summary with a LangChain agent.

    Usage:
        classifier = EmailClassifier()
        result = classifier.classify("I was charged twice!", "customer@example.com")
        result["intent"]  # -> "billing"
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        system_prompt: str = DEFAULT_PROMPT,
        tools: list | None = None,
        schema: type = EmailClassification,
    ):
        # response_format makes the agent return a `schema` dict (EmailClassification by
        # default) in result["structured_response"]. ToolStrategy validates it against the
        # Literal values and asks the model to retry if they don't match.
        self.agent = create_agent(
            model=model,
            tools=tools or [],  # e.g. a CRM lookup tool, to classify with customer context
            system_prompt=system_prompt,
            response_format=ToolStrategy(schema),
        )

    def classify(self, email_content: str, sender_email: str = "") -> EmailClassification:
        """Classify a single email."""
        result = self.agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": f"From: {sender_email}\n\n{email_content}"}
                ]
            }
        )
        if "structured_response" not in result:
            # Happens if the model refuses or answers in plain text instead of the schema.
            raise ValueError(
                f"Classifier returned no classification: {result['messages'][-1].content!r}"
            )
        return result["structured_response"]
