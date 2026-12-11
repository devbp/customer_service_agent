import os

from dotenv import load_dotenv
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv()


class CustomAgentState(AgentState):
    user_id: str
    preferences: dict

def get_user_info() -> str:
    """Look up information about the current user."""
    return "No user profile on file."

# Set in .env, e.g. postgresql://postgres:<password>@localhost:5432/postgres?sslmode=disable
DB_URI = os.environ["DATABASE_URL"]

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup() # auto create tables in PostgreSQL
    agent = create_agent(
        "openrouter:openai/gpt-6-luna",
        tools=[get_user_info],
        state_schema=CustomAgentState,
        checkpointer=checkpointer,
    )

    # Must run inside the `with` block: the DB connection closes when it exits.
    result = agent.invoke(
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "user_id": "user_123",
            "preferences": {"theme": "dark"}
        },
        {"configurable": {"thread_id": "1"}})
    print(result["messages"][-1].content_blocks)
