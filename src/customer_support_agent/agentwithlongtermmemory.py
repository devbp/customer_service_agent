import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.postgres import PostgresSaver

from customer_support_agent.longtermmemory import LongTermMemory

load_dotenv()

DB_URI = os.environ["DATABASE_URL"]


def _build_llm():
    # Reads OPENROUTER_API_KEY from the environment.
    return init_chat_model("openrouter:openai/gpt-6-luna")


def _make_remember_tool(memory: LongTermMemory, user_id: str):
    """Factory that binds the memory store and current user_id into the tool via a closure."""

    @tool
    def remember(fact: str) -> str:
        """Save a personal fact about the user to long-term memory.

        Call this whenever the user tells you something worth keeping
        between conversations (food preferences, location, goals, name,
        allergies, and so on).
        """
        memory.save(user_id, fact)
        return f"Saved to long-term memory: {fact}"

    return remember


def build_agent(memory: LongTermMemory, checkpointer: PostgresSaver, user_id: str):
    """Return a fresh agent with the current user's memories loaded into its prompt."""
    memories = memory.get(user_id)
    memory_bullets = "\n".join(f"- {m}" for m in memories) or "(nothing yet)"

    system_prompt = (
        "You are a helpful assistant with long-term memory.\n\n"
        f"What you remember about this user:\n{memory_bullets}\n\n"
        "IMPORTANT: You have no persistent memory of your own — your context "
        "window is erased between sessions. Whenever the user tells you "
        "anything personal (preferences, dietary needs, location, goals, name, "
        "allergies, or any fact they want recalled later), you MUST call the "
        "`remember` tool immediately. Do not say 'I'll remember that' without "
        "calling the tool; saying it does not save anything."
    )

    return create_agent(
        model=_build_llm(),
        tools=[_make_remember_tool(memory, user_id)],
        system_prompt=system_prompt,
        store=memory.store,
        checkpointer=checkpointer,
    )


def main(user_id: str = "demo-user", thread_id: str = "demo-session-1") -> None:
    """Chat in the terminal. Type 'quit' to exit."""
    config = {"configurable": {"thread_id": thread_id}}

    # Both connections stay open for the whole chat and close when it ends.
    with LongTermMemory() as memory, PostgresSaver.from_conn_string(DB_URI) as checkpointer:
        checkpointer.setup()
        agent = build_agent(memory, checkpointer, user_id)

        while True:
            user_input = input("You: ").strip()
            if not user_input or user_input.lower() in {"quit", "exit"}:
                break
            result = agent.invoke({"messages": [{"role": "user", "content": user_input}]}, config)
            print(f"Agent: {result['messages'][-1].text}")


if __name__ == "__main__":
    main()
