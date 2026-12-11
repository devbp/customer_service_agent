from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


def main() -> None:
    agent = create_agent(
        model="openrouter:openai/gpt-6-luna",
        tools=[get_weather],
        system_prompt="You are a hlpeful assistant",
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
    )
    print(result["messages"][-1].content_blocks)
   
if __name__ == "__main__":
    main()    

