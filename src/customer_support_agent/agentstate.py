import os
from dotenv import load_dotenv
from langchain.agents import create_agent, AgentState
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.postgres import PostgresSaver
from langchain.tools import ToolRuntime

load_dotenv()
# Set in .env, e.g. postgresql://postgres:<password>@localhost:5432/postgres?sslmode=disable
DB_URI = os.environ["DATABASE_URL"]


from langgraph.types import Command
from langchain_core.messages import ToolMessage


# Step 1: Define custom state by extending AgentState
class ShoppingState(AgentState):
    cart_items: list[dict] = []  # List of items: [{"name": "Laptop", "price": 1299}, ...]
    budget: float = 100.0         # User's budget

# Step 2: Create a simple tool (we'll make it stateful in the next section)
@tool
def search_products(query: str) -> str:
    """Search for products matching the query."""
    # Mock product search
    products = {
        "laptop": "MacBook Pro - $1,299",
        "phone": "iPhone 15 - $799",
        "headphones": "AirPods Pro - $249",
        "tablet": "iPad Air - $599"
    }
    
    results = [v for k, v in products.items() if query.lower() in k]
    return "\n".join(results) if results else "No products found."


@tool
def check_budget(item_price: float, runtime: ToolRuntime) -> str:
    """Check if an item fits within the remaining budget."""
    # Read state via runtime.state
    budget = runtime.state.get("budget", 0)
    cart_items = runtime.state.get("cart_items", [])
    
    # Calculate total spent from actual item prices
    spent = sum(item["price"] for item in cart_items)
    remaining = budget - spent
    
    if item_price <= remaining:
        return f"Yes, ${item_price} fits in your ${remaining:.2f} remaining budget."
    else:
        return f"No, only ${remaining:.2f} left in budget. ${item_price} exceeds this."

@tool
def view_cart(runtime: ToolRuntime) -> str:
    """View all items currently in the shopping cart."""
    cart_items = runtime.state.get("cart_items", [])
    budget = runtime.state.get("budget", 0)
    
    if not cart_items:
        return "Your cart is empty."
    
    cart_display = "\n".join(f"- {item['name']} (${item['price']})" for item in cart_items)
    spent = sum(item["price"] for item in cart_items)
    remaining = budget - spent
    
    return f"Your Cart ({len(cart_items)} items):\n{cart_display}\n\nBudget: ${budget:.2f} | Spent: ${spent:.2f} | Remaining: ${remaining:.2f}"


@tool
def add_to_cart(item_name: str, item_price: float, runtime: ToolRuntime) -> Command:
    """Add an item to the shopping cart with its price."""
    # Read current cart
    current_cart = runtime.state.get("cart_items", [])
    
    # Create new item
    new_item = {"name": item_name, "price": item_price}
    
    # Update cart
    updated_cart = current_cart + [new_item]
    
    # Return Command to update state
    return Command(
        update={
            "cart_items": updated_cart,
            "messages": [
                ToolMessage(
                    content=f"Added '{item_name}' (${item_price}) to cart. Cart now has {len(updated_cart)} items.",
                    tool_call_id=runtime.tool_call_id
                )
            ]
        }
    )

@tool
def remove_from_cart(item_name: str, runtime: ToolRuntime) -> Command:
    """Remove an item from the shopping cart."""
    current_cart = runtime.state.get("cart_items", [])
    
    # Check if item exists
    item_exists = any(item["name"] == item_name for item in current_cart)
    
    if not item_exists:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"'{item_name}' is not in your cart.",
                        tool_call_id=runtime.tool_call_id
                    )
                ]
            }
        )
    
    # Remove item (removes first occurrence)
    updated_cart = []
    removed = False
    for item in current_cart:
        if item["name"] == item_name and not removed:
            removed = True
        else:
            updated_cart.append(item)
    
    return Command(
        update={
            "cart_items": updated_cart,
            "messages": [
                ToolMessage(
                    content=f"Removed '{item_name}' from cart. {len(updated_cart)} items remaining.",
                    tool_call_id=runtime.tool_call_id
                )
            ]
        }
    )


# Step 3: Create agent with custom state
model = init_chat_model(
    model="openrouter:openai/gpt-6-luna",
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)
config = {"configurable": {"thread_id": "shopping-demo-1"}}

# Checkpoints are stored in local Postgres, so the cart survives restarts:
# re-running the script with the same thread_id continues the same conversation.
# Everything that uses the checkpointer must stay inside this `with` block,
# because the DB connection closes when it exits.
with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()  # create the checkpoint tables if missing

    full_shopping_agent = create_agent(
        model=model,
        tools=[search_products, check_budget, view_cart, add_to_cart, remove_from_cart],
        state_schema=ShoppingState,  # Pass our custom state schema
        checkpointer=checkpointer
    )

    print("Shopping agent created with custom state (checkpoints in Postgres)!")

    def chat(message: str):
        """Helper function to chat with the agent."""
        result = full_shopping_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config=config
        )
        response = result['messages'][-1].content
        print(f"\nAgent: {response}\n")
        return result

    # Initialize with budget
    initial_state = {
        "messages": [{"role": "user", "content": "Hi what is in my cart."}],

    }
    full_shopping_agent.invoke(initial_state, config=config)

    print("=" * 60)
    print("Shopping Assistant Demo")
    print("=" * 60)
    print("Try commands like:")
    print("  - 'Search for laptops'")
    print("  - 'Add a laptop to my cart for $1299'")
    print("  - 'Can I afford headphones for $249?'")
    print("  - 'Show me my cart'")
    print("  - 'Remove the laptop'")
    print("Type 'quit' to exit.")
    print("=" * 60)

    # Interactive loop
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        if user_input.strip():
            chat(user_input)