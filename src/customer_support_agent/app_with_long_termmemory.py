from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import dict_row

from customer_support_agent.agentwithlongtermmemory import DB_URI, build_agent
from customer_support_agent.longtermmemory import LongTermMemory

st.set_page_config(page_title="Memory chat", page_icon=":material/psychology:")

MAX_RECENT_CHATS = 20


# Streamlit reruns this script on every interaction, so open the Postgres
# connections once and share them across reruns and sessions.
@st.cache_resource
def get_memory() -> LongTermMemory:
    return LongTermMemory().__enter__()  # also creates the store tables


@st.cache_resource
def get_checkpointer() -> PostgresSaver:
    conn = Connection.connect(DB_URI, autocommit=True, prepare_threshold=0, row_factory=dict_row)
    checkpointer = PostgresSaver(conn)
    checkpointer.setup()
    return checkpointer


def thread_config(thread_id: str, user_id: str) -> dict:
    # user_id in metadata is saved with every checkpoint, so threads can be listed per user.
    return {"configurable": {"thread_id": thread_id}, "metadata": {"user_id": user_id}}


def load_chat(agent, thread_id: str, user_id: str) -> list[dict]:
    """Read a thread's conversation from the checkpointer (user and assistant text only)."""
    state = agent.get_state(thread_config(thread_id, user_id))
    chat = []
    for msg in state.values.get("messages", []):
        if isinstance(msg, HumanMessage):
            chat.append({"role": "user", "content": msg.text})
        elif isinstance(msg, AIMessage) and msg.text:  # skip tool-call-only steps
            chat.append({"role": "assistant", "content": msg.text})
    return chat


def recent_thread_ids(user_id: str) -> list[str]:
    """The user's threads in the checkpointer, most recently active first."""
    thread_ids: list[str] = []
    for checkpoint in checkpointer.list(None, filter={"user_id": user_id}):
        thread_id = checkpoint.config["configurable"]["thread_id"]
        if thread_id not in thread_ids:
            thread_ids.append(thread_id)
            if len(thread_ids) == MAX_RECENT_CHATS:
                break
    return thread_ids


def open_chat(thread_id: str) -> None:
    st.session_state.thread_id = thread_id


def new_chat() -> None:
    st.session_state.thread_id = str(uuid4())


memory = get_memory()
checkpointer = get_checkpointer()

# --- Sidebar: user, conversation history, and memory viewer ---
with st.sidebar:
    st.header("Session")
    user_id = st.text_input("User ID", value="alice")

    # Start a fresh thread on first run or whenever the user ID changes,
    # so switching users does not inherit another user's thread history.
    if st.session_state.get("user_id") != user_id:
        st.session_state.user_id = user_id
        new_chat()

# Build a fresh agent so the latest memories appear in its system prompt.
agent = build_agent(memory, checkpointer, user_id)
thread_id = st.session_state.thread_id

with st.sidebar:
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)

    st.header("Conversation history")
    with st.container(gap=None):
        recent = recent_thread_ids(user_id)
        for past_id in recent:
            first = next(iter(load_chat(agent, past_id, user_id)), None)
            label = first["content"][:48] if first else "(empty chat)"
            st.button(
                f"**{label}**" if past_id == thread_id else label,
                type="tertiary",
                wrap=False,
                key=f"chat_{past_id}",
                on_click=open_chat,
                args=(past_id,),
            )
        if not recent:
            st.caption("No saved conversations yet.")

    st.header("Long-term memory")
    memories = memory.get(user_id)
    if memories:
        for fact in memories:
            st.markdown(f"- {fact}")
    else:
        st.markdown("_No memories yet._")

# --- Main pane: the open conversation, read from the checkpointer ---
st.title(":material/psychology: Memory chat")
st.caption(
    "Tell the bot to remember something, click 'New chat', "
    "and watch it recall the fact in the next conversation."
)

for msg in load_chat(agent, thread_id, user_id):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Type a message...", submit_mode="disable"):
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"), st.spinner("Thinking..."):
        agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=thread_config(thread_id, user_id),
        )
    st.rerun()  # redraw from the checkpointer and refresh the sidebar
