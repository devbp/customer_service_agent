"""Admin GUI: every user's support issues, and the support agent's knowledge base.

- Issues: filter by status, type, user or text, and change an issue's status.
- Ask: a chat agent (admin_agent.py) that answers questions about tickets and users, e.g.
  "show only the oldest ticket", "show closed tickets", "show all users". Read-only.
- Costs: what each chat session cost, per user (Supabase session_costs, see session_costs.py).
- Knowledge base: add PDF/TXT/MD files or a whole website (embedded and appended to the
  Chroma collection), or remove them. For a website, "Find pages" shows how many pages
  there are before "Upload" downloads and embeds them.

Login goes through the auth API (auth_api.py, must be running): each admin has their own
bcrypt-hashed password in Supabase app_users, and role = 'admin' (sql/app_users_add_role.sql).

Run with:
    python -m uv run streamlit run src/customer_support_agent/admin_gui.py --server.port 8502
"""

from uuid import uuid4

import pandas as pd
import streamlit as st

from customer_support_agent.admin_agent import ask as ask_admin
from customer_support_agent.admin_agent import build_admin_agent
from customer_support_agent.auth_client import log_out, require_login
from customer_support_agent.chroma_knowledge_base import DEFAULT_PDF, MODES, ChromaFAQKnowledgeBase
from customer_support_agent.issue_tracker import IssueTracker
from customer_support_agent.session_costs import SessionCostStore, track_session_cost
from customer_support_agent.status_colors import color_rows, status_label
from customer_support_agent.website_loader import DEFAULT_MAX_PAGES, WebsiteLoader

st.set_page_config(page_title="Support admin", page_icon=":material/admin_panel_settings:", layout="wide")

# Login through the auth API; only users whose app_users.role is 'admin' get past this line.
admin = require_login(title=":material/admin_panel_settings: Support admin", admins_only=True)
with st.sidebar:
    st.markdown(f"Signed in as **{admin}** (admin)")
    st.button("Log out", icon=":material/logout:", width="stretch", on_click=log_out)

STATUSES = ["open", "in_progress", "resolved", "closed"]
ISSUE_TYPES = ["question", "bug", "billing", "feature", "complex"]


@st.cache_resource
def get_tracker() -> IssueTracker:
    tracker = IssueTracker()
    tracker.setup()
    return tracker


tracker = get_tracker()


@st.cache_resource
def get_cost_store() -> SessionCostStore:
    return SessionCostStore()


@st.cache_resource
def get_kb() -> ChromaFAQKnowledgeBase:
    """The support agent's knowledge base, in the saved model mode. No re-ranker: the admin app
    only adds and removes sources; a local embedding model loads when first needed."""
    return ChromaFAQKnowledgeBase(rerank=False)


@st.cache_resource
def get_admin_agent():
    """The ticket assistant of the Ask view (conversations kept in memory per admin session)."""
    return build_admin_agent(tracker)


EXAMPLE_QUESTIONS = [
    "Show only the oldest ticket",
    "Show closed tickets",
    "Show all users",
    "How many tickets per status?",
    "Which user has the most open tickets?",
]


def show_table(table: dict) -> None:
    """A table produced by one of the assistant's tools."""
    st.caption(table["title"])
    if not table["rows"]:
        st.info("Nothing matches.", icon=":material/search_off:")
        return
    df = pd.DataFrame(table["rows"])
    st.dataframe(
        color_rows(df) if "status" in df else df,
        hide_index=True,
        column_config={
            "bug_id": st.column_config.TextColumn("Bug ID", pinned=True),
            "title": st.column_config.TextColumn("Title", width="medium"),
            "issue_description": st.column_config.TextColumn("Description", width="large"),
        },
    )


def load_issues() -> pd.DataFrame:
    """All issues, newest first, indexed by bug ID (so edits follow the issue, not the row)."""
    rows = tracker.list_all_issues()
    columns = ["bug_id", "title", "username", "user_id", "issue_type", "status", "created_date", "issue_description"]
    df = pd.DataFrame(rows, columns=columns)
    df["created_date"] = pd.to_datetime(df["created_date"], utc=True).dt.tz_convert(None)
    return df.set_index("bug_id")


st.title(":material/admin_panel_settings: Support admin")
view_choice = st.segmented_control(
    "View",
    [
        ":material/bug_report: Issues",
        ":material/smart_toy: Ask",
        ":material/payments: Costs",
        ":material/menu_book: Knowledge base",
    ],
    default=":material/bug_report: Issues",
    key="admin_view",
    label_visibility="collapsed",
)

# --- Ask: a chat agent that analyses tickets and users (read-only) ---
if view_choice == ":material/smart_toy: Ask":
    agent = get_admin_agent()
    chat = st.session_state.setdefault("admin_chat", [])
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            "Ask about tickets and users in plain language. The assistant only reads; change "
            "statuses in the Issues view."
        )
        if chat and st.button("New chat", icon=":material/refresh:", key="admin_chat_reset"):
            st.session_state["admin_chat"] = []
            st.session_state["admin_thread"] = str(uuid4())  # forget the conversation
            st.rerun()

    if not chat:
        st.markdown("Try one of these, or type your own question below:")
        with st.container(horizontal=True):
            for example in EXAMPLE_QUESTIONS:
                if st.button(example, key=f"example_{example}", type="tertiary"):
                    st.session_state["admin_question"] = example
                    st.rerun()

    for turn in chat:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            for table in turn.get("tables", []):
                show_table(table)

    question = st.chat_input("e.g. show only the oldest open ticket") or st.session_state.pop("admin_question", None)
    if question:
        chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Looking at the tickets..."):
                    thread = st.session_state.setdefault("admin_thread", str(uuid4()))
                    # The admin's own chats are costed too, as sessions of the admin's user.
                    with track_session_cost(admin, thread, get_cost_store()):
                        answer, tables = ask_admin(agent, question, thread_id=thread)
            except Exception as error:  # model or database unreachable
                answer, tables = f"Sorry, that didn't work: {error}", []
            st.markdown(answer)
            for table in tables:
                show_table(table)
        chat.append({"role": "assistant", "content": answer, "tables": tables})
    st.stop()

# --- Costs: what each session cost, per user (the shared session_costs table) ---
COST_FORMAT = "$%.4f"  # one message usually costs a fraction of a cent
COST_PARTS = {  # session_costs column -> label; chat is this app's, the rest other apps'
    "agent_usd": "Chat",
    "search_usd": "Search",
    "upload_usd": "Uploads",
    "testgen_usd": "Test generation",
    "eval_usd": "Evaluation",
}


def load_costs() -> pd.DataFrame:
    """Every session's costs, newest activity first."""
    columns = ["session_id", "username", "user_id", "answers", "tokens", *COST_PARTS, "total_usd",
               "started_at", "updated_at"]
    costs = pd.DataFrame(get_cost_store().list_sessions(), columns=columns)
    for column in [*COST_PARTS, "total_usd"]:
        costs[column] = costs[column].astype(float)
    costs["session_id"] = costs["session_id"].astype(str)
    return costs


def cost_columns(first: str) -> dict:
    """Column settings shared by both tables (first: label of the first column)."""
    return {
        "username": st.column_config.TextColumn(first, pinned=True),
        "answers": st.column_config.NumberColumn("Answers", help="Messages the chat agent answered"),
        "tokens": st.column_config.NumberColumn("Tokens", format="compact"),
        **{c: st.column_config.NumberColumn(label, format=COST_FORMAT) for c, label in COST_PARTS.items()},
        "total_usd": st.column_config.NumberColumn("Total", format=COST_FORMAT),
        "updated_at": st.column_config.DatetimeColumn("Last active", format="YYYY-MM-DD HH:mm"),
        "started_at": st.column_config.DatetimeColumn("Started", format="YYYY-MM-DD HH:mm"),
    }


if view_choice == ":material/payments: Costs":
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            "What each session cost in model calls, as reported by OpenRouter (USD). The chat "
            "columns are added after every message; the other apps sharing the table fill the rest."
        )
        if st.button("Refresh", icon=":material/refresh:", key="costs_refresh"):
            st.rerun()
    costs = load_costs()
    if costs.empty:
        st.info("No costs recorded yet. They appear after the first chat message.", icon=":material/info:")
        st.stop()

    with st.container(horizontal=True):
        st.metric("Total cost", f"${costs['total_usd'].sum():.4f}", border=True)
        st.metric("Chat and search", f"${costs['agent_usd'].sum() + costs['search_usd'].sum():.4f}", border=True)
        st.metric("Sessions", len(costs), border=True)
        st.metric("Users", costs["username"].nunique(), border=True)

    with st.container(border=True):
        st.markdown("**Cost per user**")
        per_user = (
            costs.groupby("username")
            .agg(sessions=("session_id", "count"), answers=("answers", "sum"), tokens=("tokens", "sum"),
                 **{c: (c, "sum") for c in [*COST_PARTS, "total_usd"]}, updated_at=("updated_at", "max"))
            .sort_values("total_usd", ascending=False)
            .reset_index()
        )
        st.dataframe(
            per_user,
            hide_index=True,
            column_config=cost_columns("User") | {"sessions": st.column_config.NumberColumn("Sessions")},
            column_order=["username", "sessions", "answers", "tokens", *COST_PARTS, "total_usd", "updated_at"],
            alt="Total cost of each user, most expensive first",
        )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Cost per session**")
            users = st.multiselect(
                "Users", sorted(costs["username"].unique()), placeholder="All users",
                key="costs_users", label_visibility="collapsed",
            )
        sessions = costs[costs["username"].isin(users)] if users else costs
        st.dataframe(
            sessions,
            hide_index=True,
            column_config=cost_columns("User") | {"session_id": st.column_config.TextColumn("Session")},
            column_order=["username", "session_id", "answers", "tokens", *COST_PARTS, "total_usd",
                          "started_at", "updated_at"],
            alt="Cost of each session, most recently active first",
        )
    st.stop()

# --- Knowledge base: add or remove files the support agent searches ---
if view_choice == ":material/menu_book: Knowledge base":
    st.caption(
        "Files the support agent searches for answers. New files are embedded and added "
        "without rebuilding the rest; the chat app picks them up on its next search."
    )
    kb = get_kb()
    kb._reload_if_changed()  # pick up a mode another admin session switched to

    # --- Models: local (this computer) or online (OpenRouter) ---
    with st.container(border=True):
        st.markdown("**Embedding and re-ranking models**")
        mode_choice = st.segmented_control(
            "Models",
            list(MODES),
            default=kb.mode,
            format_func=lambda m: f"{':material/computer:' if m == 'local' else ':material/cloud:'} {MODES[m]['label']}",
            key="kb_mode_choice",
            label_visibility="collapsed",
        ) or kb.mode
        chosen = MODES[mode_choice]
        st.caption(
            f"Embeddings: `{chosen['embedding_model']}` · Re-ranking: `{chosen['rerank_model'].removeprefix('openrouter:')}`"
            + (" (scores passages with the chat model)" if mode_choice == "online" else " (on this computer)")
        )
        if mode_choice == kb.mode:
            st.caption(f":material/check_circle: In use by the support agent: **{MODES[kb.mode]['label']}**.")
        else:
            st.caption(
                f"Switching embeds anything the **{MODES[mode_choice]['label']}** collection doesn't have "
                "yet, then the support agent uses these models from its next search."
            )
            if st.button(f"Switch to {MODES[mode_choice]['label']}", icon=":material/sync:", type="primary"):
                try:
                    with st.spinner(f"Syncing the knowledge base with {chosen['embedding_model']}..."):
                        embedded = kb.set_mode(mode_choice)
                    st.toast(f"Switched to {MODES[mode_choice]['label']} ({embedded} chunks embedded).", icon=":material/sync:")
                    st.rerun()
                except Exception as error:  # missing API key, OpenRouter error, ...
                    st.error(f"Could not switch: {error}", icon=":material/error:")

    files_tab, website_tab = st.tabs([":material/upload_file: Upload files", ":material/language: Add a website"])

    with files_tab:
        with st.form("kb_upload", clear_on_submit=True, border=True):
            uploads = st.file_uploader(
                "Add files",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                help="PDF, TXT or Markdown. A file with the same name as one already added replaces it.",
            )
            submitted = st.form_submit_button("Add to knowledge base", icon=":material/upload:", type="primary")

        if submitted and uploads:
            added = 0
            for upload in uploads:
                try:
                    with st.spinner(f"Embedding {upload.name}..."):
                        chunks = kb.add_file(upload.name, upload.getvalue())
                    st.success(f"Added **{upload.name}** ({chunks} chunks).", icon=":material/check_circle:")
                    added += 1
                except Exception as error:  # bad type, no text, unreadable PDF, ...
                    st.error(f"Could not add **{upload.name}**: {error}", icon=":material/error:")
            if added:
                st.toast(f"Added {added} file(s) to the knowledge base.", icon=":material/check_circle:")
        elif submitted:
            st.warning("Choose at least one file to add.", icon=":material/warning:")

    # Step 1 finds the pages and shows how many; step 2 (Upload) downloads and embeds them.
    with website_tab:
        if message := st.session_state.pop("web_message", None):
            st.success(message, icon=":material/check_circle:")

        with st.form("kb_website", border=True):
            site_url = st.text_input("Website link", placeholder="https://help.example.com/docs/")
            max_pages = st.number_input(
                "Maximum pages", min_value=1, max_value=2000, value=DEFAULT_MAX_PAGES, step=50,
                help="Pages on the same site and under the link's folder are included, up to this many.",
            )
            find = st.form_submit_button("Find pages", icon=":material/travel_explore:", type="primary")

        if find:
            st.session_state.pop("web_found", None)
            if not site_url.strip():
                st.warning("Paste a website link first.", icon=":material/warning:")
            else:
                try:
                    loader = WebsiteLoader(site_url, max_pages=int(max_pages))
                    with st.status(f"Finding pages on {loader.name}...") as status:
                        urls = loader.discover(progress=lambda count, url: status.update(label=f"Found {count} pages: {url}"))
                        status.update(label=f"Found {len(urls)} pages", state="complete")
                    st.session_state["web_found"] = {"loader": loader, "urls": urls, "max_pages": int(max_pages)}
                except Exception as error:  # bad link, site unreachable, ...
                    st.error(f"Could not read {site_url}: {error}", icon=":material/error:")

        found = st.session_state.get("web_found")
        if found:
            loader, urls = found["loader"], found["urls"]
            if not urls:
                reason = (
                    "The site refused the download (HTTP 403/429, usually a bot check such as Cloudflare)."
                    if loader.blocked
                    else "The site may block crawlers or build its pages with JavaScript."
                )
                st.warning(f"No pages found on **{loader.name}**. {reason}", icon=":material/warning:")
            else:
                limit_note = " (the maximum; raise it to include more)" if len(urls) >= found["max_pages"] else ""
                st.info(f"**{len(urls)} pages** found on **{loader.name}**{limit_note}.", icon=":material/language:")
                with st.expander("Pages found"):
                    st.dataframe(pd.DataFrame({"Page": urls}), hide_index=True, column_config={"Page": st.column_config.LinkColumn()})
                with st.container(horizontal=True):
                    upload = st.button(f"Upload {len(urls)} pages", icon=":material/cloud_upload:", type="primary")
                    if st.button("Cancel", icon=":material/close:"):
                        st.session_state.pop("web_found", None)
                        st.rerun()
                if upload:
                    progress = st.progress(0.0, text="Downloading pages...")
                    pages = loader.load(
                        urls, progress=lambda done, url: progress.progress(done / len(urls), text=f"Downloading {done}/{len(urls)}: {url}")
                    )
                    progress.empty()
                    if not pages and loader.blocked:
                        st.error(
                            f"**{loader.name}** refused {loader.blocked} of {len(urls)} page downloads "
                            "(HTTP 403/429, usually a bot check such as Cloudflare), so there was no text to add. "
                            "Try a link the site serves without the check, or upload the pages as files.",
                            icon=":material/block:",
                        )
                        st.stop()
                    try:
                        with st.spinner(f"Embedding {len(pages)} pages..."):
                            chunks = kb.add_website(loader.name, loader.start_url, pages)
                        loader.close()
                        st.session_state.pop("web_found", None)
                        st.session_state["web_message"] = (
                            f"Added **{loader.name}**: {len(pages)} pages, {chunks} chunks."
                        )
                        st.rerun()
                    except ValueError as error:  # no text on any page
                        st.error(str(error), icon=":material/error:")

    sources = kb.sources()
    added_names = {path.name for path in kb.added_files()}
    websites = kb.websites()
    with st.container(horizontal=True):
        st.metric("Sources", len(sources), border=True)
        st.metric("Chunks", sum(sources.values()), border=True)

    st.subheader("Sources")
    for name, chunks in sorted(sources.items()):
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            if name in websites:
                st.markdown(f":material/language: **{name}**")
                st.caption(f"{chunks} chunks · website, {websites[name]['pages']} pages")
            else:
                st.markdown(f":material/description: **{name}**")
                st.caption(f"{chunks} chunks · {'added' if name in added_names else 'built-in FAQ'}")
            if name == DEFAULT_PDF.name:
                # The built-in FAQ: confirm first. The PDF file stays, so it can be restored.
                with st.popover("Remove", icon=":material/delete:", key=f"remove_{name}"):
                    st.markdown(
                        f"Remove **{name}** ({chunks} chunks) from the knowledge base, in both Local "
                        "and Online mode? The support agent stops using it. You can restore it later."
                    )
                    if st.button("Remove built-in FAQ", type="primary", icon=":material/delete:", key="confirm_remove_builtin"):
                        removed = kb.remove_builtin_faq()
                        st.toast(f"Removed {name} ({removed} chunks).", icon=":material/delete:")
                        st.rerun()
            elif (name in added_names or name in websites) and st.button(
                "Remove", icon=":material/delete:", key=f"remove_{name}", help=f"Remove {name} and its chunks"
            ):
                removed = kb.remove_website(name) if name in websites else kb.remove_file(name)
                st.toast(f"Removed {name} ({removed} chunks).", icon=":material/delete:")
                st.rerun()

    if not kb.builtin_faq_enabled():
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.markdown(f":material/description: ~~{DEFAULT_PDF.name}~~")
            st.caption("built-in FAQ · removed")
            if st.button("Restore", icon=":material/restore:", key="restore_builtin"):
                with st.spinner(f"Embedding {DEFAULT_PDF.name}..."):
                    added = kb.restore_builtin_faq()
                st.toast(f"Restored {DEFAULT_PDF.name} ({added} chunks).", icon=":material/restore:")
                st.rerun()
    st.stop()

st.caption("All users' issues from the support_issues table.")
issues = load_issues()

# --- Summary ---
with st.container(horizontal=True):
    st.metric("Total issues", len(issues), border=True)
    st.metric("Open", int((issues["status"] == "open").sum()), border=True)
    st.metric("In progress", int((issues["status"] == "in_progress").sum()), border=True)
    st.metric("Resolved / closed", int(issues["status"].isin(["resolved", "closed"]).sum()), border=True)
    st.metric("Users", issues["user_id"].nunique(), border=True)

# --- Filters ---
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        status_filter = st.pills("Status", STATUSES, selection_mode="multi", default=STATUSES)
        type_filter = st.pills("Type", ISSUE_TYPES, selection_mode="multi", default=ISSUE_TYPES)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        user_filter = st.multiselect("Users", sorted(issues["username"].unique()), placeholder="All users")
        search = st.text_input("Search titles and descriptions", placeholder="e.g. gateway")

view = issues[issues["status"].isin(status_filter) & issues["issue_type"].isin(type_filter)]
if user_filter:
    view = view[view["username"].isin(user_filter)]
if search:
    text = view["title"] + "\n" + view["issue_description"]
    view = view[text.str.contains(search, case=False, regex=False)]

# --- Issues table (status is editable). Rows are green when closed, red otherwise; Streamlit
# does not style editable columns, so the status shows a colored dot instead. ---
st.subheader(f"Issues ({len(view)} of {len(issues)})")
if view.empty:
    st.info("No issues match these filters.")
    st.stop()

edited = st.data_editor(
    color_rows(view),
    key="issues_editor",
    num_rows="fixed",
    disabled=["title", "username", "user_id", "issue_type", "created_date", "issue_description"],
    column_config={
        "_index": st.column_config.TextColumn("Bug ID", pinned=True),
        "title": st.column_config.TextColumn("Title", width="medium"),
        "username": st.column_config.TextColumn("User"),
        "user_id": st.column_config.TextColumn("User ID"),
        "issue_type": st.column_config.TextColumn("Type"),
        "status": st.column_config.SelectboxColumn("Status", options=STATUSES, required=True, format_func=status_label),
        "created_date": st.column_config.DatetimeColumn("Created", format="YYYY-MM-DD HH:mm"),
        "issue_description": st.column_config.TextColumn("Description", width="large"),
    },
    alt="Support issues from all users, with editable status",
)

changes = edited.loc[edited["status"] != view["status"], "status"]
with st.container(horizontal=True, vertical_alignment="center"):
    save = st.button(
        f"Save {len(changes)} status change(s)" if len(changes) else "Save status changes",
        icon=":material/save:",
        type="primary",
        disabled=changes.empty,
    )
    if not changes.empty:
        st.caption(", ".join(f"{bug_id} → {status}" for bug_id, status in changes.items()))

if save:
    for bug_id, status in changes.items():
        tracker.update_status(bug_id, status)
    st.session_state.pop("issues_editor", None)  # clear pending edits; reload from the database
    st.toast(f"Updated {len(changes)} issue(s).", icon=":material/check_circle:")
    st.rerun()
