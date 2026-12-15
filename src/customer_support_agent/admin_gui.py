"""Admin GUI: every user's support issues, and the support agent's knowledge base.

- Issues: filter by status, type, user or text, and change an issue's status.
- Knowledge base: add PDF/TXT/MD files (embedded and appended to the Chroma collection)
  or remove them.

Login goes through the auth API (auth_api.py, must be running): each admin has their own
bcrypt-hashed password in Supabase app_users, and role = 'admin' (sql/app_users_add_role.sql).

Run with:
    python -m uv run streamlit run src/customer_support_agent/admin_gui.py --server.port 8502
"""

import pandas as pd
import streamlit as st

from customer_support_agent.auth_client import log_out, require_login
from customer_support_agent.chroma_knowledge_base import ChromaFAQKnowledgeBase
from customer_support_agent.issue_tracker import IssueTracker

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
def get_kb() -> ChromaFAQKnowledgeBase:
    """The support agent's knowledge base. No re-ranker: the admin app only adds and removes
    files; the embedding model loads when the first file is added."""
    return ChromaFAQKnowledgeBase(rerank_model=None)


def load_issues() -> pd.DataFrame:
    """All issues, newest first, indexed by bug ID (so edits follow the issue, not the row)."""
    rows = tracker.list_all_issues()
    columns = ["bug_id", "user_id", "issue_type", "status", "created_date", "issue_description"]
    df = pd.DataFrame(rows, columns=columns)
    df["created_date"] = pd.to_datetime(df["created_date"], utc=True).dt.tz_convert(None)
    return df.set_index("bug_id")


st.title(":material/admin_panel_settings: Support admin")
view_choice = st.segmented_control(
    "View",
    [":material/bug_report: Issues", ":material/menu_book: Knowledge base"],
    default=":material/bug_report: Issues",
    key="admin_view",
    label_visibility="collapsed",
)

# --- Knowledge base: add or remove files the support agent searches ---
if view_choice == ":material/menu_book: Knowledge base":
    st.caption(
        "Files the support agent searches for answers. New files are embedded and added "
        "without rebuilding the rest; the chat app picks them up on its next search."
    )
    kb = get_kb()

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

    sources = kb.sources()
    added_names = {path.name for path in kb.added_files()}
    with st.container(horizontal=True):
        st.metric("Files", len(sources), border=True)
        st.metric("Chunks", sum(sources.values()), border=True)

    st.subheader("Files")
    for name, chunks in sorted(sources.items()):
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.markdown(f":material/description: **{name}**")
            st.caption(f"{chunks} chunks · {'added' if name in added_names else 'built-in FAQ'}")
            if name in added_names and st.button(
                "Remove", icon=":material/delete:", key=f"remove_{name}", help=f"Remove {name} and its chunks"
            ):
                removed = kb.remove_file(name)
                st.toast(f"Removed {name} ({removed} chunks).", icon=":material/delete:")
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
        user_filter = st.multiselect("Users", sorted(issues["user_id"].unique()), placeholder="All users")
        search = st.text_input("Search descriptions", placeholder="e.g. gateway")

view = issues[issues["status"].isin(status_filter) & issues["issue_type"].isin(type_filter)]
if user_filter:
    view = view[view["user_id"].isin(user_filter)]
if search:
    view = view[view["issue_description"].str.contains(search, case=False, regex=False)]

# --- Issues table (status is editable) ---
st.subheader(f"Issues ({len(view)} of {len(issues)})")
if view.empty:
    st.info("No issues match these filters.")
    st.stop()

edited = st.data_editor(
    view,
    key="issues_editor",
    num_rows="fixed",
    disabled=["user_id", "issue_type", "created_date", "issue_description"],
    column_config={
        "_index": st.column_config.TextColumn("Bug ID", pinned=True),
        "user_id": st.column_config.TextColumn("User"),
        "issue_type": st.column_config.TextColumn("Type"),
        "status": st.column_config.SelectboxColumn("Status", options=STATUSES, required=True),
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
