"""Login for the Streamlit apps through the auth API (auth_api.py: POST /auth/login, /auth/users).

Passwords are checked by the API against bcrypt hashes in the Supabase app_users table, and
the API returns each user's role ('customer' or 'admin', column app_users.role).

Usage at the top of an app, after st.set_page_config():

    username = require_login()                  # any user; with a "Create account" tab
    username = require_login(admins_only=True)  # only users whose role is 'admin'

The API must be running (default http://127.0.0.1:8000, override with AUTH_API_URL in .env):
    python -m uv run uvicorn customer_support_agent.auth_api:app --port 8000
"""

import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

AUTH_API_URL = os.getenv("AUTH_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _call_auth_api(path: str, payload: dict) -> httpx.Response | None:
    """POST to the auth API; show an error and return None if it can't be reached."""
    try:
        return httpx.post(f"{AUTH_API_URL}{path}", json=payload, timeout=10)
    except httpx.HTTPError:
        st.error(f"Could not reach the login API at {AUTH_API_URL}. Is it running?")
        return None


def _api_error_message(response: httpx.Response) -> str:
    """Turn the API's error response into a readable message."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, list):  # validation errors (422): one entry per invalid field
        return " ".join(
            f"{err['loc'][-1].capitalize()}: {err['msg'].removeprefix('Value error, ')}." for err in detail
        )
    return detail or f"The API returned status {response.status_code}."


def _log_in(username: str, role: str) -> None:
    st.session_state.auth_username = username
    st.session_state.auth_role = role
    st.rerun()


def log_out() -> None:
    """Forget the login and everything else in this browser session."""
    st.session_state.clear()


def current_role() -> str | None:
    """The logged-in user's role ('customer' or 'admin'), or None when logged out."""
    return st.session_state.get("auth_role")


def _login_form() -> None:
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", icon=":material/login:", type="primary", width="stretch")

    if submitted:
        response = _call_auth_api("/auth/login", {"username": username.strip(), "password": password})
        if response is None:
            return
        if response.status_code == 200:
            user = response.json()
            # An API without the role column/field yet: treat everyone as a customer.
            _log_in(user["username"], user.get("role", "customer"))
        elif response.status_code == 401:
            st.error("Incorrect username or password.")
        else:
            st.error(f"Login failed: {_api_error_message(response)}")


def _create_account_form() -> None:
    with st.form("create_account_form"):
        username = st.text_input("Username", help="3–50 characters: letters, digits, dot, dash or underscore.")
        password = st.text_input("Password", type="password", help="At least 8 characters.")
        confirm = st.text_input("Repeat password", type="password")
        submitted = st.form_submit_button("Create account", icon=":material/person_add:", width="stretch")

    if submitted:
        if password != confirm:
            st.error("The passwords do not match.")
            return
        response = _call_auth_api("/auth/users", {"username": username.strip(), "password": password})
        if response is None:
            return
        if response.status_code == 201:
            _log_in(response.json()["username"], "customer")  # new accounts are always customers
        elif response.status_code == 409:
            st.error("That username is already taken. Choose another one.")
        else:
            st.error(f"Could not create the account. {_api_error_message(response)}")


def require_login(title: str = "Log in", allow_signup: bool = True, admins_only: bool = False) -> str:
    """Return the logged-in username; otherwise show the login page and stop the script.

    admins_only=True: no sign-up, and a logged-in user without the 'admin' role is turned away.
    """
    username = st.session_state.get("auth_username")

    if username and admins_only and current_role() != "admin":
        st.title(title)
        st.error(f"**{username}** is not an admin. An admin account is needed for this page.")
        st.button("Log out", icon=":material/logout:", on_click=log_out)
        st.stop()

    if username:
        return username

    st.title(title)
    if allow_signup and not admins_only:
        login_tab, create_tab = st.tabs([":material/login: Log in", ":material/person_add: Create account"])
        with login_tab:
            _login_form()
        with create_tab:
            _create_account_form()
    else:
        _login_form()
    st.stop()
