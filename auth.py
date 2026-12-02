import httpx
import streamlit as st
from supabase import create_client
from supabase_auth.errors import AuthApiError


def _clear_auth_state():
    st.session_state.clear()


def _store_authenticated_user(client, user):
    st.session_state["supabase_client"] = client
    st.session_state["authenticated_user"] = {
        "id": str(user.id),
        "email": str(user.email or ""),
    }


def require_authenticated_user(configured_secret):
    supabase_url = configured_secret("SUPABASE_URL")
    supabase_anon_key = configured_secret("SUPABASE_ANON_KEY")
    if not supabase_url or not supabase_anon_key:
        st.error(
            "Authentication is not configured. Set SUPABASE_URL and "
            "SUPABASE_ANON_KEY in your local .env or deployment environment."
        )
        st.stop()

    client = st.session_state.get("supabase_client")
    user = st.session_state.get("authenticated_user")
    if client and user:
        try:
            response = client.auth.get_user()
        except AuthApiError:
            _clear_auth_state()
            st.warning("Your sign-in expired. Please sign in again.")
        except httpx.HTTPError:
            st.error("Could not verify your sign-in with Supabase. Try again.")
            st.stop()
        else:
            verified_user = response.user
            if verified_user and str(verified_user.id) == user["id"]:
                st.sidebar.caption(f"Signed in as {user['email']}")
                if st.sidebar.button("Sign out", key="supabase-sign-out"):
                    try:
                        client.auth.sign_out()
                    except (AuthApiError, httpx.HTTPError):
                        _clear_auth_state()
                        st.error(
                            "Could not finish signing out with Supabase. "
                            "Local app data was cleared; reload before signing in again."
                        )
                        st.stop()
                    _clear_auth_state()
                    st.rerun()
                return user

            _clear_auth_state()
            st.warning("Your sign-in is no longer valid. Please sign in again.")

    st.markdown("## Sign in to ChatScope AI")
    st.caption("Your saved knowledge bases are private to your account.")
    account_action = st.radio(
        "Account action",
        ["Sign in", "Create account"],
        horizontal=True,
        label_visibility="collapsed",
        key="auth-account-action",
    )
    with st.form("supabase-auth-form"):
        email = st.text_input("Email", key="auth-email")
        password = st.text_input(
            "Password",
            type="password",
            key="auth-password",
            max_chars=128,
        )
        submitted = st.form_submit_button(
            account_action,
            type="primary",
            width="stretch",
        )

    if submitted:
        if not email.strip() or not password:
            st.warning("Enter your email and password.")
        else:
            client = create_client(supabase_url, supabase_anon_key)
            try:
                if account_action == "Create account":
                    response = client.auth.sign_up(
                        {
                            "email": email.strip(),
                            "password": password,
                        }
                    )
                else:
                    response = client.auth.sign_in_with_password(
                        {
                            "email": email.strip(),
                            "password": password,
                        }
                    )
            except AuthApiError as exc:
                st.error(exc.message)
            except httpx.HTTPError:
                st.error("Could not connect to Supabase. Check your connection.")
            else:
                if response.session and response.user:
                    _store_authenticated_user(client, response.user)
                    st.rerun()
                elif account_action == "Create account":
                    st.success(
                        "Account created. Check your email to confirm the address, "
                        "then sign in."
                    )
                else:
                    st.error("Supabase did not return a signed-in session.")

    st.stop()
