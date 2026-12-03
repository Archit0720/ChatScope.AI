import hashlib
import html
import os
import threading
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from streamlit.errors import StreamlitSecretNotFoundError

import helper
import preprocessor
from auth import require_authenticated_user
from rag import (
    ChatRAG,
    KnowledgeBaseRAG,
    delete_knowledge_base,
    list_knowledge_bases,
)


load_dotenv()

st.set_page_config(
    page_title="ChatScope AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_CHAT_FILE_BYTES = 20 * 1024 * 1024
PRIMARY = "#6D28D9"
TEXT = "#F5F0FF"
MUTED = "#B7A9C9"
BORDER = "#352747"
CHART_BLUE = "#A78BFA"
CHART_CYAN = "#67E8F9"

BLUES_SCALE = "Blues"
HEATMAP_SCALE = "Viridis"
USER_SCALE = "Turbo"
WORDS_SCALE = "Tealgrn"

st.html(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 12% 4%, rgba(124, 58, 237, 0.20), transparent 34%),
            radial-gradient(ellipse at 92% 18%, rgba(6, 182, 212, 0.10), transparent 29%),
            linear-gradient(145deg, #090611 0%, #0E0919 52%, #090611 100%);
    }

    @keyframes rise-in {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes glow-breathe {
        0%, 100% { box-shadow: 0 16px 54px rgba(0, 0, 0, 0.34), 0 0 24px rgba(139, 92, 246, 0.12); }
        50% { box-shadow: 0 18px 58px rgba(0, 0, 0, 0.34), 0 0 38px rgba(139, 92, 246, 0.21); }
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: 0.01ms !important;
        }
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.2rem;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(167, 139, 250, 0.30);
        border-radius: 24px;
        background:
            radial-gradient(ellipse at 88% 12%, rgba(6, 182, 212, 0.13), transparent 34%),
            linear-gradient(120deg, rgba(28, 17, 47, 0.98), rgba(15, 12, 31, 0.98) 66%, rgba(17, 26, 43, 0.97));
        animation: rise-in 520ms ease-out both, glow-breathe 7s ease-in-out infinite;
    }

    .hero-badge {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(103, 232, 249, 0.28);
        border-radius: 999px;
        background: rgba(103, 232, 249, 0.08);
        color: #A5F3FC;
        font-size: 0.74rem;
        font-weight: 750;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .hero h1 {
        margin: 0;
        color: #F8F5FF;
        font-size: clamp(2.2rem, 5vw, 3.2rem);
        letter-spacing: -0.035em;
        text-shadow: 0 0 30px rgba(167, 139, 250, 0.22);
    }

    .hero p {
        max-width: 800px;
        margin: 0.65rem 0 0;
        color: #C6B9DA;
        line-height: 1.65;
    }

    .metric-card {
        min-height: 115px;
        padding: 1.2rem 1.25rem;
        border: 1px solid rgba(167, 139, 250, 0.18);
        border-radius: 18px;
        background: linear-gradient(145deg, rgba(27, 18, 43, 0.96), rgba(16, 13, 31, 0.96));
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.20);
        transition: transform 200ms ease, box-shadow 200ms ease, border-color 200ms ease;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(103, 232, 249, 0.54);
        box-shadow: 0 14px 34px rgba(0, 0, 0, 0.32), 0 0 24px rgba(139, 92, 246, 0.19);
    }

    .metric-label {
        color: #C3B6D8;
        font-size: 0.82rem;
        font-weight: 650;
    }

    .metric-value {
        margin-top: 0.32rem;
        color: #C4B5FD;
        font-size: 1.9rem;
        font-weight: 760;
        text-shadow: 0 0 20px rgba(167, 139, 250, 0.22);
    }

    .metric-note {
        margin-top: 0.35rem;
        color: #9D91AF;
        font-size: 0.74rem;
    }

    .answer-card {
        padding: 1.5rem;
        margin-top: 1rem;
        border: 1px solid rgba(167, 139, 250, 0.32);
        border-left: 4px solid #A78BFA;
        border-radius: 17px;
        background:
            radial-gradient(ellipse at 100% 0%, rgba(6, 182, 212, 0.09), transparent 35%),
            linear-gradient(135deg, rgba(27, 18, 43, 0.99), rgba(14, 11, 27, 0.99));
        box-shadow: 0 16px 44px rgba(0, 0, 0, 0.28), 0 0 24px rgba(139, 92, 246, 0.10);
        animation: rise-in 360ms ease-out both;
    }

    .answer-label {
        margin-bottom: 0.65rem;
        color: #A5F3FC;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .answer-body {
        color: #F2ECFC;
        line-height: 1.75;
    }

    .answer-meta {
        margin-top: 1rem;
        padding-top: 0.8rem;
        border-top: 1px solid rgba(167, 139, 250, 0.18);
        color: #B7A9C9;
        font-size: 0.78rem;
    }

    .empty-state {
        padding: 3rem 2rem;
        border: 1px dashed rgba(167, 139, 250, 0.38);
        border-radius: 22px;
        background: linear-gradient(145deg, rgba(23, 15, 37, 0.95), rgba(12, 10, 25, 0.95));
        text-align: center;
        animation: rise-in 450ms ease-out both;
    }

    .st-key-generate-answer button,
    .st-key-build-knowledge-base button {
        min-height: 2.8rem;
        border: 1px solid rgba(196, 181, 253, 0.52);
        background: linear-gradient(105deg, #6D28D9, #7C3AED 55%, #5B21B6);
        box-shadow: 0 7px 24px rgba(109, 40, 217, 0.30);
        transition: transform 180ms ease, box-shadow 180ms ease, filter 180ms ease;
    }

    .st-key-generate-answer button:hover,
    .st-key-build-knowledge-base button:hover {
        transform: translateY(-2px);
        filter: brightness(1.14);
        box-shadow: 0 10px 30px rgba(139, 92, 246, 0.42), 0 0 20px rgba(103, 232, 249, 0.16);
    }

    .st-key-generate-answer button {
        color: #FFFFFF;
        font-weight: 700;
    }

    .st-key-generate-answer button:focus-visible,
    .st-key-build-knowledge-base button:focus-visible,
    .st-key-download-filtered-results button:focus-visible {
        outline: 3px solid rgba(103, 232, 249, 0.75);
        outline-offset: 2px;
    }

    .st-key-download-filtered-results button {
        min-height: 2.6rem;
        border: 1px solid rgba(167, 139, 250, 0.38);
        background: rgba(28, 18, 45, 0.92);
        color: #DDD6FE;
        font-weight: 650;
    }

    .st-key-download-filtered-results button:hover {
        border-color: #A5F3FC;
        box-shadow: 0 0 18px rgba(103, 232, 249, 0.16);
    }
    </style>
    """
)


def metric_card(column, label, value, note):
    column.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-note">{html.escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(figure, height=380):
    figure.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,9,24,0.68)",
        font=dict(color=TEXT, family="Arial, sans-serif", size=12),
        title=dict(font=dict(size=17, color=TEXT), x=0.02),
        hoverlabel=dict(bgcolor="#1A1228", bordercolor=BORDER, font_color=TEXT),
    )
    figure.update_xaxes(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED))
    figure.update_yaxes(gridcolor="#E8EAF1", zeroline=False, tickfont=dict(color=MUTED))
    return figure


class SharedKeyUsageLimiter:
    def __init__(self):
        self._lock = threading.Lock()
        self._day = date.today()
        self._requests_today = 0

    def reserve(self, daily_limit):
        with self._lock:
            today = date.today()
            if today != self._day:
                self._day = today
                self._requests_today = 0

            if self._requests_today >= daily_limit:
                return False

            self._requests_today += 1
            return True

    def requests_today(self):
        with self._lock:
            if date.today() != self._day:
                self._day = date.today()
                self._requests_today = 0
            return self._requests_today


@st.cache_resource
def get_shared_key_limiter():
    return SharedKeyUsageLimiter()


def configured_secret(name, default=""):
    value = os.getenv(name)
    if value:
        return value.strip()

    try:
        return str(st.secrets.get(name, default) or default).strip()
    except StreamlitSecretNotFoundError:
        return default


def configured_limit(name, default):
    value = configured_secret(name, str(default))
    try:
        limit = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive whole number.") from exc

    if limit < 1:
        raise ValueError(f"{name} must be a positive whole number.")
    return limit


def decode_chat(data):
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def build_knowledge_dataframe(
    primary_name,
    primary_bytes,
    extra_files,
    day_first,
    primary_df=None,
):
    uploads = [] if primary_df is not None else [(primary_name, primary_bytes)]
    seen_fingerprints = (
        set()
        if primary_df is not None
        else {hashlib.sha256(primary_bytes).hexdigest()}
    )
    total_bytes = 0 if primary_df is not None else len(primary_bytes)

    for uploaded in extra_files or []:
        contents = uploaded.getvalue()
        if len(contents) > MAX_CHAT_FILE_BYTES:
            raise ValueError(
                f"{uploaded.name} is larger than the 20 MB per-file limit."
            )

        fingerprint = hashlib.sha256(contents).hexdigest()
        if fingerprint not in seen_fingerprints:
            uploads.append((uploaded.name, contents))
            seen_fingerprints.add(fingerprint)
            total_bytes += len(contents)

    frames = [primary_df.copy()] if primary_df is not None else []
    if primary_df is not None:
        total_bytes += sum(
            len(message.encode("utf-8"))
            for message in primary_df["message"].fillna("").astype(str)
        )
        primary_source_count = (
            int(primary_df["source"].nunique())
            if "source" in primary_df
            else 1
        )
    else:
        primary_source_count = 0

    if primary_source_count + len(uploads) > 5:
        raise ValueError("A knowledge base can include up to 5 unique chat exports.")
    if total_bytes > 50 * 1024 * 1024:
        raise ValueError("A knowledge base cannot exceed 50 MB total.")

    for name, contents in uploads:
        parsed = preprocessor.preprocess(decode_chat(contents), day_first=day_first)
        if parsed.empty:
            raise ValueError(f"No messages could be parsed from {name}.")
        parsed["source"] = name
        frames.append(parsed)

    return pd.concat(frames, ignore_index=True)


st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">PRIVATE • EVIDENCE-GROUNDED • BUILT FOR YOUR CHATS</div>
        <h1>ChatScope AI</h1>
        <p>
            Find the signal in your conversations. Explore the patterns, follow the story,
            and ask an AI that shows you exactly where its answers came from.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

authenticated_user = require_authenticated_user(configured_secret)
user_id = authenticated_user["id"]
try:
    saved_knowledge_bases = list_knowledge_bases(user_id)
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

shared_key = configured_secret("GROQ_API_KEY")
shared_session_limit = configured_limit("SHARED_KEY_SESSION_LIMIT", 5)
shared_daily_limit = configured_limit("SHARED_KEY_DAILY_LIMIT", 100)
shared_key_limiter = get_shared_key_limiter()

with st.sidebar:
    st.markdown("## ChatScope AI")
    st.caption("Private analytics with optional Groq intelligence")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload WhatsApp export",
        type=["txt"],
        help="Export the chat without media and upload the TXT file.",
    )

    selected_saved_base = None
    if saved_knowledge_bases:
        selected_saved_base = st.selectbox(
            "Or open a saved knowledge base",
            options=saved_knowledge_bases,
            format_func=lambda item: (
                f"{item['name']} · {item['messages']:,} messages"
            ),
            key="saved_knowledge_base",
            help="Saved knowledge bases remain available across sign-ins.",
        )

    day_first = st.toggle(
        "Use DD/MM/YYYY dates",
        value=True,
        help="Disable this for exports using MM/DD/YYYY dates.",
    )

    st.divider()

    if shared_key:
        key_source = st.radio(
            "AI key",
            ["App-provided key", "Use my own key"],
            horizontal=True,
            help="The app key has fair-use limits; your own key is never stored by the app.",
        )
    else:
        key_source = "Use my own key"
        st.info("Add a Groq key here or configure GROQ_API_KEY for the deployment.")

    if key_source == "Use my own key":
        groq_key = st.text_input(
            "Your Groq API key",
            type="password",
            key="personal_groq_key",
            help="Used only for your requests in this browser session.",
        )
        using_shared_key = False
    else:
        groq_key = shared_key
        using_shared_key = True
        session_calls = int(st.session_state.get("shared_key_calls", 0))
        st.caption(
            f"Shared key allowance: "
            f"{max(0, shared_session_limit - session_calls)}/{shared_session_limit} "
            f"requests left this session."
        )
        st.caption(
            f"Deployment daily cap: "
            f"{max(0, shared_daily_limit - shared_key_limiter.requests_today())}/"
            f"{shared_daily_limit} requests left."
        )

    st.caption(
        "Indexing and retrieval run locally. Only the question and selected evidence are sent to Groq when you ask for an answer."
    )

if uploaded_file is None and selected_saved_base is None:
    st.markdown(
        """
        <div class="empty-state">
            <h2>Upload a conversation to begin</h2>
            <p>
                Upload a WhatsApp TXT export to explore timelines, activity patterns,
                participant contribution, language trends and grounded AI answers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) > MAX_CHAT_FILE_BYTES:
        st.error("This chat export is larger than the 20 MB upload limit.")
        st.stop()

    raw_chat = decode_chat(raw_bytes)
    upload_fingerprint = hashlib.sha256(raw_bytes).hexdigest()
    primary_source_name = uploaded_file.name
    df = preprocessor.preprocess(raw_chat, day_first=day_first)

    if df.empty:
        st.error("No messages were parsed. Check the export format and date setting.")
        with st.expander("Preview uploaded content"):
            st.code(raw_chat[:2500])
        st.stop()
else:
    raw_bytes = b""
    primary_source_name = selected_saved_base["name"]
    upload_fingerprint = f"saved:{selected_saved_base['id']}"
    saved_base_rag_key = (user_id, selected_saved_base["id"])
    if st.session_state.get("saved_base_rag_key") != saved_base_rag_key:
        try:
            st.session_state["saved_base_rag"] = KnowledgeBaseRAG(
                user_id=user_id,
                knowledge_base_id=selected_saved_base["id"],
            )
        except (RuntimeError, ValueError) as exc:
            st.error(f"Could not open this saved knowledge base: {exc}")
            st.stop()
        st.session_state["saved_base_rag_key"] = saved_base_rag_key
    saved_rag = st.session_state["saved_base_rag"]
    df = saved_rag.df.copy()
    dates = pd.to_datetime(df["date"])
    df["date"] = dates
    df["only_date"] = dates.dt.date
    df["year"] = dates.dt.year
    df["month_num"] = dates.dt.month
    df["month"] = dates.dt.month_name()
    df["day"] = dates.dt.day
    df["day_name"] = dates.dt.day_name()
    df["hour"] = dates.dt.hour
    df["minute"] = dates.dt.minute
    df["period"] = df["hour"].map(lambda hour: f"{hour:02d}-{(hour + 1) % 24:02d}")

users = sorted(
    user
    for user in df["user"].dropna().astype(str).unique().tolist()
    if user != "group_notification"
)

with st.sidebar:
    st.divider()
    st.markdown("### Filters")

    selected_user = st.selectbox("Participant", ["Overall"] + users)

    minimum_date = df["only_date"].min()
    maximum_date = df["only_date"].max()

    date_range = st.date_input(
        "Date range",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )

    st.divider()
    st.caption(f"Parsed messages: {len(df):,}")
    st.caption(f"Participants: {len(users):,}")

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = minimum_date, maximum_date

df_view = df[
    (df["only_date"] >= start_date)
    & (df["only_date"] <= end_date)
].copy()

if selected_user == "Overall":
    scoped_df = df_view.copy()
else:
    scoped_df = df_view[df_view["user"] == selected_user].copy()

if scoped_df.empty:
    st.warning("No messages are available for the selected filters.")
    st.stop()

num_messages, num_words, num_media, num_links = helper.fetch_stats(
    selected_user,
    df_view,
)
advanced = helper.get_advanced_stats(selected_user, df_view)

metric_columns = st.columns(4)
metric_card(
    metric_columns[0],
    "Total messages",
    f"{num_messages:,}",
    f"{advanced['average_messages_per_day']} per active day",
)
metric_card(
    metric_columns[1],
    "Total words",
    f"{num_words:,}",
    f"{advanced['average_words_per_message']} words per message",
)
metric_card(
    metric_columns[2],
    "Active days",
    f"{advanced['active_days']:,}",
    f"Peak weekday: {advanced['most_active_day']}",
)
metric_card(
    metric_columns[3],
    "Shared content",
    f"{num_media + num_links:,}",
    f"{num_media:,} media and {num_links:,} links",
)

st.write("")

overview_tab, participants_tab, language_tab, explorer_tab, ai_tab = st.tabs(
    ["Overview", "Participants", "Language", "Message Explorer", "Ask AI"]
)

with overview_tab:
    monthly = helper.monthly_timeline(selected_user, df_view)
    daily = helper.daily_timeline(selected_user, df_view)

    left, right = st.columns(2)

    with left:
        if not monthly.empty:
            figure = px.area(
            monthly,
            x="time",
            y="message",
            title="Monthly Message Trend",
            labels={"time": "Month", "message": "Messages"},
            color_discrete_sequence=[CHART_BLUE],
)
            figure.update_traces(
                line=dict(color=PRIMARY, width=2.5),
                fillcolor="rgba(139, 92, 246, 0.16)",
                hovertemplate="<b>%{x}</b><br>Messages: %{y:,}<extra></extra>",
            )
            st.plotly_chart(
                style_chart(figure),
                width="stretch",
                alt="Monthly message volume across the selected period",
            )

    with right:
        if not daily.empty:
            figure = px.line(
                daily,
                x="only_date",
                y="message",
                title="Daily conversation activity",
                labels={"only_date": "Date", "message": "Messages"},
                color_discrete_sequence=[CHART_CYAN],
            )
            figure.update_traces(
                line=dict(
                    width=3,
                    color=CHART_CYAN
                ),
                hovertemplate="<b>%{x}</b><br>Messages: %{y:,}<extra></extra>",
            )
            st.plotly_chart(
                style_chart(figure),
                width="stretch",
                alt="Daily message counts across the selected period",
            )

    weekday = (
        helper.week_activity_map(selected_user, df_view)
        .rename_axis("day")
        .reset_index(name="messages")
    )
    hourly = helper.hourly_timeline(selected_user, df_view)

    left, right = st.columns(2)

    with left:
        figure = px.bar(
            weekday,
            x="day",
            y="messages",
            title="Activity by weekday",
            color="messages",
            color_continuous_scale=BLUES_SCALE,
        )
        figure.update_layout(coloraxis_showscale=False)
        st.plotly_chart(
            style_chart(figure),
            width="stretch",
            alt="Message activity by weekday",
        )

    with right:
        figure = px.bar(
            hourly,
            x="time",
            y="messages",
            title="Activity by hour",
            color="messages",
            color_continuous_scale="Viridis",
        )
        figure.update_layout(coloraxis_showscale=False)
        st.plotly_chart(
            style_chart(figure),
            width="stretch",
            alt="Message activity by hour of day",
        )

    heatmap = helper.activity_heatmap(selected_user, df_view)
    if not heatmap.empty:
        figure = go.Figure(
            data=go.Heatmap(
                z=heatmap.values,
                x=heatmap.columns,
                y=heatmap.index,
                colorscale=HEATMAP_SCALE,
                hovertemplate=(
                    "<b>%{y}</b><br>Period: %{x}<br>Messages: %{z:,}<extra></extra>"
                ),
                colorbar=dict(title="Messages", thickness=12),
            )
        )
        figure.update_layout(title="Weekly activity heatmap")
        st.plotly_chart(
            style_chart(figure, height=430),
            width="stretch",
            alt="Message activity by weekday and hour",
        )

    busiest_day, busiest_count = helper.busiest_date(selected_user, df_view)
    streak = helper.conversation_streak(scoped_df)

    insight_columns = st.columns(3)
    metric_card(
        insight_columns[0],
        "Most active date",
        str(busiest_day) if busiest_day else "No data",
        f"{busiest_count:,} messages",
    )
    metric_card(
        insight_columns[1],
        "Longest active streak",
        f"{streak:,} days",
        "Consecutive days with messages",
    )
    metric_card(
        insight_columns[2],
        "Most active hour",
        advanced["most_active_hour"],
        "Most frequently active period",
    )

with participants_tab:
    if selected_user != "Overall":
        st.info("Select Overall in the sidebar to compare all participants.")
    else:
        participant_df = helper.participant_activity(df_view)

        if participant_df.empty:
            st.info("No participant activity is available.")
        else:
            chart_data = participant_df.head(12).sort_values("messages")
            figure = px.bar(
                chart_data,
                x="messages",
                y="participant",
                orientation="h",
                title="Most active participants",
                color="messages",
                color_continuous_scale=USER_SCALE,
                custom_data=["contribution_percent", "active_days", "words"],
            )
            figure.update_layout(coloraxis_showscale=False)
            figure.update_traces(
                hovertemplate=(
                    "<b>%{y}</b><br>Messages: %{x:,}<br>"
                    "Contribution: %{customdata[0]:.2f}%<br>"
                    "Active days: %{customdata[1]:,}<br>"
                    "Words: %{customdata[2]:,}<extra></extra>"
                )
            )
            st.plotly_chart(
                style_chart(figure, height=500),
                width="stretch",
                alt="Most active participants ranked by message count",
            )

            display_df = participant_df.rename(
                columns={
                    "participant": "Participant",
                    "messages": "Messages",
                    "words": "Words",
                    "active_days": "Active days",
                    "contribution_percent": "Contribution %",
                }
            )
            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True,
                alt="Message, word, and active-day totals for each participant",
            )

with language_tab:
    common_words = helper.most_common_words(selected_user, df_view, limit=25)
    left, right = st.columns([1.15, 1])

    with left:
        if common_words.empty:
            st.info("Not enough meaningful text is available for word analysis.")
        else:
            chart_data = common_words.sort_values("count")
            figure = px.bar(
                chart_data,
                x="count",
                y="word",
                orientation="h",
                title="Most frequently used meaningful words",
                color="count",
                color_continuous_scale=WORDS_SCALE,
            )
            figure.update_layout(coloraxis_showscale=False)
            st.plotly_chart(
                style_chart(figure, height=620),
                width="stretch",
                alt="Most frequently used meaningful words",
            )

    with right:
        wordcloud = helper.create_wordcloud(selected_user, df_view)
        if wordcloud is None:
            st.info("Not enough meaningful text is available for a word cloud.")
        else:
            st.markdown("### Conversation word cloud")
            st.image(
                wordcloud.to_array(),
                width="stretch",
                alt="Word cloud showing frequently used meaningful words",
            )
            st.caption("Common filler words, links and media notifications are excluded.")

with explorer_tab:
    control_columns = st.columns([2.2, 1, 1])

    with control_columns[0]:
        search_query = st.text_input(
            "Search text",
            placeholder="Search a participant, topic, phrase or keyword",
        )

    with control_columns[1]:
        sort_order = st.selectbox("Sort order", ["Newest first", "Oldest first"])

    with control_columns[2]:
        message_type = st.selectbox(
            "Message type",
            ["All messages", "Text only", "Links", "Media"],
        )

    results = scoped_df.copy()
    results["message"] = results["message"].fillna("").astype(str)
    results["user"] = results["user"].fillna("").astype(str)

    if search_query.strip():
        term = search_query.strip()
        results = results[
            results["message"].str.contains(term, case=False, na=False, regex=False)
            | results["user"].str.contains(term, case=False, na=False, regex=False)
        ]

    if message_type == "Links":
        results = results[
            results["message"].apply(
                lambda value: bool(helper.URL_PATTERN.search(str(value)))
            )
        ]
    elif message_type == "Media":
        results = results[results["message"].apply(helper._is_media_message)]
    elif message_type == "Text only":
        results = results[~results["message"].apply(helper._is_media_message)]
        results = results[
            ~results["message"].apply(
                lambda value: bool(helper.URL_PATTERN.search(str(value)))
            )
        ]

    results = results.sort_values(
        "date",
        ascending=(sort_order == "Oldest first"),
    )

    st.caption(f"Showing {len(results):,} matching messages")

    display_results = results[["date", "user", "message"]].rename(
        columns={
            "date": "Date and time",
            "user": "Participant",
            "message": "Message",
        }
    )

    st.dataframe(
        display_results,
        width="stretch",
        hide_index=True,
        height=520,
        alt="Messages matching the selected participant, date, and search filters",
    )

    st.download_button(
        label="Download filtered results",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="chatscope_filtered_messages.csv",
        mime="text/csv",
        width="stretch",
        key="download-filtered-results",
    )

with ai_tab:
    st.markdown("## Ask AI")
    st.caption(
        "Choose a quick answer from the current chat, or create a reusable knowledge base from several exports."
    )

    answer_mode = st.radio(
        "How do you want to use your chats?",
        ["Ask this chat", "Create a knowledge base"],
        horizontal=True,
        key="rag_answer_mode",
        help=(
            "Ask this chat indexes the current filtered conversation when you ask. "
            "A knowledge base combines multiple exports for questions across chats."
        ),
    )

    if answer_mode == "Ask this chat":
        with st.container(border=True):
            st.markdown("### Quick chat Q&A")
            st.write(
                "Ask about the conversation you uploaded. ChatScope quickly finds relevant "
                "messages locally without loading an embedding model, then Groq answers with citations."
            )
        selected_rag_key = (
            "chat",
            upload_fingerprint,
            day_first,
            selected_user,
            str(start_date),
            str(end_date),
        )
        knowledge_ready = True
    else:
        with st.container(border=True):
            st.markdown("### Your saved knowledge bases")
            st.write(
                "Saved bases are stored in Supabase and linked to your signed-in "
                "account. Select one to ask questions again in a later session."
            )

        selected_knowledge_base = None
        if saved_knowledge_bases:
            selected_knowledge_base = st.selectbox(
                "Select a knowledge base",
                options=saved_knowledge_bases,
                format_func=lambda item: (
                    f"{item['name']} · {item['messages']:,} messages · "
                    f"{len(item['sources'])} export(s)"
                ),
                key="knowledge-base-select",
            )
            st.caption(
                "Sources: " + ", ".join(selected_knowledge_base["sources"])
            )
            confirm_delete = st.checkbox(
                "I understand this permanently deletes the selected knowledge base.",
                key="confirm-delete-knowledge-base",
            )
            if st.button(
                "Delete selected knowledge base",
                disabled=not confirm_delete,
                key="delete-knowledge-base",
            ):
                try:
                    delete_knowledge_base(user_id, selected_knowledge_base["id"])
                except (RuntimeError, ValueError) as exc:
                    st.error(f"Could not delete the knowledge base: {exc}")
                    st.stop()
                if st.session_state.get("saved_base_rag_key") == (
                    user_id,
                    selected_knowledge_base["id"],
                ):
                    st.session_state.pop("saved_base_rag", None)
                    st.session_state.pop("saved_base_rag_key", None)
                st.session_state.pop("knowledge_base_rag", None)
                st.session_state.pop("knowledge_base_rag_key", None)
                st.rerun()
        else:
            st.info("You have no saved knowledge bases yet.")

        with st.expander("Create a new knowledge base", expanded=not saved_knowledge_bases):
            knowledge_name = st.text_input(
                "Knowledge base name",
                value="My conversations",
                max_chars=60,
                key="knowledge_base_name",
            )
            extra_chat_files = st.file_uploader(
                "Add more chat exports (optional)",
                type=["txt"],
                accept_multiple_files=True,
                key="knowledge_base_uploads",
                help="The current chat or selected saved base is included automatically. Add up to 4 more exports.",
            )
            build_knowledge_base = st.button(
                "Build and save knowledge base",
                type="primary",
                width="stretch",
                disabled=uploaded_file is None and selected_saved_base is None,
                key="build-knowledge-base",
            )

            if uploaded_file is None and selected_saved_base is None:
                st.caption("Upload a chat export in the sidebar to create a saved base.")

            if build_knowledge_base:
                if not knowledge_name.strip():
                    st.error("Give your knowledge base a name before building it.")
                elif len(extra_chat_files or []) > 4:
                    st.error("A knowledge base can include the current base and up to 4 more exports.")
                else:
                    build_status = None
                    try:
                        with st.status(
                            "Creating your persistent knowledge base...",
                            expanded=True,
                        ) as build_status:
                            build_status.write("Reading and combining the chat exports...")
                            primary_df = (
                                None
                                if uploaded_file is not None
                                else saved_rag.df
                            )
                            knowledge_df = build_knowledge_dataframe(
                                primary_source_name,
                                raw_bytes,
                                extra_chat_files,
                                day_first,
                                primary_df=primary_df,
                            )
                            build_status.write(
                                f"Embedding {len(knowledge_df):,} messages locally and saving them to Supabase..."
                            )
                            knowledge_rag = KnowledgeBaseRAG(
                                knowledge_df,
                                user_id=user_id,
                                display_name=knowledge_name.strip(),
                            )
                            st.session_state["knowledge_base_rag"] = knowledge_rag
                            st.session_state["knowledge_base_rag_key"] = (
                                knowledge_rag.knowledge_base_id
                            )
                            build_status.update(
                                label="Knowledge base saved",
                                state="complete",
                                expanded=False,
                            )
                        st.rerun()
                    except (UnicodeDecodeError, ValueError, RuntimeError) as exc:
                        if build_status:
                            build_status.update(
                                label="Knowledge base could not be saved",
                                state="error",
                                expanded=False,
                            )
                        st.error(str(exc))

        knowledge_ready = selected_knowledge_base is not None
        selected_rag_key = (
            "knowledge-base",
            user_id,
            selected_knowledge_base["id"] if selected_knowledge_base else None,
        )
        if knowledge_ready:
            st.success(
                f"**{selected_knowledge_base['name']}** is saved · "
                f"{selected_knowledge_base['messages']:,} messages · "
                f"{len(selected_knowledge_base['sources'])} chat export(s)"
            )

    question = st.text_area(
        "Your question",
        placeholder="Try: What plans did we make for Friday?",
        height=125,
        max_chars=2_000,
    )

    ai_controls = st.columns([1, 1, 1.5, 1.7])

    with ai_controls[0]:
        evidence_depth = st.slider(
            "Evidence depth",
            min_value=5,
            max_value=20,
            value=10,
        )

    with ai_controls[1]:
        context_window = st.slider(
            "Context window",
            min_value=0,
            max_value=3,
            value=1,
        )

    with ai_controls[2]:
        model_name = st.selectbox(
            "Groq model",
            options=ChatRAG.PREFERRED_MODELS,
            index=0,
            help="If Groq has retired a model, select another available model.",
        )

    with ai_controls[3]:
        st.write("")
        st.write("")
        generate_answer = st.button(
            "Find answer in chat" if answer_mode == "Ask this chat" else "Ask this knowledge base",
            type="primary",
            width="stretch",
            key="generate-answer",
        )

    if generate_answer:
        if not question.strip():
            st.warning("Enter a question before generating an answer.")
        elif not knowledge_ready:
            st.warning("Build the knowledge base first, then ask your question.")
        elif not groq_key.strip():
            st.warning("Select the app key or add your own Groq API key in the sidebar.")
        elif (
            using_shared_key
            and int(st.session_state.get("shared_key_calls", 0))
            >= shared_session_limit
        ):
            st.warning(
                "The shared-key session allowance is used up. Switch to your own Groq key in the sidebar."
            )
        elif using_shared_key and (
            shared_key_limiter.requests_today() >= shared_daily_limit
        ):
            st.warning(
                "The deployment's shared-key daily cap has been reached. Switch to your own Groq key."
            )
        else:
            status = None
            try:
                with st.status(
                    "Searching your private conversation...",
                    expanded=True,
                ) as status:
                    if answer_mode == "Create a knowledge base":
                        if (
                            st.session_state.get("knowledge_base_rag_key")
                            != selected_knowledge_base["id"]
                        ):
                            status.write("Opening your saved knowledge base...")
                            st.session_state["knowledge_base_rag"] = (
                                KnowledgeBaseRAG(
                                    user_id=user_id,
                                    knowledge_base_id=selected_knowledge_base["id"],
                                )
                            )
                            st.session_state["knowledge_base_rag_key"] = (
                                selected_knowledge_base["id"]
                            )
                        rag = st.session_state["knowledge_base_rag"]
                    else:
                        if (
                            st.session_state.get("chat_tfidf_rag_key")
                            != selected_rag_key
                        ):
                            status.write("Preparing lightweight local chat search...")
                            st.session_state["chat_tfidf_rag"] = ChatRAG(scoped_df)
                            st.session_state["chat_tfidf_rag_key"] = selected_rag_key
                        rag = st.session_state["chat_tfidf_rag"]

                    status.write("Finding supporting messages...")
                    contexts = rag.retrieve(
                        question=question,
                        top_k=evidence_depth,
                        context_window=context_window,
                    )

                    if not contexts:
                        status.update(
                            label="No supporting evidence found",
                            state="complete",
                            expanded=False,
                        )
                        st.info(
                            "No supporting messages were found in this chat and filter range."
                        )
                    else:
                        if using_shared_key:
                            if not shared_key_limiter.reserve(shared_daily_limit):
                                status.update(
                                    label="Shared-key daily cap reached",
                                    state="complete",
                                    expanded=False,
                                )
                                st.warning(
                                    "The deployment's shared-key daily cap has been reached. Switch to your own Groq key."
                                )
                                st.stop()
                            st.session_state["shared_key_calls"] = (
                                int(st.session_state.get("shared_key_calls", 0)) + 1
                            )

                        status.write("Generating a cited answer with Groq...")
                        result = rag.answer(
                            question=question,
                            contexts=contexts,
                            api_key=groq_key,
                            model=model_name,
                        )
                        status.update(
                            label="Grounded answer ready",
                            state="complete",
                            expanded=False,
                        )

                        answer_text = result["answer"]
                        evidence_count = result["evidence_count"]
                        safe_answer = html.escape(answer_text).replace("\n", "<br>")
                        safe_model = html.escape(str(result["model"]))

                        st.markdown(
                            f"""
                            <div class="answer-card">
                                <div class="answer-label">Grounded answer</div>
                                <div class="answer-body">{safe_answer}</div>
                                <div class="answer-meta">
                                    Model: {safe_model} &nbsp;·&nbsp;
                                    Evidence messages: {evidence_count}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        with st.expander("View supporting evidence", expanded=False):
                            for number, item in enumerate(contexts, start=1):
                                if item["direct_mention"]:
                                    relevance = "direct name match"
                                elif item["score"] is None:
                                    relevance = "conversation context"
                                else:
                                    relevance = (
                                        f"relevance {float(item['score']):.0%}"
                                    )
                                st.markdown(
                                    f"**[{number}] {item['date']} · {item['user']}** "
                                    f"· {html.escape(item.get('source', 'Uploaded chat'))} "
                                    f"· {relevance}"
                                )
                                st.write(item["message"])
                                if number < len(contexts):
                                    st.divider()

            except RateLimitError:
                if status:
                    status.update(
                        label="Groq rate limit reached",
                        state="error",
                        expanded=False,
                    )
                if using_shared_key:
                    st.error(
                        "Groq has rate-limited the app key. Switch to your own Groq key in the sidebar, or try again later."
                    )
                else:
                    st.error(
                        "Groq has rate-limited your key. Check your Groq account limits and try again later."
                    )
            except AuthenticationError:
                if status:
                    status.update(
                        label="Groq rejected the API key",
                        state="error",
                        expanded=False,
                    )
                st.error(
                    "Groq rejected this API key. Check the key or switch key sources in the sidebar."
                )
            except APIConnectionError:
                if status:
                    status.update(
                        label="Could not connect to Groq",
                        state="error",
                        expanded=False,
                    )
                st.error(
                    "Could not connect to Groq. Check your connection and try again."
                )
            except APIStatusError as exc:
                if status:
                    status.update(
                        label=f"Groq returned HTTP {exc.status_code}",
                        state="error",
                        expanded=False,
                    )
                st.error(
                    f"Groq returned HTTP {exc.status_code}. Check the selected model and key access."
                )
            except ValueError as exc:
                if status:
                    status.update(
                        label="Could not prepare chat search",
                        state="error",
                        expanded=False,
                    )
                st.error(str(exc))
            except RuntimeError as exc:
                if status:
                    status.update(
                        label="Local retrieval failed",
                        state="error",
                        expanded=False,
                    )
                st.error(str(exc))

st.write("")
st.divider()
st.caption(
    "ChatScope AI · Local conversation analytics with evidence-grounded Groq intelligence"
)
