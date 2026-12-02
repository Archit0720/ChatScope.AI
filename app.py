import hashlib
import html
import os
import threading
from datetime import date

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from streamlit.errors import StreamlitSecretNotFoundError

import helper
import preprocessor
from rag import ChatRAG


load_dotenv()

st.set_page_config(
    page_title="ChatScope AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_CHAT_FILE_BYTES = 20 * 1024 * 1024
PRIMARY = "#6D28D9"
TEXT = "#251B36"
MUTED = "#746B82"
BORDER = "#E9E3F1"
CHART_BLUE = "#2563EB"
CHART_CYAN = "#06B6D4"

BLUES_SCALE = "Blues"
HEATMAP_SCALE = "Viridis"
USER_SCALE = "Turbo"
WORDS_SCALE = "Tealgrn"

st.html(
    """
    <style>
    @keyframes rise-in {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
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
        padding: 2rem 2.2rem;
        margin-bottom: 1.25rem;
        border: 1px solid #E6DDF5;
        border-radius: 24px;
        background: linear-gradient(125deg, #FFFFFF 0%, #F8F4FF 60%, #EFE7FF 100%);
        box-shadow: 0 12px 35px rgba(64, 38, 101, 0.07);
        animation: rise-in 450ms ease-out both;
    }

    .hero-badge {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        margin-bottom: 0.75rem;
        border: 1px solid #DDCFFA;
        border-radius: 999px;
        background: #F1EAFF;
        color: #6D28D9;
        font-size: 0.74rem;
        font-weight: 750;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .hero h1 {
        margin: 0;
        color: #321A50;
        font-size: 2.35rem;
        letter-spacing: -0.035em;
    }

    .hero p {
        max-width: 800px;
        margin: 0.65rem 0 0;
        color: #746B82;
        line-height: 1.65;
    }

    .metric-card {
        min-height: 115px;
        padding: 1.2rem 1.25rem;
        border: 1px solid #E9E3F1;
        border-radius: 18px;
        background: #FFFFFF;
        box-shadow: 0 7px 22px rgba(55, 31, 84, 0.045);
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        border-color: #B9A1EF;
        box-shadow: 0 12px 30px rgba(109, 40, 217, 0.12), 0 0 18px rgba(6, 182, 212, 0.08);
    }

    .metric-label {
        color: #766D84;
        font-size: 0.82rem;
        font-weight: 650;
    }

    .metric-value {
        margin-top: 0.32rem;
        color: #5B21B6;
        font-size: 1.9rem;
        font-weight: 760;
    }

    .metric-note {
        margin-top: 0.35rem;
        color: #958CA1;
        font-size: 0.74rem;
    }

    .answer-card {
        padding: 1.5rem;
        margin-top: 1rem;
        border: 1px solid #DACBF5;
        border-left: 5px solid #6D28D9;
        border-radius: 17px;
        background: linear-gradient(135deg, #FFFFFF, #F9F6FF);
        box-shadow: 0 9px 28px rgba(68, 38, 110, 0.07), 0 0 22px rgba(109, 40, 217, 0.08);
        animation: rise-in 320ms ease-out both;
    }

    .answer-label {
        margin-bottom: 0.65rem;
        color: #6D28D9;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .answer-body {
        color: #2C2139;
        line-height: 1.75;
    }

    .answer-meta {
        margin-top: 1rem;
        padding-top: 0.8rem;
        border-top: 1px solid #E9E3F1;
        color: #7A7087;
        font-size: 0.78rem;
    }

    .empty-state {
        padding: 3rem 2rem;
        border: 1px dashed #D8CDE8;
        border-radius: 22px;
        background: #FFFFFF;
        text-align: center;
    }

    .st-key-generate-answer button {
        min-height: 2.7rem;
        border: 1px solid #6D28D9;
        border-radius: 11px;
        background: #6D28D9;
        color: #FFFFFF;
        font-weight: 680;
        transition:
            transform 160ms ease,
            box-shadow 160ms ease,
            background 160ms ease;
    }

    .st-key-generate-answer button:hover {
        transform: translateY(-1px);
        border-color: #5B21B6;
        background: #5B21B6;
        color: #FFFFFF;
        box-shadow: 0 5px 18px rgba(109, 40, 217, 0.28);
    }

    .st-key-generate-answer button:focus-visible,
    .st-key-download-filtered-results button:focus-visible {
        outline: 3px solid rgba(6, 182, 212, 0.55);
        outline-offset: 2px;
    }

    .st-key-download-filtered-results button {
        min-height: 2.6rem;
        border: 1px solid #D5C7ED;
        border-radius: 11px;
        background: #FFFFFF;
        color: #6D28D9;
        font-weight: 650;
    }

    .st-key-download-filtered-results button:hover {
        border-color: #B9A1EF;
        box-shadow: 0 0 16px rgba(109, 40, 217, 0.12);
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
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFC",
        font=dict(color=TEXT, family="Arial, sans-serif", size=12),
        title=dict(font=dict(size=17, color=TEXT), x=0.02),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDER, font_color=TEXT),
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


st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">Conversation intelligence</div>
        <h1>ChatScope AI</h1>
        <p>
            Explore WhatsApp conversations through interactive analytics,
            participant insights, searchable messages and evidence-grounded AI answers.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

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

if uploaded_file is None:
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

raw_bytes = uploaded_file.getvalue()
if len(raw_bytes) > MAX_CHAT_FILE_BYTES:
    st.error("This chat export is larger than the 20 MB upload limit.")
    st.stop()

upload_fingerprint = hashlib.sha256(raw_bytes).hexdigest()

try:
    raw_chat = raw_bytes.decode("utf-8-sig")
except UnicodeDecodeError:
    raw_chat = raw_bytes.decode("latin-1")

df = preprocessor.preprocess(raw_chat, day_first=day_first)

if df.empty:
    st.error("No messages were parsed. Check the export format and date setting.")
    with st.expander("Preview uploaded content"):
        st.code(raw_chat[:2500])
    st.stop()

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
    st.subheader("Ask your conversation")
    st.caption(
        "Workflow: local indexing → Chroma retrieval → Groq answer with evidence citations."
    )

    question = st.text_area(
        "Your question",
        placeholder="For example: Who is Aashish based on this conversation?",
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
            "Generate grounded answer",
            type="primary",
            width="stretch",
            key="generate-answer",
        )

    if generate_answer:
        if not question.strip():
            st.warning("Enter a question before generating an answer.")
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
            try:
                rag_cache_key = (
                    upload_fingerprint,
                    day_first,
                    selected_user,
                    str(start_date),
                    str(end_date),
                )

                with st.status("Preparing your private search...", expanded=True) as status:
                    if st.session_state.get("rag_cache_key") != rag_cache_key:
                        status.write("Embedding chat messages locally...")
                        st.session_state["chat_rag"] = ChatRAG(scoped_df)
                        st.session_state["rag_cache_key"] = rag_cache_key

                    rag = st.session_state["chat_rag"]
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
                                    f"· {relevance}"
                                )
                                st.write(item["message"])
                                if number < len(contexts):
                                    st.divider()

            except RateLimitError:
                if using_shared_key:
                    st.error(
                        "Groq has rate-limited the app key. Switch to your own Groq key in the sidebar, or try again later."
                    )
                else:
                    st.error(
                        "Groq has rate-limited your key. Check your Groq account limits and try again later."
                    )
            except AuthenticationError:
                st.error(
                    "Groq rejected this API key. Check the key or switch key sources in the sidebar."
                )
            except APIConnectionError:
                st.error(
                    "Could not connect to Groq. Check your connection and try again."
                )
            except APIStatusError as exc:
                st.error(
                    f"Groq returned HTTP {exc.status_code}. Check the selected model and key access."
                )
            except ValueError as exc:
                st.error(str(exc))

st.write("")
st.divider()
st.caption(
    "ChatScope AI · Local conversation analytics with evidence-grounded Groq intelligence"
)
