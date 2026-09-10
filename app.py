import html
import os

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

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

PRIMARY = "#6D28D9"
SECONDARY = "#8B5CF6"
TEXT = "#251B36"
MUTED = "#746B82"
BORDER = "#E9E3F1"
PURPLE_SCALE = [
    [0.0, "#F5F0FF"],
    [0.25, "#E9DFFF"],
    [0.5, "#C4B5FD"],
    [0.75, "#8B5CF6"],
    [1.0, "#5B21B6"],
]
CHART_BLUE = "#2563EB"
CHART_CYAN = "#06B6D4"

BLUES_SCALE = "Blues"
HEATMAP_SCALE = "Viridis"
USER_SCALE = "Turbo"
WORDS_SCALE = "Tealgrn"

st.markdown(
    """
    <style>
    .stApp {
        background: #FBFAFD;
        color: #251B36;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E9E3F1;
    }

    .hero {
        padding: 2rem 2.2rem;
        margin-bottom: 1.25rem;
        border: 1px solid #E6DDF5;
        border-radius: 24px;
        background: linear-gradient(125deg, #FFFFFF 0%, #F8F4FF 60%, #EFE7FF 100%);
        box-shadow: 0 12px 35px rgba(64, 38, 101, 0.07);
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
        box-shadow: 0 9px 28px rgba(68, 38, 110, 0.07);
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

    div[data-testid="stTabs"] button {
        font-weight: 650;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #E9E3F1;
        border-radius: 14px;
        background: #FFFFFF;
    }

    .stButton > button {
        min-height: 2.7rem;
        border: 1px solid #6D28D9;
        border-radius: 11px;
        background: #6D28D9;
        color: #FFFFFF;
        font-weight: 680;
    }

    .stButton > button:hover {
        border-color: #5B21B6;
        background: #5B21B6;
        color: #FFFFFF;
    }

    .stDownloadButton > button {
        min-height: 2.6rem;
        border: 1px solid #D5C7ED;
        border-radius: 11px;
        background: #FFFFFF;
        color: #6D28D9;
        font-weight: 650;
    }

    #MainMenu, footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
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


def safe_available_models(rag, api_key):
    if hasattr(rag, "get_available_models"):
        return rag.get_available_models(api_key)
    return []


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

    groq_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Required only for AI-generated answers.",
    )

    st.caption(
        "Analytics and retrieval run locally. Only retrieved evidence is sent to Groq when you request an answer."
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

try:
    raw_chat = uploaded_file.getvalue().decode("utf-8-sig")
except UnicodeDecodeError:
    raw_chat = uploaded_file.getvalue().decode("latin-1")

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
            st.plotly_chart(style_chart(figure), use_container_width=True)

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
            st.plotly_chart(style_chart(figure), use_container_width=True)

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
        st.plotly_chart(style_chart(figure), use_container_width=True)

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
        st.plotly_chart(style_chart(figure), use_container_width=True)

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
        st.plotly_chart(style_chart(figure, height=430), use_container_width=True)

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
            st.plotly_chart(style_chart(figure, height=500), use_container_width=True)

            display_df = participant_df.rename(
                columns={
                    "participant": "Participant",
                    "messages": "Messages",
                    "words": "Words",
                    "active_days": "Active days",
                    "contribution_percent": "Contribution %",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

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
            st.plotly_chart(style_chart(figure, height=620), use_container_width=True)

    with right:
        wordcloud = helper.create_wordcloud(selected_user, df_view)
        if wordcloud is None:
            st.info("Not enough meaningful text is available for a word cloud.")
        else:
            st.markdown("### Conversation word cloud")
            st.image(wordcloud.to_array(), use_container_width=True)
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
        use_container_width=True,
        hide_index=True,
        height=520,
    )

    st.download_button(
        label="Download filtered results",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="chatscope_filtered_messages.csv",
        mime="text/csv",
        use_container_width=True,
    )

with ai_tab:
    st.subheader("Ask questions about the conversation")
    st.caption(
        "Relevant messages are retrieved locally. Groq receives the supporting evidence and creates a grounded answer with citations."
    )

    question = st.text_area(
        "Your question",
        placeholder="For example: Who is Aashish based on this conversation?",
        height=125,
    )

    ai_controls = st.columns([1, 1, 2])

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
        st.write("")
        st.write("")
        generate_answer = st.button(
            "Generate grounded answer",
            type="primary",
            use_container_width=True,
        )

    if generate_answer:
        if not question.strip():
            st.warning("Enter a question before generating an answer.")
        elif not groq_key.strip():
            st.warning("Add your Groq API key in the sidebar.")
        else:
            try:
                with st.spinner("Retrieving relevant conversation context..."):
                    rag = ChatRAG(scoped_df)
                    contexts = rag.retrieve(
                        question=question,
                        top_k=evidence_depth,
                        context_window=context_window,
                    )

                if not contexts:
                    st.info("No relevant evidence was found for this question.")
                else:
                    with st.spinner("Synthesizing a grounded answer..."):
                        result = rag.answer(
                            question=question,
                            contexts=contexts,
                            api_key=groq_key,
                        )

                    if isinstance(result, dict):
                        answer_text = result.get("answer", "")
                        model_name = result.get("model", "Automatically selected")
                        evidence_count = result.get("evidence_count", len(contexts))
                    else:
                        answer_text = str(result)
                        model_name = "Automatically selected"
                        evidence_count = len(contexts)

                    safe_answer = html.escape(answer_text).replace("\n", "<br>")
                    safe_model = html.escape(str(model_name))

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
                            st.markdown(
                                f"**[{number}] {item['date']} · {item['user']}**"
                            )
                            st.write(item["message"])
                            if number < len(contexts):
                                st.divider()

            except Exception as exc:
                st.error(f"Groq request failed: {exc}")

st.write("")
st.divider()
st.caption(
    "ChatScope AI · Local conversation analytics with evidence-grounded Groq intelligence"
)
