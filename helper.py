import re
from collections import Counter
from pathlib import Path

import pandas as pd
from wordcloud import WordCloud


# -------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------

URL_PATTERN = re.compile(
    r"https?://[^\s]+|www\.[^\s]+",
    flags=re.IGNORECASE
)

MEDIA_MARKERS = {
    "<Media omitted>",
    "<Media omitted>\n",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "document omitted",
    "GIF omitted",
}

DEFAULT_STOP_WORDS = {
    # English
    "a", "an", "the", "and", "or", "but", "if", "is", "are", "was",
    "were", "be", "been", "being", "to", "of", "in", "on", "at",
    "for", "from", "with", "as", "by", "this", "that", "these",
    "those", "it", "its", "i", "me", "my", "mine", "you", "your",
    "yours", "we", "our", "ours", "he", "his", "she", "her",
    "they", "their", "them", "do", "does", "did", "have", "has",
    "had", "not", "no", "yes", "so", "just", "can", "could",
    "will", "would", "should", "what", "when", "where", "who",
    "why", "how", "okay", "ok", "thanks", "thank", "please",

    # Common Hinglish
    "hai", "hain", "tha", "thi", "the", "ka", "ki", "ke", "ko",
    "se", "aur", "kya", "kyu", "kyun", "ye", "yeh", "wo", "woh",
    "main", "mein", "mera", "meri", "mere", "tera", "teri", "tere",
    "hum", "tum", "aap", "bhi", "nahi", "nai", "toh", "to",
    "haan", "han", "ha", "acha", "accha", "bhai", "bro", "yaar",
    "kar", "kr", "raha", "rahi", "rahe", "rha", "rhi", "rhe",
    "gaya", "gayi", "gye", "abhi", "fir", "phir", "kuch",
}


# -------------------------------------------------------------------
# Internal utility functions
# -------------------------------------------------------------------

def _scope_dataframe(selected_user, df):
    """
    Return data for the selected participant.

    For Overall analysis, all rows are returned.
    """

    if selected_user == "Overall":
        return df.copy()

    return df[df["user"] == selected_user].copy()


def _safe_messages(df):
    """
    Return the message column as safe strings.

    Missing values are converted to empty strings.
    """

    if "message" not in df.columns:
        return pd.Series(dtype=str)

    return df["message"].fillna("").astype(str)


def _load_stop_words():
    """
    Load default stop words and optional stop_hinglish.txt words.
    """

    stop_words = set(DEFAULT_STOP_WORDS)

    stop_words_file = Path(__file__).with_name("stop_hinglish.txt")

    if stop_words_file.exists():
        try:
            file_words = stop_words_file.read_text(
                encoding="utf-8"
            ).split()

            stop_words.update(
                word.strip().lower()
                for word in file_words
                if word.strip()
            )

        except (OSError, UnicodeDecodeError):
            pass

    return stop_words


def _is_media_message(message):
    """
    Check whether a message represents omitted media.
    """

    normalized_message = str(message).strip().lower()

    normalized_markers = {
        marker.strip().lower()
        for marker in MEDIA_MARKERS
    }

    return normalized_message in normalized_markers


def _clean_text(message, stop_words):
    """
    Clean a message for word-frequency analysis.
    """

    message = URL_PATTERN.sub(" ", str(message).lower())

    words = re.findall(
        r"[^\W\d_]+(?:'[^\W\d_]+)?",
        message,
        flags=re.UNICODE
    )

    cleaned_words = [
        word
        for word in words
        if len(word) > 1 and word not in stop_words
    ]

    return cleaned_words


def _filter_content_messages(selected_user, df):
    """
    Remove system notifications, media markers and empty messages.
    """

    data = _scope_dataframe(selected_user, df)

    if data.empty:
        return data

    data = data[
        data["user"] != "group_notification"
    ].copy()

    data["message"] = _safe_messages(data)

    data = data[
        data["message"].str.strip() != ""
    ]

    data = data[
        ~data["message"].apply(_is_media_message)
    ]

    return data


# -------------------------------------------------------------------
# Main statistics
# -------------------------------------------------------------------

def fetch_stats(selected_user, df):
    """
    Return total messages, words, media messages and links.
    """

    data = _scope_dataframe(selected_user, df)
    messages = _safe_messages(data)

    num_messages = len(data)

    num_words = sum(
        len(message.split())
        for message in messages
    )

    num_media_messages = sum(
        _is_media_message(message)
        for message in messages
    )

    num_links = sum(
        len(URL_PATTERN.findall(message))
        for message in messages
    )

    return (
        num_messages,
        num_words,
        num_media_messages,
        num_links,
    )


def get_advanced_stats(selected_user, df):
    """
    Return extra statistics for professional dashboard cards.
    """

    data = _scope_dataframe(selected_user, df)

    if data.empty:
        return {
            "active_days": 0,
            "average_messages_per_day": 0,
            "average_words_per_message": 0,
            "most_active_day": "No data",
            "most_active_hour": "No data",
        }

    messages = _safe_messages(data)

    active_days = data["only_date"].nunique()

    average_messages_per_day = (
        round(len(data) / active_days, 1)
        if active_days
        else 0
    )

    total_words = sum(
        len(message.split())
        for message in messages
    )

    average_words_per_message = (
        round(total_words / len(data), 1)
        if len(data)
        else 0
    )

    most_active_day = (
        data["day_name"].mode().iloc[0]
        if not data["day_name"].mode().empty
        else "No data"
    )

    most_active_hour_value = (
        int(data["hour"].mode().iloc[0])
        if not data["hour"].mode().empty
        else None
    )

    most_active_hour = (
        f"{most_active_hour_value:02d}:00 - "
        f"{(most_active_hour_value + 1) % 24:02d}:00"
        if most_active_hour_value is not None
        else "No data"
    )

    return {
        "active_days": active_days,
        "average_messages_per_day": average_messages_per_day,
        "average_words_per_message": average_words_per_message,
        "most_active_day": most_active_day,
        "most_active_hour": most_active_hour,
    }


# -------------------------------------------------------------------
# Participant analytics
# -------------------------------------------------------------------

def most_busy_users(df, limit=10):
    """
    Return the most active users and their contribution percentages.
    """

    data = df[
        df["user"] != "group_notification"
    ].copy()

    if data.empty:
        empty_series = pd.Series(
            dtype=int,
            name="messages"
        )

        empty_dataframe = pd.DataFrame(
            columns=["name", "messages", "percent"]
        )

        return empty_series, empty_dataframe

    user_counts = data["user"].value_counts()

    top_users = user_counts.head(limit)

    contribution_df = (
        user_counts
        .rename_axis("name")
        .reset_index(name="messages")
    )

    contribution_df["percent"] = (
        contribution_df["messages"]
        .div(contribution_df["messages"].sum())
        .mul(100)
        .round(2)
    )

    return top_users, contribution_df


def participant_activity(df):
    """
    Return detailed per-participant activity statistics.
    """

    data = df[
        df["user"] != "group_notification"
    ].copy()

    if data.empty:
        return pd.DataFrame(
            columns=[
                "participant",
                "messages",
                "words",
                "active_days",
                "contribution_percent",
            ]
        )

    data["message"] = _safe_messages(data)

    activity = (
        data.groupby("user")
        .agg(
            messages=("message", "size"),
            words=(
                "message",
                lambda values: sum(
                    len(str(value).split())
                    for value in values
                ),
            ),
            active_days=("only_date", "nunique"),
        )
        .reset_index()
        .rename(columns={"user": "participant"})
    )

    total_messages = activity["messages"].sum()

    activity["contribution_percent"] = (
        activity["messages"]
        .div(total_messages)
        .mul(100)
        .round(2)
    )

    return activity.sort_values(
        "messages",
        ascending=False
    ).reset_index(drop=True)


# -------------------------------------------------------------------
# Word analytics
# -------------------------------------------------------------------

def create_wordcloud(selected_user, df):
    """
    Generate a clean word cloud from meaningful chat words.
    """

    data = _filter_content_messages(selected_user, df)

    if data.empty:
        return None

    stop_words = _load_stop_words()

    cleaned_messages = []

    for message in data["message"]:
        words = _clean_text(message, stop_words)

        if words:
            cleaned_messages.append(" ".join(words))

    text = " ".join(cleaned_messages).strip()

    if not text:
        return None

    wordcloud = WordCloud(
        width=1000,
        height=600,
        min_font_size=10,
        max_font_size=140,
        background_color="white",
        colormap="viridis",
        collocations=False,
        prefer_horizontal=0.9,
        random_state=42,
    )

    return wordcloud.generate(text)


def most_common_words(selected_user, df, limit=20):
    """
    Return the most commonly used meaningful words.
    """

    data = _filter_content_messages(selected_user, df)

    if data.empty:
        return pd.DataFrame(
            columns=["word", "count"]
        )

    stop_words = _load_stop_words()
    words = []

    for message in data["message"]:
        words.extend(
            _clean_text(message, stop_words)
        )

    common_words = Counter(words).most_common(limit)

    return pd.DataFrame(
        common_words,
        columns=["word", "count"]
    )


# -------------------------------------------------------------------
# Timeline analytics
# -------------------------------------------------------------------

def monthly_timeline(selected_user, df):
    """
    Return monthly message counts in chronological order.
    """

    data = _scope_dataframe(selected_user, df)

    if data.empty:
        return pd.DataFrame(
            columns=[
                "year",
                "month_num",
                "month",
                "message",
                "time",
            ]
        )

    timeline = (
        data.groupby(
            ["year", "month_num", "month"]
        )
        .size()
        .reset_index(name="message")
        .sort_values(
            ["year", "month_num"]
        )
        .reset_index(drop=True)
    )

    timeline["time"] = (
        timeline["month"].str[:3]
        + " "
        + timeline["year"].astype(str)
    )

    return timeline

def daily_timeline(selected_user, df):
    """
    Return daily message counts.
    """

    data = _scope_dataframe(selected_user, df)

    if data.empty:
        return pd.DataFrame(
            columns=["only_date", "message"]
        )

    return (
        data.groupby("only_date")
        .size()
        .reset_index(name="message")
        .sort_values("only_date")
        .reset_index(drop=True)
    )


def hourly_timeline(selected_user, df):
    """
    Return message counts for each hour of the day.
    """

    data = _scope_dataframe(selected_user, df)

    hourly_data = (
        data["hour"]
        .value_counts()
        .reindex(range(24), fill_value=0)
        .sort_index()
        .rename_axis("hour")
        .reset_index(name="messages")
    )

    hourly_data["time"] = hourly_data["hour"].apply(
        lambda hour: f"{hour:02d}:00"
    )

    return hourly_data


def week_activity_map(selected_user, df):

    data = _scope_dataframe(selected_user, df)

    days_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    return (
        data["day_name"]
        .value_counts()
        .reindex(days_order, fill_value=0)
    )


def month_activity_map(selected_user, df):

    data = _scope_dataframe(selected_user, df)

    months_order = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]

    return (
        data["month"]
        .value_counts()
        .reindex(months_order, fill_value=0)
    )


def activity_heatmap(selected_user, df):

    data = _scope_dataframe(selected_user, df)

    days_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    periods_order = [
        f"{hour:02d}-{(hour + 1) % 24:02d}"
        for hour in range(24)
    ]

    if data.empty:
        return pd.DataFrame(
            0,
            index=days_order,
            columns=periods_order,
        )

    heatmap = data.pivot_table(
        index="day_name",
        columns="period",
        values="message",
        aggfunc="count",
        fill_value=0,
    )

    return heatmap.reindex(
        index=days_order,
        columns=periods_order,
        fill_value=0,
    )


def conversation_streak(df):

    if df.empty:
        return 0

    dates = (
        pd.Series(df["only_date"].unique())
        .sort_values()
        .reset_index(drop=True)
    )

    longest = 1
    current = 1

    for i in range(1, len(dates)):

        diff = (
            pd.to_datetime(dates[i])
            - pd.to_datetime(dates[i - 1])
        ).days

        if diff == 1:
            current += 1
            longest = max(longest, current)
        else:
            current = 1

    return longest


def busiest_date(selected_user, df):

    data = _scope_dataframe(selected_user, df)

    if data.empty:
        return None, 0

    counts = data["only_date"].value_counts()

    return (
        counts.index[0],
        int(counts.iloc[0])
    )